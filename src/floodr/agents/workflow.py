"""Rule-based response agents and evidence-focused orchestration."""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from floodr.agents.narration import narrate
from floodr.damage.analysis import DamageModel, ExposureDamageModel, FloodEvidence
from floodr.geospatial.context import Context, RoadNetwork, Route
from floodr.geospatial.geojson import area_m2, feature
from floodr.inputs import InputError
from floodr.planning.resources import KINDS, PlanningSettings

LOGGER = logging.getLogger(__name__)
_SEVERITY = {"none": 0.0, "minor": 0.3, "major": 0.75, "destroyed": 1.0}


@dataclass(frozen=True)
class Observation:
    """Latest mapped location and footprint of a unique tracked object."""

    track_id: int
    object_class: str
    location: Point
    footprint: BaseGeometry | None
    confidence: float


@dataclass
class ZoneFacts:
    """Evidence and intermediate agent conclusions for one zone."""

    id: str
    name: str
    population: int | None
    vulnerability: float | None
    affected_m2: float
    people: int = 0
    vehicles: int = 0
    buildings: list[dict[str, Any]] = field(default_factory=list)
    routes: list[Route] = field(default_factory=list)
    score_parts: dict[str, float] = field(default_factory=dict)
    score: float = 0.0


@dataclass
class MissionState:
    """Shared state passed through ordered agents."""

    observations: dict[int, Observation]
    flood: FloodEvidence
    context: Context
    settings: PlanningSettings
    synthetic: bool
    zones: dict[str, ZoneFacts] = field(default_factory=dict)
    damage_features: list[dict] = field(default_factory=list)
    road_features: list[dict] = field(default_factory=list)
    route_features: list[dict] = field(default_factory=list)
    ranks: list[ZoneFacts] = field(default_factory=list)
    plan: list[dict] = field(default_factory=list)
    remaining: dict[str, dict[str, int]] = field(default_factory=dict)


class _Agent(Protocol):
    def run(self, state: MissionState) -> dict[str, object]:
        """Update the owned state fields and return auditable facts."""


class ImageInterpretationAgent:
    """Summarize unique observations and exposure by analysis zone."""

    def run(self, state: MissionState) -> dict[str, object]:
        """Populate zones with people, vehicles and inundation counts."""
        allocated: dict[str, dict[str, int]] = {
            zone.id: {"person": 0, "vehicle": 0} for zone in state.context.zones
        }
        for observation in state.observations.values():
            if observation.object_class not in {"person", "vehicle"}:
                continue
            # A boundary observation belongs to the first matching zone, avoiding double counting.
            for zone in state.context.zones:
                if zone.area.covers(observation.location):
                    allocated[zone.id][observation.object_class] += 1
                    break
        for zone in state.context.zones:
            summary = ZoneFacts(zone.id, zone.name, zone.population, zone.vulnerability,
                                area_m2(zone.area.intersection(state.flood.affected)))
            summary.people = allocated[zone.id]["person"]
            summary.vehicles = allocated[zone.id]["vehicle"]
            state.zones[zone.id] = summary
        return {
            "unique_tracks": len(state.observations), "water_source": state.flood.source,
            "zones": {zone.id: {"people": zone.people, "vehicles": zone.vehicles,
                                "affected_m2": round(zone.affected_m2, 1)}
                      for zone in state.zones.values()},
        }


class DamageAnalysisAgent:
    """Annotate building indicators and summarize their evidence per zone."""

    def __init__(self, model: DamageModel | None = None) -> None:
        self.model = ExposureDamageModel() if model is None else model

    def run(self, state: MissionState) -> dict[str, object]:
        """Assess each mapped footprint once and attach it to its zone."""
        for observation in state.observations.values():
            if observation.object_class != "building" or observation.footprint is None:
                continue
            level, confidence, evidence = self.model.assess(observation.footprint, state.flood)
            entry = {"track_id": observation.track_id, "damage": level, "confidence": confidence, **evidence}
            state.damage_features.append(feature(observation.footprint, kind="damage", **entry,
                                                 synthetic=state.synthetic))
            for zone in state.context.zones:
                if zone.area.covers(observation.location):
                    state.zones[zone.id].buildings.append(entry)
                    break
        return {"building_indicators": len(state.damage_features),
                "zones": {zone.id: zone.buildings for zone in state.zones.values()}}


class SpatialReasoningAgent:
    """Determine road status and compute routes from every accessible facility."""

    def run(self, state: MissionState) -> dict[str, object]:
        """Attach feasible routes and distances to each zone."""
        roads = RoadNetwork(state.context, state.flood.affected)
        state.road_features = roads.features
        routes = roads.routes(state.context, state.flood.affected)
        for route in routes:
            state.zones[route.zone_id].routes.append(route)
        stats = {value: sum(road["properties"]["status"] == value for road in state.road_features)
                 for value in ("open", "degraded", "blocked")}
        return {"road_status": stats, "routes": [
            {"facility": route.facility_id, "zone": route.zone_id, "distance_m": route.distance_m}
            for route in routes
        ]}


class PrioritizationAgent:
    """Rank zones by weighted, normalized evidence components."""

    def run(self, state: MissionState) -> dict[str, object]:
        """Compute deterministic priorities and retain component scores."""
        weights = state.settings.weights
        total = sum(weights.values())
        for zone in state.zones.values():
            evidence = {
                "people": min(zone.people / 2, 1),
                "damage": max((_SEVERITY[item["damage"]] for item in zone.buildings), default=0.0),
                "population": min((zone.population or 0) / 200, 1),
                "vulnerability": zone.vulnerability or 0.0,
                "accessibility": min(min((route.distance_m for route in zone.routes), default=250) / 250, 1),
            }
            zone.score_parts = {key: round(100 * weights[key] * value / total, 3)
                                for key, value in evidence.items()}
            zone.score = round(sum(zone.score_parts.values()), 2)
        state.ranks = sorted(state.zones.values(), key=lambda zone: (-zone.score, zone.id))
        return {"weights": weights, "ranked_zones": [
            {"zone": zone.id, "score": zone.score, "components": zone.score_parts} for zone in state.ranks
        ]}


class ResponsePlanningAgent:
    """Assign bounded inventories to ranked zones via dry road staging."""

    def run(self, state: MissionState) -> dict[str, object]:
        """Consume per-base stock and explain assignments or unmet needs."""
        names = {facility.id: facility.name for facility in state.context.facilities}
        if set(state.settings.resources) - names.keys():
            raise InputError("Resource inventory references a facility missing from the context")
        state.remaining = {key: value.copy() for key, value in state.settings.resources.items()}
        for rank, zone in enumerate(state.ranks, start=1):
            needs = dict(zip(KINDS, (1, int(zone.affected_m2 >= 100), int(zone.people > 0),
                                     min(40, max(zone.people * 4, (zone.population or 0) // 10)))))
            remaining = needs.copy()
            assignments: list[dict[str, object]] = []
            for route in sorted(zone.routes, key=lambda route: (route.distance_m, route.facility_id)):
                stock = state.remaining.get(route.facility_id)
                if stock is None:
                    continue
                take = {key: min(remaining[key], stock[key]) for key in KINDS}
                if not any(take.values()):
                    continue
                for key, count in take.items():
                    stock[key] -= count
                    remaining[key] -= count
                assignments.append({"facility_id": route.facility_id, "facility_name": names[route.facility_id],
                                    "distance_m": route.distance_m, "resources": take,
                                    "explanation": "Allocated from the nearest eligible base with stock for these items."})
                state.route_features.append(feature(
                    route.geometry, kind="route", facility=names[route.facility_id], zone=zone.name,
                    zone_id=zone.id, rank=rank, distance_m=route.distance_m,
                    resources=take, synthetic=state.synthetic,
                ))
            major = sum(item["damage"] in {"major", "destroyed"} for item in zone.buildings)
            top_factors = sorted(zone.score_parts, key=lambda key: (-zone.score_parts[key], key))[:2]
            factor_text = ", ".join(f"{key} (+{zone.score_parts[key]:.1f})" for key in top_factors)
            explanation = (
                f"{zone.name} is priority {rank} at {zone.score:g}/100. "
                f"Largest factors: {factor_text}. Evidence includes {zone.people} person track(s), "
                f"{major} major or higher building indicator(s), and {zone.affected_m2:,.0f} m² affected."
            )
            if assignments:
                explanation += f" {len(assignments)} base(s) can send resources by road to dry staging."
            if not zone.routes:
                explanation += " No feasible road route was found. Verify alternate access before dispatch."
            elif not assignments:
                explanation += " No suitable inventory remains at reachable bases."
            if any(remaining.values()) and assignments:
                explanation += " Some requested resources remain unassigned."
            state.plan.append({
                "zone_id": zone.id, "name": zone.name, "rank": rank, "score": zone.score,
                "explanation": explanation, "evidence": {
                    "people": zone.people, "vehicles": zone.vehicles, "population": zone.population,
                    "vulnerability": zone.vulnerability, "affected_m2": round(zone.affected_m2, 1),
                    "buildings": zone.buildings, "accessible_bases": len(zone.routes),
                    "score_components": zone.score_parts,
                },
                "needs": needs, "unmet": remaining, "assignments": assignments,
            })
        return {"zones_planned": len(state.plan), "remaining_inventory": state.remaining,
                "recommended_routes": len(state.route_features)}


class Orchestrator:
    """Execute each specialist once and write a structured evidence trace."""

    def __init__(self, damage_model: DamageModel | None = None) -> None:
        self.agents: tuple[_Agent, ...] = (
            ImageInterpretationAgent(), DamageAnalysisAgent(damage_model), SpatialReasoningAgent(),
            PrioritizationAgent(), ResponsePlanningAgent(),
        )

    def run(self, state: MissionState, trace: Path, *, use_llm: bool = False) -> dict[str, Any]:
        """Return the final plan. A failed prerequisite stops downstream assignment."""
        with trace.open("w", encoding="utf-8") as handle:
            for agent in self.agents:
                name = type(agent).__name__
                try:
                    evidence = agent.run(state)
                except Exception as error:
                    handle.write(json.dumps({"agent": name, "status": "failed", "synthetic": state.synthetic,
                                             "error_type": type(error).__name__}) + "\n")
                    LOGGER.error("Response workflow stopped after a failure in %s", name)
                    raise
                handle.write(json.dumps({"agent": name, "status": "ok", "synthetic": state.synthetic,
                                         "evidence": evidence}, allow_nan=False) + "\n")

        distilled = [
            {"rank": row["rank"], "score": row["score"],
             "people_tracks": row["evidence"]["people"],
             "affected_m2": row["evidence"]["affected_m2"], "assigned_bases": len(row["assignments"])}
            for row in state.plan
        ]
        narration, provider = narrate(distilled, enabled=use_llm)
        if not narration:
            planned = sum(bool(row["assignments"]) for row in state.plan)
            narration = (f"{len(state.plan)} zones ranked and {planned} assigned resources by road."
                         if state.plan else "Supply local analysis zones, facilities and an inventory to plan dispatch.")
        return {
            "synthetic": state.synthetic, "method": "deterministic_evidence_rules",
            "narration_provider": provider, "summary": narration,
            "zones": state.plan, "remaining_inventory": state.remaining,
            "routing_note": "Routes end at dry road staging. Water travel and field conditions require verification.",
        }
