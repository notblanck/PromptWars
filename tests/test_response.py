"""Check tracking, feasibility and evidence-aware agent outputs."""

import json
from pathlib import Path

import pytest
from shapely.geometry import LineString, Point, Polygon

from floodr.agents.workflow import MissionState, Observation, Orchestrator
from floodr.damage.analysis import ColorWaterSegmenter, FloodEvidence, compare_imagery
from floodr.detection.detector import CentroidTracker, Detection
from floodr.geospatial.context import Context, Facility, RoadNetwork, Zone, load_context
from floodr.geospatial.geojson import area_m2
from floodr.ingest.sample import sample_inputs
from floodr.inputs import InputError
from floodr.planning.resources import DEFAULT_WEIGHTS, PlanningSettings, load_planning


def test_tracker_reuses_ids_and_never_matches_two_detections_to_one_id() -> None:
    tracker = CentroidTracker(max_distance_px=10, max_misses=1)
    first = tracker.update([Detection("person", 0.9, (1, 1, 5, 5))])
    assert first[0].track_id == 1
    assert tracker.update([]) == []
    both = tracker.update([Detection("person", 0.9, (2, 1, 6, 5)),
                           Detection("person", 0.9, (3, 1, 7, 5))])
    assert [item.track_id for item in both] == [1, 2]
    tracker.update([])
    tracker.update([])
    assert tracker.update([Detection("person", 0.9, (1, 1, 5, 5))])[0].track_id == 3


def test_flood_detection_excludes_preexisting_water(sample_dir: Path) -> None:
    imagery = sample_inputs(sample_dir).imagery
    assert imagery is not None
    result = compare_imagery(imagery, ColorWaterSegmenter())
    assert area_m2(result.after) > area_m2(result.before) > 100
    assert area_m2(result.affected) > 1000
    assert area_m2(result.affected.intersection(result.before)) == pytest.approx(0, abs=1e-6)


def test_graph_never_uses_a_blocked_road_or_reverses_one_way_segment() -> None:
    a, b, c = (3.0, 0.0), (3.001, 0.0), (3.001, 0.001)
    barrier = Polygon([(3.0002, -0.0001), (3.0008, -0.0001), (3.0008, 0.0001), (3.0002, 0.0001)])
    zone_b = Point(b).buffer(.00003)
    zone_c = Point(c).buffer(.00003)
    network = Context(
        [("blocked", LineString([a, b]), False), ("detour", LineString([a, c]), False),
         ("oneway", LineString([c, b]), True)],
        [Facility("base", "Base", "hospital", Point(a)), Facility("end", "End", "shelter", Point(b))],
        [Zone("b", "Target B", zone_b, 20, 0.1), Zone("c", "Target C", zone_c, None, None)], False,
    )
    roads = RoadNetwork(network, barrier)
    assert roads.features[0]["properties"]["status"] == "blocked"
    paths = {(route.facility_id, route.zone_id): route for route in roads.routes(network, barrier)}
    assert list(paths["base", "b"].geometry.coords) == [a, c, b]
    assert ("end", "c") not in paths


def test_orchestrator_respects_per_base_inventory_and_produces_traces(sample_dir: Path, tmp_path: Path) -> None:
    context = load_context(None, synthetic_demo=True)
    options = load_planning(None, synthetic_demo=True)
    inputs = sample_inputs(sample_dir)
    assert inputs.imagery is not None
    flood = compare_imagery(inputs.imagery, ColorWaterSegmenter())
    location = context.zones[1].area.representative_point()
    state = MissionState({1: Observation(1, "person", location, None, 1.0)}, flood, context, options, True)
    trace = tmp_path / "agents.jsonl"
    plan = Orchestrator().run(state, trace)
    assert [row["rank"] for row in plan["zones"]] == [1, 2, 3]
    assert all("priority" in row["explanation"] for row in plan["zones"])
    assert all(row["evidence"]["accessible_bases"] >= 1 for row in plan["zones"])
    assert any(row["unmet"]["boats"] for row in plan["zones"])
    for facility_id, stock in options.resources.items():
        shipped = [a["resources"] for row in plan["zones"] for a in row["assignments"]
                   if a["facility_id"] == facility_id]
        for kind, available in stock.items():
            assert sum(row[kind] for row in shipped) + plan["remaining_inventory"][facility_id][kind] == available
    entries = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [row["agent"] for row in entries] == [
        "ImageInterpretationAgent", "DamageAnalysisAgent", "SpatialReasoningAgent",
        "PrioritizationAgent", "ResponsePlanningAgent",
    ]
    assert all(row["status"] == "ok" and row["synthetic"] is True for row in entries)


def test_workflow_stops_on_invalid_inventory(tmp_path: Path) -> None:
    empty = Polygon()
    floods = FloodEvidence(empty, empty, empty, empty, "test")
    settings = PlanningSettings(DEFAULT_WEIGHTS, {"unknown": {"teams": 1}})
    state = MissionState({}, floods, Context([], [], [], False), settings, False)
    trace = tmp_path / "trace.jsonl"
    with pytest.raises(InputError, match="missing from the context"):
        Orchestrator().run(state, trace)
    assert json.loads(trace.read_text().splitlines()[-1])["status"] == "failed"
    assert not state.plan
