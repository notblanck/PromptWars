"""Load local facilities, road geometries and zones, then compute feasible routes."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
from shapely.errors import GEOSException
from shapely.geometry import LineString, Point, shape
from shapely.geometry.base import BaseGeometry

from floodr.georef.projection import GEOD
from floodr.geospatial.geojson import feature
from floodr.inputs import InputError, is_synthetic, mapping, number, read_json

Position = tuple[float, float]
_SAMPLE_CONTEXT = Path(__file__).with_name("sample") / "synthetic_context.geojson"


@dataclass(frozen=True)
class Facility:
    """A mapped resource location."""

    id: str
    name: str
    kind: str
    location: Point


@dataclass(frozen=True)
class Zone:
    """Analysis polygon with optional local population and vulnerability values."""

    id: str
    name: str
    area: BaseGeometry
    population: int | None
    vulnerability: float | None


@dataclass(frozen=True)
class Context:
    """Road, facility and analysis-zone layers from a local GeoJSON file."""

    roads: list[tuple[str, LineString, bool]]
    facilities: list[Facility]
    zones: list[Zone]
    synthetic: bool
    attribution: str | None = None


@dataclass(frozen=True)
class Route:
    """A feasible route with receiving and sending coordinates."""

    facility_id: str
    zone_id: str
    distance_m: float
    geometry: LineString


def _geometry(raw: object) -> BaseGeometry:
    try:
        item = shape(mapping(raw, "Feature geometry"))
        xmin, ymin, xmax, ymax = item.bounds
        if item.is_empty or item.has_z or not item.is_valid or not (
            -180 <= xmin <= xmax <= 180 and -90 <= ymin <= ymax <= 90
        ):
            raise InputError("Context geometry must be valid and use 2D WGS 84 coordinates")
        return item
    except (TypeError, ValueError, KeyError, GEOSException) as error:
        raise InputError("Invalid context geometry") from error


def _label(value: object, field: str) -> str:
    if not isinstance(value, str) or not 0 < len(value.strip()) <= 100 or not value.isprintable():
        raise InputError(f"Context {field} must be printable text of up to 100 characters")
    return value.strip()


def load_context(path: Path | None, *, synthetic_demo: bool = False) -> Context:
    """Read the bundled synthetic collection or explicitly supplied field data."""
    if path is None:
        if not synthetic_demo:
            return Context([], [], [], False)
        path = _SAMPLE_CONTEXT
    data = mapping(read_json(path, 8 * 1024 * 1024), "Context")
    features = data.get("features")
    if data.get("type") != "FeatureCollection" or not isinstance(features, list) or len(features) > 35_000:
        raise InputError("Context must be a GeoJSON FeatureCollection with at most 35,000 features")
    roads: list[tuple[str, LineString, bool]] = []
    facilities: list[Facility] = []
    zones: list[Zone] = []
    ids: set[tuple[str, str]] = set()
    for raw in features:
        item = mapping(raw, "Feature")
        props = mapping(item.get("properties"), "Feature properties")
        kind, identifier = _label(props.get("kind"), "kind"), _label(props.get("id"), "id")
        if (kind, identifier) in ids:
            raise InputError(f"Duplicate {kind} ID {identifier!r}")
        ids.add((kind, identifier))
        geometry = _geometry(item.get("geometry"))
        if kind == "road" and isinstance(geometry, LineString):
            one_way = props.get("oneway", False)
            if not isinstance(one_way, bool) or geometry.coords[0] == geometry.coords[-1]:
                raise InputError("Road must have distinct endpoints and a boolean oneway field")
            roads.append((identifier, geometry, one_way))
        elif kind == "zone" and geometry.geom_type in {"Polygon", "MultiPolygon"}:
            population = props.get("population")
            if population is not None and (type(population) is not int or not 0 <= population <= 10_000_000):
                raise InputError("Zone population must be a nonnegative integer or null")
            vulnerability = props.get("vulnerability")
            if vulnerability is not None:
                vulnerability = number(vulnerability, "vulnerability", 0, 1)
            zones.append(Zone(identifier, _label(props.get("name"), "name"), geometry, population, vulnerability))
        elif kind == "facility" and isinstance(geometry, Point):
            category = _label(props.get("facility_type"), "facility_type")
            facilities.append(Facility(identifier, _label(props.get("name"), "name"), category, geometry))
        else:
            raise InputError(f"Unsupported context kind or geometry for {identifier!r}")
    attribution = data.get("attribution")
    return Context(roads, facilities, zones, is_synthetic(path, data.get("synthetic") is True),
                   _label(attribution, "attribution") if attribution is not None else None)


class RoadNetwork:
    """Graph of usable road edges. Flood exposure blocks or penalizes a segment."""

    def __init__(self, context: Context, affected: BaseGeometry) -> None:
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.features: list[dict[str, Any]] = []
        for identifier, line, one_way in context.roads:
            length = GEOD.geometry_length(line)
            overlap = GEOD.geometry_length(line.intersection(affected)) if line.intersects(affected) else 0.0
            fraction = overlap / length if length > 0 else 0.0
            status = "blocked" if fraction >= 0.2 else "degraded" if fraction > 0.01 else "open"
            self.features.append(feature(line, kind="road", id=identifier, status=status,
                                         length_m=round(length, 1), affected_fraction=round(fraction, 3),
                                         synthetic=context.synthetic))
            if status == "blocked":
                continue
            coords = list(line.coords)
            weight = length * (1 + 3 * fraction)
            self.graph.add_edge(coords[0], coords[-1], weight=weight, length=length, coordinates=coords)
            if not one_way:
                self.graph.add_edge(coords[-1], coords[0], weight=weight, length=length, coordinates=coords[::-1])

    def _closest(self, point: Point) -> tuple[Position | None, float]:
        if not self.graph.nodes:
            return None, float("inf")
        # Rank by approximate physical distance before computing the geodesic to the closest candidate.
        from math import cos, radians

        longitude_scale = max(1e-3, cos(radians(point.y)))
        node = min(self.graph.nodes, key=lambda p: ((p[0] - point.x) * longitude_scale) ** 2 + (p[1] - point.y) ** 2)
        return node, GEOD.inv(point.x, point.y, *node)[2]

    def routes(self, context: Context, affected: BaseGeometry) -> list[Route]:
        """Find shortest feasible paths from each facility to dry staging in each zone."""
        potential: dict[str, set[Position]] = {
            zone.id: {node for node in self.graph.nodes
                      if zone.area.covers(Point(node)) and not affected.covers(Point(node))}
            for zone in context.zones
        }
        results: list[Route] = []
        for facility in context.facilities:
            start, offset = self._closest(facility.location)
            if start is None or offset > 75 or affected.covers(facility.location):
                continue
            if offset > 0.1 and LineString([facility.location, start]).intersects(affected):
                continue
            distances, paths = nx.single_source_dijkstra(self.graph, start, weight="weight")
            for zone in context.zones:
                reachable = potential[zone.id] & distances.keys()
                if not reachable:
                    continue
                # Avoid treating an arbitrary in-zone node as the most useful destination at equal cost.
                end = min(reachable, key=lambda node: (distances[node], node))
                coords = [(facility.location.x, facility.location.y)]
                if coords[0] != start:
                    coords.append(start)
                raw_distance = offset
                for a, b in zip(paths[end], paths[end][1:]):
                    edge = min(self.graph[a][b].values(), key=lambda data: data["weight"])
                    coords.extend(edge["coordinates"][1:])
                    raw_distance += edge["length"]
                # A facility already inside the zone has a zero-length staging route.
                if len(coords) == 1:
                    coords.append(coords[0])
                results.append(Route(facility.id, zone.id, round(raw_distance, 1), LineString(coords)))
        return results
