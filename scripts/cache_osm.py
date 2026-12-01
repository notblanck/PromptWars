"""Cache nearby real OpenStreetMap roads and facilities as local Floodr GeoJSON."""

import argparse
import hashlib
import json
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely.geometry import LineString

from floodr.geospatial.context import load_context
from floodr.geospatial.geojson import collection, feature
from floodr.inputs import read_json, read_text

_FACILITIES = {"hospital", "shelter", "fire_station"}


def main() -> int:
    """Fetch an explicitly requested small area or reuse a published local cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--radius-m", type=int, default=500)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zones", type=Path, help="optional local WGS 84 analysis zones")
    args = parser.parse_args()
    if not -85 <= args.latitude <= 85 or not -180 <= args.longitude <= 180 or not 50 <= args.radius_m <= 3000:
        parser.error("Use valid coordinates and a radius between 50 and 3000 meters")
    zone_digest = None
    if args.zones:
        zone_digest = hashlib.sha256(read_text(args.zones, 8 * 1024 * 1024).encode()).hexdigest()
    query = {"latitude": args.latitude, "longitude": args.longitude, "radius_m": args.radius_m,
             "zone_digest": zone_digest}
    if args.output.exists():
        cached = read_json(args.output, 8 * 1024 * 1024)
        if not isinstance(cached, dict) or cached.get("cache_query") != query or load_context(args.output).synthetic:
            parser.error("This path belongs to another query or dataset. Choose a new output path.")
        print(f"Using cached OSM data in {args.output}")
        return 0
    try:
        import osmnx as ox
        from osmnx._errors import InsufficientResponseError
    except ImportError as error:
        parser.exit(1, f"Install the optional OSM dependencies: {error}\n")

    center = (args.latitude, args.longitude)
    ox.settings.use_cache = True
    ox.settings.cache_folder = Path("data/cache/osmnx")
    graph = ox.graph_from_point(center, dist=args.radius_m, network_type="drive", retain_all=True)
    features = []
    for a, b, key, props in graph.edges(keys=True, data=True):
        if a == b:
            continue
        start = (graph.nodes[a]["x"], graph.nodes[a]["y"])
        end = (graph.nodes[b]["x"], graph.nodes[b]["y"])
        points = list(props["geometry"].coords) if "geometry" in props else [start, end]
        if points[0] != start:
            points.reverse()
        features.append(feature(LineString([start, *points[1:-1], end]), kind="road",
                                id=f"osm-{a}-{b}-{key}", oneway=True, source="OpenStreetMap"))
    try:
        amenities = ox.features_from_point(center, tags={"amenity": sorted(_FACILITIES)}, dist=args.radius_m)
    except InsufficientResponseError:
        amenities = []
    if len(amenities):
        for (element_type, osm_id), item in amenities.iterrows():
            kind = item.get("amenity")
            if kind not in _FACILITIES or item.geometry.is_empty:
                continue
            name = item.get("name")
            name = name.strip()[:100] if isinstance(name, str) and name.strip() else kind.replace("_", " ").title()
            features.append(feature(item.geometry.representative_point(), kind="facility",
                                    id=f"osm-{element_type}-{osm_id}", name=name, facility_type=kind,
                                    source="OpenStreetMap"))
    if args.zones:
        zones = load_context(args.zones)
        if zones.synthetic:
            parser.error("Use real analysis zones with an OpenStreetMap field cache")
        for zone in zones.zones:
            features.append(feature(zone.area, kind="zone", id=zone.id, name=zone.name,
                                    population=zone.population, vulnerability=zone.vulnerability))
    data = {**collection(features, synthetic=False), "attribution": "© OpenStreetMap contributors",
            "cache_query": query}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "context.geojson"
        staged.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        load_context(staged)
        link(staged, args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
