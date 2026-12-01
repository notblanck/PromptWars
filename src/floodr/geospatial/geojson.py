"""Small WGS 84 GeoJSON helpers shared by analysis and exports."""

from typing import Any

from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from floodr.georef.projection import GEOD


def feature(geometry: BaseGeometry | None, **properties: object) -> dict[str, Any]:
    """Create a GeoJSON feature, retaining explicit missing geometry."""
    return {
        "type": "Feature",
        "geometry": mapping(geometry) if geometry is not None and not geometry.is_empty else None,
        "properties": properties,
    }


def collection(features: list[dict[str, Any]], *, synthetic: bool) -> dict[str, Any]:
    """Create a feature collection with mission provenance."""
    return {"type": "FeatureCollection", "features": features, "synthetic": synthetic}


def area_m2(geometry: BaseGeometry) -> float:
    """Use geodesic area and orient polygon exteriors consistently."""
    from shapely import orient_polygons

    return abs(GEOD.geometry_area_perimeter(orient_polygons(geometry))[0])
