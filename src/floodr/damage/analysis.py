"""Swappable water segmentation and exposure-based damage indicators."""

from base64 import b64encode
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import cv2
import numpy as np
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely import make_valid, union_all
from shapely.geometry import Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform

from floodr.detection.detector import Image
from floodr.georef.projection import GroundProjector
from floodr.geospatial.geojson import area_m2, feature
from floodr.geospatial.imagery import ImageryPaths, load_raster
from floodr.ingest.telemetry import TelemetryFrame
from floodr.inputs import InputError

DamageLevel = Literal["none", "minor", "major", "destroyed"]


class WaterSegmenter(Protocol):
    """Provide a binary water mask from an unrotated BGR frame."""

    def segment(self, frame: Image) -> Image:
        """Return a uint8 image with 1 for candidate water pixels."""


class ColorWaterSegmenter:
    """CPU baseline for blue-toned water. Replace with a trained segmenter."""

    def segment(self, frame: Image) -> Image:
        """Threshold blue hues and remove small isolated errors."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (88, 50, 35), (125, 255, 255))
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) // 255


@dataclass(frozen=True)
class FloodEvidence:
    """Current water, baseline water and inferred change in WGS 84."""

    before: BaseGeometry
    after: BaseGeometry
    affected: BaseGeometry
    change: BaseGeometry
    source: str
    previews: dict[str, Any] = field(default_factory=dict)

    def layers(self, synthetic: bool) -> dict[str, list[dict]]:
        """Export separately viewable before, after and affected layers."""
        return {
            name: [] if geometry.is_empty else [
                feature(geometry, kind=name, area_m2=round(area_m2(geometry), 1),
                        source=self.source, synthetic=synthetic)
            ]
            for name, geometry in (("water_before", self.before), ("water_after", self.after),
                                   ("affected", self.affected))
        }


def _mask_geometry(mask: Image, transform_grid: Affine, crs: str) -> BaseGeometry:
    polygons = [
        shape(geometry) for geometry, _ in shapes(mask, mask=mask.astype(bool), transform=transform_grid)
    ]
    projection = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    return make_valid(transform(projection.transform, union_all(polygons)))


def _preview(image: Image, grid: Affine, crs: str, bounds: tuple[float, ...]) -> dict:
    """Reproject one small PNG to Leaflet's Web Mercator map."""
    west, south, east, north = transform_bounds(crs, "EPSG:3857", *bounds)
    h, w = image.shape[:2]
    factor = min(1, 480 / max(h, w))
    rows, cols = max(1, round(h * factor)), max(1, round(w * factor))
    target = np.zeros((3, rows, cols), dtype=np.uint8)
    destination_grid = Affine((east - west) / cols, 0, west, 0, (south - north) / rows, north)
    reproject(
        image.transpose(2, 0, 1), target, src_transform=grid, src_crs=crs,
        dst_transform=destination_grid, dst_crs="EPSG:3857",
        resampling=Resampling.bilinear,
    )
    west, south, east, north = transform_bounds("EPSG:3857", "EPSG:4326", west, south, east, north)
    ok, buffer = cv2.imencode(".png", target.transpose(1, 2, 0))
    if not ok:
        return {}
    return {"bounds": [[south, west], [north, east]],
            "image": "data:image/png;base64," + b64encode(buffer).decode("ascii")}


def compare_imagery(paths: ImageryPaths, segmenter: WaterSegmenter) -> FloodEvidence:
    """Compare aligned RGB imagery and derive new water and visual change."""
    before, after = load_raster(paths.before), load_raster(paths.after)
    if (before.info.crs, before.info.transform, before.info.width, before.info.height) != (
        after.info.crs, after.info.transform, after.info.width, after.info.height,
    ):
        raise InputError("Before and after imagery must use the same grid")
    if before.data.shape[0] < 3 or after.data.shape[0] < 3:
        raise InputError("The imagery analysis baseline requires three RGB bands")

    left, right = before.data[:3], after.data[:3]
    valid = ~(np.ma.getmaskarray(left) | np.ma.getmaskarray(right)).any(axis=0)
    # Use common channel scales so scene-wide changes stay comparable.
    if left.dtype != np.uint8 or right.dtype != np.uint8:
        valid &= np.isfinite(left.filled(0)).all(axis=0) & np.isfinite(right.filled(0)).all(axis=0)
        if not np.any(valid):
            empty = Polygon()
            return FloodEvidence(empty, empty, empty, empty, "aligned_rgb_change")
        low, high = np.percentile(np.concatenate([left[:, valid].ravel(), right[:, valid].ravel()]), [2, 98])
        scale = 255 / max(float(high - low), 1e-6)
        left = np.clip((left.astype(float) - low) * scale, 0, 255).astype(np.uint8)
        right = np.clip((right.astype(float) - low) * scale, 0, 255).astype(np.uint8)
    left_bgr, right_bgr = [np.ascontiguousarray(image.filled(0)[::-1].transpose(1, 2, 0))
                           for image in (left, right)]
    grid = Affine(*before.info.transform)
    a = _mask_geometry(segmenter.segment(left_bgr) * valid, grid, before.info.crs)
    b = _mask_geometry(segmenter.segment(right_bgr) * valid, grid, before.info.crs)
    delta = np.max(cv2.absdiff(left_bgr, right_bgr), axis=2)
    changed = ((delta >= 35) & valid).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    c = _mask_geometry(changed, grid, before.info.crs)
    previews = {period: _preview(image, grid, before.info.crs, before.info.bounds)
                for period, image in (("before", left_bgr), ("after", right_bgr))}
    return FloodEvidence(a, b, b.difference(a), c, "aligned_rgb_change", previews)


def project_water(mask: Image, projector: GroundProjector, pose: TelemetryFrame) -> BaseGeometry:
    """Project simplified, visible UAV water contours onto the ground plane."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[BaseGeometry] = []
    for contour in contours:
        if cv2.contourArea(contour) < 100:
            continue
        pixels = cv2.approxPolyDP(contour, 3, True).reshape(-1, 2).tolist()
        if len(pixels) >= 3:
            positions = projector.project(pixels, pose)
            if all(position is not None for position in positions):
                polygon = Polygon([(p.longitude, p.latitude) for p in positions if p is not None])
                polygons.append(make_valid(polygon))
    return union_all(polygons)


class DamageModel(Protocol):
    """Estimate a damage indicator and return the evidence used by the estimate."""

    def assess(self, footprint: BaseGeometry, floods: FloodEvidence) -> tuple[DamageLevel, float, dict]:
        """Return an ordinal level, bounded confidence and supporting facts."""


class ExposureDamageModel:
    """Estimate a building damage indicator from exposure and visible change."""

    def assess(self, footprint: BaseGeometry, floods: FloodEvidence) -> tuple[DamageLevel, float, dict]:
        """Return an ordinal heuristic, bounded confidence and its evidence."""
        size = area_m2(footprint)
        flooded = min(1.0, area_m2(footprint.intersection(floods.affected)) / size) if size else 0.0
        changed = min(1.0, area_m2(footprint.intersection(floods.change)) / size) if size else 0.0
        score = min(1.0, 0.65 * flooded + 0.35 * changed)
        if score >= 0.85 and changed >= 0.9:
            level = "destroyed"
        elif score >= 0.38:
            level = "major"
        elif score >= 0.08:
            level = "minor"
        else:
            level = "none"
        confidence = (0.55 if floods.source == "aligned_rgb_change" else 0.4) if size else 0.0
        return level, confidence, {
            "flood_overlap": round(flooded, 3), "visual_change": round(changed, 3),
            "indicator_score": round(score, 3), "method": floods.source,
        }
