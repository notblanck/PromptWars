"""Run a complete local mission and atomically publish its downloadable artifacts."""

import csv
import json
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
from pyproj import Transformer
from shapely import make_valid
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from floodr.agents.workflow import MissionState, Observation, Orchestrator
from floodr.damage.analysis import (
    ColorWaterSegmenter, DamageModel, FloodEvidence, WaterSegmenter, compare_imagery, project_water,
)
from floodr.detection.detector import CentroidTracker, Detection, Detector, Image, SyntheticDetector, YoloDetector
from floodr.georef.evaluation import ControlKey, measure, read_controls, write_report
from floodr.georef.projection import GroundPoint, GroundProjector
from floodr.geospatial.context import load_context
from floodr.geospatial.geojson import area_m2, collection, feature
from floodr.geospatial.imagery import inspect_imagery
from floodr.ingest.camera import CameraIntrinsics, load_camera
from floodr.ingest.mission import MissionInputs
from floodr.ingest.telemetry import TelemetryFrame, load_telemetry
from floodr.ingest.video import align_frames, open_video
from floodr.inputs import InputError, integer, number
from floodr.planning.resources import load_planning

LOGGER = logging.getLogger(__name__)
MISSION_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,72}")
_COLORS = {"person": (40, 240, 255), "vehicle": (255, 206, 40), "building": (244, 143, 212)}
_TABLE_FIELDS = [
    "object_class", "confidence", "track_id", "x_min", "y_min", "x_max", "y_max",
    "latitude", "longitude", "timestamp_s", "frame_index", "source", "synthetic",
]


@dataclass(frozen=True)
class MissionOptions:
    """Local model settings, frame sampling and optional planning inputs."""

    synthetic_demo: bool = False
    model: Path | None = None
    image_size: int = 640
    confidence: float = 0.25
    frame_stride: int = 1
    timestamp_tolerance_ms: float = 20.0
    context: Path | None = None
    resources: Path | None = None
    controls: Path | None = None
    use_llm: bool = False

    def validate(self) -> None:
        """Reject options that silently mix real and fictional data sources."""
        integer(self.image_size, "image_size", 32, 1280)
        if self.image_size % 32:
            raise InputError("image_size must be divisible by 32")
        number(self.confidence, "confidence", 0.01, 1)
        integer(self.frame_stride, "frame_stride", 1, 60)
        number(self.timestamp_tolerance_ms, "timestamp_tolerance_ms", 0, 500)
        if (self.model is None) != self.synthetic_demo:
            raise InputError("Provide a local YOLO model for field recordings or select the synthetic demo")


def _dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _annotate(frame: Image, boxes: list[Detection], pose: TelemetryFrame, *, synthetic: bool,
              analyzed: bool, track_count: int) -> Image:
    image = frame.copy()
    for item in boxes:
        x1, y1, x2, y2 = item.bbox
        color = _COLORS[item.object_class]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{item.object_class} #{item.track_id} {item.confidence:.2f}",
                    (x1, max(33, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (image.shape[1], 28), (17, 22, 26), -1)
    prefix = "SYNTHETIC | " if synthetic else ""
    status = f"{len(boxes)} detections / {track_count} tracks" if analyzed else "frame skipped"
    cv2.putText(image, f"{prefix}#{pose.frame_index}  {pose.timestamp_s:.2f}s  {status}",
                (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (244, 247, 252), 1, cv2.LINE_AA)
    return image


def _footprint(detection: Detection, projector: GroundProjector, pose: TelemetryFrame) -> Polygon | None:
    if detection.object_class != "building":
        return None
    x1, y1, x2, y2 = detection.bbox
    points = projector.project([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], pose)
    if any(point is None for point in points):
        return None
    footprint = Polygon([(point.longitude, point.latitude) for point in points if point is not None])
    return footprint if footprint.is_valid and not footprint.is_empty else None


def _demo_controls(last_frame: int) -> dict[ControlKey, GroundPoint]:
    # Nominal positions are from the drawing geometry, independent of image detections.
    grid = Transformer.from_crs(32631, 4326, always_xy=True)
    points = {}
    for frame, label, x, y in (
        (0, "person", 119, 104), (0, "vehicle", 305, 154),
        (last_frame, "person", 214, 104), (last_frame, "vehicle", 438, 164),
    ):
        lon, lat = grid.transform(500_000 + (x - 239.5) / 4, (159.5 - y) / 4)
        points[ControlKey(frame, label)] = GroundPoint(lat, lon)
    return points


@dataclass
class VideoAnalysis:
    """Compact mission facts from the streaming video pass."""

    summary: dict[str, Any]
    observations: dict[int, Observation]
    controls: list[tuple[ControlKey, GroundPoint, GroundPoint]]
    water: BaseGeometry


def _analyze_video(
    inputs: MissionInputs, options: MissionOptions, camera: CameraIntrinsics,
    telemetry: list[TelemetryFrame], detector: Detector, target: Path, names: dict[str, str],
    *, synthetic: bool, controls: dict[ControlKey, GroundPoint], segmenter: WaterSegmenter,
) -> VideoAnalysis:
    tracker = CentroidTracker(max_distance_px=55 * min(options.frame_stride, 4))
    projector = GroundProjector(camera)
    latest: dict[int, Observation] = {}
    unique: dict[int, str] = {}
    matched: list[tuple[ControlKey, GroundPoint, GroundPoint]] = []
    water = Polygon()
    counts = Counter()
    with (
        open_video(inputs.video, camera) as (video, frames),
        (target / names["csv"]).open("w", newline="", encoding="utf-8") as table_file,
        (target / names["geojson"]).open("w", encoding="utf-8") as geo_file,
    ):
        writer = cv2.VideoWriter(str(target / names["video"]), cv2.VideoWriter_fourcc(*"VP80"),
                                 video.fps, (video.width, video.height))
        try:
            if not writer.isOpened():
                raise InputError("The installed OpenCV codec could not write VP8 WebM video")
            table = csv.DictWriter(table_file, fieldnames=_TABLE_FIELDS)
            table.writeheader()
            geo_file.write('{"type":"FeatureCollection","synthetic":' + json.dumps(synthetic) + ',"features":[\n')
            aligned = align_frames(frames, video, telemetry, tolerance_ms=options.timestamp_tolerance_ms)
            for frame in aligned:
                pose = frame.telemetry
                counts["frames"] += 1
                analyzed = pose.frame_index % options.frame_stride == 0 or pose.frame_index == len(telemetry) - 1
                boxes = tracker.update(detector.detect(frame.image)) if analyzed else []
                if analyzed:
                    counts["analyzed"] += 1
                if inputs.imagery is None and analyzed and (counts["analyzed"] - 1) % 12 == 0:
                    mask = segmenter.segment(frame.image)
                    water = make_valid(water.union(project_water(mask, projector, pose)).simplify(1e-6))
                frame_classes = Counter(box.object_class for box in boxes)
                points = projector.project([box.reference_pixel for box in boxes], pose)
                for item, point in zip(boxes, points, strict=True):
                    unique[item.track_id] = item.object_class
                    coords = Point(point.longitude, point.latitude) if point is not None else None
                    if coords is not None and point is not None:
                        latest[item.track_id] = Observation(
                            item.track_id, item.object_class, coords, _footprint(item, projector, pose), item.confidence
                        )
                        counts["mapped"] += 1
                        key = ControlKey(pose.frame_index, item.object_class, item.track_id)
                        control = controls.get(key)
                        if control is None and frame_classes[item.object_class] == 1:
                            control = controls.get(ControlKey(pose.frame_index, item.object_class))
                        if control is not None:
                            matched.append((key, point, control))
                    x1, y1, x2, y2 = item.bbox
                    fields = dict(zip(_TABLE_FIELDS, (
                        item.object_class, item.confidence, item.track_id, x1, y1, x2, y2,
                        point.latitude if point else None, point.longitude if point else None,
                        pose.timestamp_s, pose.frame_index, detector.source, synthetic,
                    ), strict=True))
                    table.writerow(fields)
                    if counts["records"]:
                        geo_file.write(",\n")
                    geo_file.write(json.dumps(feature(coords, **fields), allow_nan=False, separators=(",", ":")))
                    counts["records"] += 1
                writer.write(_annotate(frame.image, boxes, pose, synthetic=synthetic, analyzed=analyzed,
                                       track_count=len(unique)))
            geo_file.write("\n]}\n")
        finally:
            writer.release()
    return VideoAnalysis(
        {"frames": counts["frames"], "analyzed_frames": counts["analyzed"],
         "detection_records": counts["records"], "mapped_records": counts["mapped"],
         "objects": {kind: sum(label == kind for label in unique.values()) for kind in _COLORS},
         "duration_s": round(counts["frames"] / video.fps, 3)},
        latest, matched, water,
    )


def run_mission(
    inputs: MissionInputs, destination: Path, options: MissionOptions, *,
    segmenter: WaterSegmenter | None = None, damage_model: DamageModel | None = None,
) -> Path:
    """Process a mission, then publish the complete result directory."""
    from floodr.viz.report import write_html_report

    options.validate()
    if MISSION_ID.fullmatch(destination.name) is None:
        raise InputError("Use a mission directory name of up to 73 letters, digits, dashes or underscores")
    if destination.exists() or destination.is_symlink():
        raise InputError("Mission output already exists; choose a new directory")
    camera = load_camera(inputs.camera)
    telemetry = load_telemetry(inputs.telemetry)
    context = load_context(options.context, synthetic_demo=options.synthetic_demo)
    if context.synthetic and not options.synthetic_demo:
        raise InputError("A field mission requires a real context file or no context")
    settings = load_planning(options.resources, synthetic_demo=options.synthetic_demo)
    imagery = inspect_imagery(inputs.imagery) if inputs.imagery else {}
    if options.synthetic_demo and not (camera.synthetic and all(row.synthetic for row in telemetry)):
        raise InputError("The synthetic detector requires labeled synthetic calibration and telemetry")
    synthetic = (options.synthetic_demo or camera.synthetic or any(row.synthetic for row in telemetry)
                 or inputs.video.name.casefold().startswith("synthetic_")
                 or any(layer.synthetic for layer in imagery.values()))
    control_points = (read_controls(options.controls) if options.controls else
                      _demo_controls(len(telemetry) - 1) if options.synthetic_demo else {})
    detector = SyntheticDetector() if options.model is None else YoloDetector(
        options.model, options.image_size, options.confidence
    )
    water_segmenter = ColorWaterSegmenter() if segmenter is None else segmenter
    prefix = "synthetic_" if synthetic else ""
    names = {key: prefix + filename for key, filename in {
        "video": "annotated.webm", "csv": "detections.csv", "geojson": "detections.geojson",
        "map": "map.geojson", "plan": "response_plan.json", "trace": "agents.jsonl", "report": "report.html",
        "accuracy": "accuracy.json", "accuracy_plot": "synthetic_pose_noise.png",
    }.items()}
    names["accuracy"] = "georef_eval/accuracy.json"
    names["accuracy_plot"] = "georef_eval/synthetic_pose_noise.png"

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".floodr-mission-") as temporary:
        target = Path(temporary) / "result"
        target.mkdir()
        analysis = _analyze_video(inputs, options, camera, telemetry, detector, target, names,
                                  synthetic=synthetic, controls=control_points, segmenter=water_segmenter)
        flood = (compare_imagery(inputs.imagery, water_segmenter) if inputs.imagery else
                 FloodEvidence(Polygon(), analysis.water, analysis.water, Polygon(), "uav_water_segmentation"))
        state = MissionState(analysis.observations, flood, context, settings, synthetic)
        plan = Orchestrator(damage_model).run(state, target / names["trace"], use_llm=options.use_llm)
        matched = analysis.controls
        accuracy, errors = measure([(estimate, actual) for _, estimate, actual in matched]) if matched else (None, [])
        write_report(target / "georef_eval", accuracy, [
            {"frame_index": key.frame_index, "object_class": key.object_class,
             "track_id": key.track_id, "error_m": error}
            for (key, _, _), error in zip(matched, errors, strict=True)
        ], synthetic=synthetic, expected_controls=len(control_points))
        zone_plan = {row["zone_id"]: row for row in plan["zones"]}
        assets = [
            feature(zone.area, kind="zone", id=zone.id, name=zone.name, rank=zone_plan[zone.id]["rank"],
                    score=zone_plan[zone.id]["score"], synthetic=synthetic)
            for zone in context.zones
        ] + [
            feature(facility.location, kind="facility", id=facility.id, name=facility.name,
                    facility_type=facility.kind, synthetic=context.synthetic)
            for facility in context.facilities
        ] + [
            feature(item.location, kind="detection", track_id=item.track_id, object_class=item.object_class,
                    confidence=item.confidence, synthetic=synthetic)
            for item in analysis.observations.values()
        ] + state.damage_features + state.road_features + state.route_features
        for group in flood.layers(synthetic).values():
            assets.extend(group)
        map_data = collection(assets, synthetic=synthetic)
        map_data["imagery_previews"] = flood.previews
        if context.attribution:
            map_data["context_attribution"] = context.attribution
        summary = {
            "schema_version": 1, "id": destination.name, "synthetic": synthetic,
            "detector": detector.source, **analysis.summary,
            "affected_m2": round(area_m2(flood.affected), 1),
            "roads": {status: sum(road["properties"]["status"] == status for road in state.road_features)
                      for status in ("open", "degraded", "blocked")},
            "imagery": sorted(imagery), "zone_count": len(state.zones),
            "accuracy": asdict(accuracy) if accuracy else None, "expected_controls": len(control_points),
            "files": names,
        }
        _dump(target / names["map"], map_data)
        _dump(target / names["plan"], plan)
        _dump(target / "manifest.json", summary)
        write_html_report(target / names["report"], summary, map_data, plan)
        if destination.exists() or destination.is_symlink():
            raise InputError("Mission output already exists; choose a new directory")
        target.rename(destination)
    LOGGER.info("Published %s with %d mapped detection records", destination.name, summary["mapped_records"])
    return destination
