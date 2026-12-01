"""CPU-capable detector adapters and stable per-mission object IDs."""

from dataclasses import dataclass
from math import hypot
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from floodr.inputs import InputError, local_file

Box = tuple[int, int, int, int]
Image = NDArray[np.uint8]
_VEHICLES = {"car", "truck", "bus", "motorcycle", "van", "vehicle", "land vehicle", "pickup truck"}
_BUILDINGS = {"building", "house", "skyscraper"}
_PEOPLE = {"person", "man", "woman", "boy", "girl"}


@dataclass(frozen=True)
class Detection:
    """An object class, model score, and inclusive pixel bounding box."""

    object_class: str
    confidence: float
    bbox: Box
    track_id: int = 0

    @property
    def center(self) -> tuple[float, float]:
        """Center of the bounding box in image pixels."""
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def reference_pixel(self) -> tuple[float, float]:
        """Use ground contact for mobile objects and center for buildings."""
        x, y = self.center
        return (x, y) if self.object_class == "building" else (x, self.bbox[3])


class Detector(Protocol):
    """Swappable source of raw detections from one unrotated BGR frame."""

    source: str

    def detect(self, frame: Image) -> list[Detection]:
        """Return bounding boxes for supported object classes."""


def _category(label: str) -> str | None:
    normalized = label.strip().lower()
    if normalized in _PEOPLE:
        return "person"
    if normalized in _VEHICLES:
        return "vehicle"
    if normalized in _BUILDINGS:
        return "building"
    return None


class YoloDetector:
    """Load a trusted local Ultralytics PT or ONNX checkpoint on CPU."""

    source = "ultralytics_yolo"

    def __init__(self, model: Path, image_size: int, confidence: float) -> None:
        if model.suffix.lower() not in {".pt", ".onnx"}:
            raise InputError("YOLO model must be a local .pt or .onnx checkpoint")
        path = local_file(model)
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise InputError("Install the optional YOLO dependencies before using a checkpoint") from error
        self.model = YOLO(str(path), task="detect")
        self.image_size = image_size
        self.confidence = confidence

    def detect(self, frame: Image) -> list[Detection]:
        """Map the model's native class labels to Floodr object categories."""
        result = self.model.predict(
            frame, device="cpu", imgsz=self.image_size, conf=self.confidence, verbose=False,
        )[0]
        if result.boxes is None:
            return []
        detections: list[Detection] = []
        # Open Images can return both a parent class and a more specific class.
        for row in result.boxes.data.cpu().tolist():
            x1, y1, x2, y2, score, label = row
            category = _category(result.names[int(label)])
            if category:
                detections.append(Detection(category, float(score), tuple(map(round, (x1, y1, x2, y2)))))
        if not detections:
            return []
        # Suppress overlapping labels within the same Floodr class.
        xywh = []
        for item in detections:
            x1, y1, x2, y2 = item.bbox
            xywh.append((x1, y1, x2 - x1 + 1, y2 - y1 + 1))
        scores = [item.confidence for item in detections]
        classes = [{"person": 0, "vehicle": 1, "building": 2}[item.object_class] for item in detections]
        indices = cv2.dnn.NMSBoxesBatched(xywh, scores, classes, 0, 0.45)
        return [detections[int(index)] for index in indices]


class SyntheticDetector:
    """Detect the colored drawings in Floodr's explicitly synthetic sample."""

    source = "synthetic_color_detector"
    _ranges = {
        "person": ((0, 193, 204), (110, 255, 255), 20),
        "vehicle": ((0, 0, 150), (100, 100, 255), 70),
        "building": ((88, 120, 175), (153, 194, 252), 250),
    }

    def detect(self, frame: Image) -> list[Detection]:
        """Find connected components matching the sample's drawing palette."""
        detections: list[Detection] = []
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
        for label, (lower, upper, minimum) in self._ranges.items():
            mask = cv2.inRange(frame, lower, upper)
            if label == "building":
                # The flooded drawing has its roof blended with the water color.
                submerged = cv2.inRange(frame, (115, 116, 126), (151, 145, 153))
                mask = cv2.bitwise_or(mask, submerged)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) >= minimum:
                    x, y, width, height = cv2.boundingRect(contour)
                    detections.append(Detection(label, 1.0, (x, y, x + width - 1, y + height - 1)))
        return sorted(detections, key=lambda item: (item.object_class, item.center))


class CentroidTracker:
    """Associate the nearest same-class centroids with one-to-one matches."""

    def __init__(self, *, max_distance_px: float = 55, max_misses: int = 4) -> None:
        self.max_distance_px = max_distance_px
        self.max_misses = max_misses
        self._next_id = 1
        self._tracks: dict[int, tuple[int, Detection]] = {}

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Advance tracks by one analyzed frame, aging unmatched IDs."""
        candidates: list[tuple[float, int, int]] = []
        for track, (_, previous) in self._tracks.items():
            px, py = previous.center
            for index, current in enumerate(detections):
                if previous.object_class == current.object_class:
                    cx, cy = current.center
                    distance = hypot(cx - px, cy - py)
                    if distance <= self.max_distance_px:
                        candidates.append((distance, track, index))
        assigned: dict[int, int] = {}
        used: set[int] = set()
        for _, track, index in sorted(candidates):
            if index not in assigned and track not in used:
                assigned[index] = track
                used.add(track)
        self._tracks = {
            track: (misses + 1, item) for track, (misses, item) in self._tracks.items()
            if track not in used and misses < self.max_misses
        }
        output: list[Detection] = []
        for index, item in enumerate(detections):
            track = assigned.get(index)
            if track is None:
                track = self._next_id
                self._next_id += 1
            tracked = Detection(item.object_class, item.confidence, item.bbox, track)
            self._tracks[track] = (0, tracked)
            output.append(tracked)
        return output
