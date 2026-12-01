"""Stream a constant-frame-rate video alongside normalized telemetry."""

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from floodr.ingest.camera import MAX_FRAME_PIXELS, CameraIntrinsics
from floodr.ingest.telemetry import MAX_FRAMES, TelemetryFrame
from floodr.inputs import InputError, is_synthetic, local_file


@dataclass(frozen=True)
class VideoInfo:
    """Geometry and cadence reported by the decoder."""

    width: int
    height: int
    fps: float
    synthetic: bool


@dataclass(frozen=True)
class Frame:
    """An unrotated BGR image and its matching telemetry record."""

    image: NDArray[np.uint8]
    telemetry: TelemetryFrame


def _check_container(path: Path) -> None:
    with path.open("rb") as source:
        header = source.read(12)
    suffix = path.suffix.lower()
    if suffix == ".avi" and header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        return
    if suffix in {".mp4", ".mov"} and header[4:8] == b"ftyp":
        return
    raise InputError("Video must be a local AVI, MP4, or MOV with a supported container header")


def _decode(capture: cv2.VideoCapture, video: VideoInfo) -> Iterator[NDArray[np.uint8]]:
    expected_shape = (video.height, video.width, 3)
    for index in range(MAX_FRAMES + 1):
        ok, image = capture.read()
        if not ok:
            return
        if index == MAX_FRAMES:
            raise InputError(f"Video exceeds the maximum of {MAX_FRAMES:,} frames")
        if image.shape != expected_shape or image.dtype != np.uint8:
            raise InputError("Decoded video frame changed size or pixel format")
        # Some backends return 0 when presentation timestamps are unavailable.
        timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
        if timestamp_ms > 0 and abs(timestamp_ms - index * 1000 / video.fps) > 500 / video.fps:
            raise InputError(f"Video timestamps depart from constant frame rate at frame {index}")
        yield image


@contextmanager
def open_video(
    path: Path, camera: CameraIntrinsics
) -> Iterator[tuple[VideoInfo, Iterator[NDArray[np.uint8]]]]:
    """Return decoder metadata and a frame iterator scoped to the open file."""
    source = local_file(path)
    _check_container(source)
    capture = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise InputError(f"Could not decode video {path.name!r}")
        # The calibration applies to raw encoded dimensions, before display rotation.
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if width <= 0 or height <= 0 or width * height > MAX_FRAME_PIXELS:
            raise InputError(f"Video must have between 1 and {MAX_FRAME_PIXELS:,} pixels per frame")
        if not math.isfinite(fps) or not 0 < fps <= 240:
            raise InputError("Video must report a frame rate greater than 0 and at most 240 FPS")
        if (width, height) != (camera.image_width, camera.image_height):
            raise InputError(
                f"Video is {width}x{height}, camera calibration is "
                f"{camera.image_width}x{camera.image_height}"
            )
        video = VideoInfo(width, height, fps, is_synthetic(path) or is_synthetic(source))
        yield video, _decode(capture, video)
    finally:
        capture.release()


def align_frames(
    images: Iterator[NDArray[np.uint8]],
    video: VideoInfo,
    telemetry: Sequence[TelemetryFrame],
    *,
    tolerance_ms: float,
) -> Iterator[Frame]:
    """Match frames by index and verify their elapsed clip time."""
    tolerance_s = min(tolerance_ms / 1000, 0.5 / video.fps)
    for index, (image, record) in enumerate(zip_longest(images, telemetry)):
        if image is None:
            raise InputError(f"Video ended before telemetry record for frame {index}")
        if record is None:
            raise InputError(f"Missing telemetry for video frame {index}")
        if record.frame_index != index:
            raise InputError(f"Expected telemetry for frame {index}, found {record.frame_index}")
        drift_s = abs(record.timestamp_s - index / video.fps)
        if drift_s > tolerance_s + 1e-9:
            raise InputError(
                f"Telemetry timestamp drift at frame {index}: "
                f"{drift_s * 1000:.1f} ms exceeds {tolerance_s * 1000:.1f} ms"
            )
        yield Frame(image, record)
