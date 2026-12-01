"""Coordinate local data validation and describe the validated inputs."""

import logging
from dataclasses import dataclass
from pathlib import Path

from floodr.config import Settings
from floodr.geospatial.imagery import ImageryPaths, RasterInfo, inspect_imagery
from floodr.ingest.camera import load_camera
from floodr.ingest.telemetry import load_telemetry
from floodr.ingest.video import VideoInfo, align_frames, open_video

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MissionInputs:
    """Paths to one UAV recording and any optional imagery."""

    video: Path
    telemetry: Path
    camera: Path
    imagery: ImageryPaths | None = None


@dataclass(frozen=True)
class MissionSummary:
    """Machine-readable overview with synthetic provenance per input."""

    schema_version: int
    frame_count: int
    duration_s: float
    video: VideoInfo
    telemetry_synthetic: bool
    camera_synthetic: bool
    imagery: dict[str, RasterInfo]
    synthetic: bool


def validate_mission(inputs: MissionInputs, settings: Settings) -> MissionSummary:
    """Read the mission once and return a summary only after validation succeeds."""
    camera = load_camera(inputs.camera)
    telemetry = load_telemetry(inputs.telemetry)
    imagery = inspect_imagery(inputs.imagery) if inputs.imagery else {}
    with open_video(inputs.video, camera) as (video, images):
        frames = align_frames(images, video, telemetry,
                              tolerance_ms=settings.timestamp_tolerance_ms)
        count = sum(1 for _ in frames)

    telemetry_synthetic = any(record.synthetic for record in telemetry)
    synthetic = video.synthetic or camera.synthetic or telemetry_synthetic
    synthetic = synthetic or any(info.synthetic for info in imagery.values())
    LOGGER.info("Validated %d frames and %d imagery layers%s", count, len(imagery),
                " (includes synthetic data)" if synthetic else "")
    return MissionSummary(
        schema_version=1,
        frame_count=count,
        duration_s=round(count / video.fps, 6),
        video=video,
        telemetry_synthetic=telemetry_synthetic,
        camera_synthetic=camera.synthetic,
        imagery=imagery,
        synthetic=synthetic,
    )
