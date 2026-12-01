"""Generate a deterministic, clearly labeled synthetic UAV and imagery bundle."""

import csv
import json
import logging
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.transform import Affine

from floodr.config import SampleSettings
from floodr.geospatial.imagery import ImageryPaths
from floodr.ingest.camera import CameraIntrinsics
from floodr.ingest.mission import MissionInputs
from floodr.ingest.telemetry import TelemetryFrame
from floodr.inputs import InputError

LOGGER = logging.getLogger(__name__)
_WIDTH, _HEIGHT = 480, 320
_GRID = Affine(1, 0, 499_940, 0, -1, 40)
_VIDEO = "synthetic_uav.avi"
_TELEMETRY = "synthetic_telemetry"
_CAMERA = "synthetic_camera.json"
_BEFORE, _AFTER = "synthetic_before.tif", "synthetic_after.tif"
_BEFORE_SAR, _AFTER_SAR = "synthetic_before_sar.tif", "synthetic_after_sar.tif"
_MANIFEST = "synthetic_manifest.json"


def _scene(*, flooded: bool) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    scene = np.full((_HEIGHT, _WIDTH, 3), (104, 144, 119), dtype=np.uint8)
    water = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
    river = [(0, 260), (123, 223), (257, 259), (480, 210), (480, 320), (0, 320)]
    cv2.fillPoly(water, [np.array(river, dtype=np.int32)], 1)
    if flooded:
        flood = [(0, 183), (131, 152), (255, 196), (378, 183), (480, 135), (480, 319), (0, 319)]
        cv2.fillPoly(water, [np.array(flood, dtype=np.int32)], 1)
    cv2.line(scene, (0, 120), (_WIDTH, 156), (66, 70, 71), 26)
    cv2.line(scene, (0, 120), (_WIDTH, 156), (191, 198, 203), 2)
    scene[water == 1] = (140, 102, 48)
    for x, y in [(74, 60), (227, 165), (350, 72)]:
        cv2.rectangle(scene, (x + 3, y + 3), (x + 42, y + 34), (63, 69, 65), -1)
        cv2.rectangle(scene, (x, y), (x + 38, y + 30), (121, 159, 221), -1)
        cv2.line(scene, (x + 19, y), (x + 19, y + 30), (86, 113, 157), 2)
    if flooded:
        cv2.fillPoly(
            water, [np.array([(331, 63), (404, 74), (392, 117), (322, 102)], dtype=np.int32)], 1
        )
        patch = water[63:118, 322:405].astype(bool)
        section = scene[63:118, 322:405]
        section[patch] = ((section[patch].astype(np.uint16) + (140, 102, 48)) // 2).astype(np.uint8)
    return scene, water


def _write_video(path: Path, settings: SampleSettings, background: NDArray[np.uint8]) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), settings.fps, (_WIDTH, _HEIGHT)
    )
    try:
        if not writer.isOpened():
            raise InputError("OpenCV could not create the synthetic MJPEG AVI")
        for index in range(settings.frame_count):
            progress = index / (settings.frame_count - 1)
            frame = background.copy()
            person_x = 118 + round(95 * progress)
            cv2.line(frame, (person_x, 86), (person_x + 2, 101), (30, 240, 251), 6)
            cv2.circle(frame, (person_x, 83), 4, (229, 249, 255), -1)
            car_x = 294 + round(133 * progress)
            car_y = 142 + round(10 * progress)
            cv2.rectangle(frame, (car_x, car_y), (car_x + 22, car_y + 12), (29, 41, 206), -1)
            cv2.rectangle(frame, (car_x + 7, car_y + 2), (car_x + 15, car_y + 10), (210, 219, 225), -1)
            cv2.rectangle(frame, (0, 0), (_WIDTH, 29), (24, 28, 31), -1)
            cv2.putText(
                frame, "SYNTHETIC UAV DEMO", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (252, 252, 252), 1, cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _srt_time(seconds: float) -> str:
    whole, milliseconds = divmod(round(seconds * 1000), 1000)
    minutes, seconds = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def _write_telemetry(directory: Path, settings: SampleSettings) -> None:
    rows = [
        asdict(TelemetryFrame(
            frame_index=index,
            timestamp_s=index / settings.fps,
            latitude_deg=0.0,
            longitude_deg=3.0,
            altitude_agl_m=100.0,
            altitude_msl_m=100.0,
            yaw_deg=0.0,
            pitch_deg=-90.0,
            roll_deg=0.0,
            synthetic=True,
        ))
        for index in range(settings.frame_count)
    ]
    _write_json(directory / f"{_TELEMETRY}.json", rows)
    with (directory / f"{_TELEMETRY}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (directory / f"{_TELEMETRY}.srt").open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            start = _srt_time(index / settings.fps)
            end = _srt_time((index + 1) / settings.fps)
            fields = " ".join(
                f"[{key}: {str(value).lower()}]"
                for key, value in row.items() if key not in {"frame_index", "timestamp_s"}
            )
            handle.write(f"{index + 1}\n{start} --> {end}\n{fields}\n\n")


def _write_raster(path: Path, bands: NDArray[np.uint8], product: str) -> None:
    count, height, width = bands.shape
    with rasterio.open(
        path, "w", driver="GTiff", width=width, height=height, count=count,
        dtype="uint8", crs="EPSG:32631", transform=_GRID,
        nodata=0, compress="deflate",
    ) as dataset:
        dataset.write(bands)
        dataset.update_tags(synthetic="true", product=product, schema_version="1")


def _write_imagery(directory: Path, settings: SampleSettings) -> NDArray[np.uint8]:
    for flooded, optical_name, sar_name in [
        (False, _BEFORE, _BEFORE_SAR), (True, _AFTER, _AFTER_SAR)
    ]:
        scene, water = _scene(flooded=flooded)
        rgb = cv2.resize(scene[:, :, ::-1], (120, 80), interpolation=cv2.INTER_AREA)
        _write_raster(directory / optical_name, rgb.transpose(2, 0, 1), "synthetic RGB")
        if settings.include_sar:
            water_cells = cv2.resize(water, (120, 80), interpolation=cv2.INTER_NEAREST)
            sar = np.where(water_cells, 24, 152).astype(np.uint8)
            _write_raster(directory / sar_name, sar[None, :, :], "synthetic SAR proxy")
    return scene


def sample_inputs(directory: Path) -> MissionInputs:
    """Find the known sample filenames without taking paths from a manifest."""
    before_sar, after_sar = directory / _BEFORE_SAR, directory / _AFTER_SAR
    return MissionInputs(
        video=directory / _VIDEO,
        telemetry=directory / f"{_TELEMETRY}.csv",
        camera=directory / _CAMERA,
        imagery=ImageryPaths(
            before=directory / _BEFORE, after=directory / _AFTER,
            before_sar=before_sar if before_sar.exists() else None,
            after_sar=after_sar if after_sar.exists() else None,
        ),
    )


def generate_sample(destination: Path, settings: SampleSettings) -> Path:
    """Build an offline sample in a temporary directory before publishing it."""
    if destination.exists() or destination.is_symlink():
        raise InputError("Sample directory already exists; choose a new output directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".floodr-", dir=destination.parent) as temporary:
        directory = Path(temporary) / "bundle"
        directory.mkdir()
        scene = _write_imagery(directory, settings)
        _write_video(directory / _VIDEO, settings, scene)
        _write_telemetry(directory, settings)
        _write_json(
            directory / _CAMERA,
            asdict(CameraIntrinsics(
                image_width=_WIDTH,
                image_height=_HEIGHT,
                fx_px=400.0,
                fy_px=400.0,
                cx_px=(_WIDTH - 1) / 2,
                cy_px=(_HEIGHT - 1) / 2,
                distortion_coefficients=(),
                synthetic=True,
            )),
        )
        _write_json(
            directory / _MANIFEST,
            {
                "schema_version": 1,
                "synthetic": True,
                "description": "Generated drawings, fictional UAV measurements and simulated rasters.",
                "video_settings": asdict(settings),
                "files": sorted([path.name for path in directory.iterdir()] + [_MANIFEST]),
            },
        )
        if destination.exists() or destination.is_symlink():
            raise InputError("Sample directory already exists; choose a new output directory")
        directory.rename(destination)
    LOGGER.info("Generated %d synthetic frames", settings.frame_count)
    return destination
