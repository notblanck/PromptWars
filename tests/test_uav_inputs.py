"""Check telemetry formats, camera geometry, and alignment with the decoder."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from floodr.config import Settings
from floodr.ingest.camera import load_camera
from floodr.ingest.mission import MissionInputs, validate_mission
from floodr.ingest.sample import sample_inputs
from floodr.ingest.telemetry import load_telemetry
from floodr.ingest.video import align_frames, open_video
from floodr.inputs import InputError


@pytest.mark.parametrize("extension", ["csv", "json", "srt"])
def test_all_telemetry_formats_align_with_video(sample_dir: Path, extension: str) -> None:
    mission = sample_inputs(sample_dir)
    path = sample_dir / f"synthetic_telemetry.{extension}"
    frames = load_telemetry(path)
    canonical = load_telemetry(mission.telemetry)
    assert len(frames) == len(canonical) == 48
    for row, reference in zip(frames, canonical, strict=True):
        assert row.timestamp_s == pytest.approx(reference.timestamp_s, abs=0.0005)
        assert replace(row, timestamp_s=reference.timestamp_s) == reference
    assert validate_mission(replace(mission, telemetry=path), Settings()).frame_count == 48


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("latitude_deg", 91, "latitude_deg must be a finite number"),
        ("yaw_deg", float("nan"), "yaw_deg must be a finite number"),
        ("longitude_deg", "3", "longitude_deg must be a finite number"),
        ("synthetic", 1, "synthetic must be true or false"),
        ("frame_index", 2, "Expected frame_index 0"),
    ],
)
def test_invalid_telemetry_values(
    sample_dir: Path, tmp_path: Path, field: str, value: object, message: str
) -> None:
    rows = json.loads((sample_dir / "synthetic_telemetry.json").read_text())
    rows[0][field] = value
    path = tmp_path / "input.json"
    path.write_text(json.dumps(rows))
    with pytest.raises(InputError, match=message):
        load_telemetry(path)


def test_duplicate_telemetry_timestamp(sample_dir: Path, tmp_path: Path) -> None:
    rows = json.loads((sample_dir / "synthetic_telemetry.json").read_text())
    rows[1]["timestamp_s"] = rows[0]["timestamp_s"]
    path = tmp_path / "input.json"
    path.write_text(json.dumps(rows))
    with pytest.raises(InputError, match="timestamp_s must increase"):
        load_telemetry(path)


def test_extra_csv_column_fails(sample_dir: Path, tmp_path: Path) -> None:
    rows = (sample_dir / "synthetic_telemetry.csv").read_text().splitlines()
    path = tmp_path / "input.csv"
    path.write_text(rows[0] + "\n" + rows[1] + ",unexpected\n")
    with pytest.raises(InputError, match="mapping with string keys"):
        load_telemetry(path)


def test_srt_dji_gimbal_fields_and_explicit_altitude(tmp_path: Path) -> None:
    path = tmp_path / "frame.srt"
    heading = '1\n00:00:00,000 --> 00:00:00,083\n<font size="28">FrameCnt: 1\n'
    body = "[latitude: 12.5] [longitude: -13.5] [gb_yaw: -30 gb_pitch: -85 gb_roll: 1]"
    path.write_text(heading + body + " [altitude_agl_m: 50 altitude_msl_m: 250]</font>")
    (row,) = load_telemetry(path)
    assert (row.latitude_deg, row.longitude_deg, row.yaw_deg) == (12.5, -13.5, -30)
    assert (row.altitude_agl_m, row.altitude_msl_m) == (50, 250)
    path.write_text(heading + body + " [rel_alt: 50 abs_alt: 250]</font>")
    with pytest.raises(InputError, match="missing fields.*altitude_agl_m"):
        load_telemetry(path)


def test_physical_calibration_converts_both_axes(sample_dir: Path, tmp_path: Path) -> None:
    calibration = json.loads((sample_dir / "synthetic_camera.json").read_text())
    calibration.pop("fx_px")
    calibration.pop("fy_px")
    calibration.update(focal_length_mm=5, sensor_width_mm=6, sensor_height_mm=4)
    path = tmp_path / "physical.json"
    path.write_text(json.dumps(calibration))
    camera = load_camera(path)
    assert camera.fx_px == pytest.approx(400)
    assert camera.fy_px == pytest.approx(400)
    assert camera.synthetic is True


def test_calibration_disallows_duplicate_json_keys(tmp_path: Path) -> None:
    path = tmp_path / "camera.json"
    path.write_text('{"fx_px": 400, "fx_px": 800}')
    with pytest.raises(InputError, match="Duplicate JSON key"):
        load_camera(path)


def test_video_requires_matching_camera_dimensions(sample_dir: Path, tmp_path: Path) -> None:
    mission = sample_inputs(sample_dir)
    calibration = json.loads(mission.camera.read_text())
    calibration["image_width"] += 1
    path = tmp_path / "camera.json"
    path.write_text(json.dumps(calibration))
    with pytest.raises(InputError, match="Video is 480x320, camera calibration is 481x320"):
        validate_mission(replace(mission, camera=path, imagery=None), Settings())


def test_invalid_video_container_is_rejected(sample_dir: Path, tmp_path: Path) -> None:
    path = tmp_path / "invalid.mp4"
    path.write_bytes(b"unsupported container")
    mission = sample_inputs(sample_dir)
    with pytest.raises(InputError, match="supported container header"):
        validate_mission(MissionInputs(path, mission.telemetry, mission.camera), Settings())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("too_short", "Missing telemetry for video frame 47"),
        ("too_long", "Video ended before telemetry record for frame 48"),
        ("timing_drift", "Telemetry timestamp drift at frame 0"),
    ],
)
def test_frame_alignment_rejects_mismatches(sample_dir: Path, change: str, message: str) -> None:
    mission = sample_inputs(sample_dir)
    frames = load_telemetry(mission.telemetry)
    if change == "too_short":
        frames.pop()
    elif change == "too_long":
        frames.append(replace(frames[-1], frame_index=48, timestamp_s=4.0))
    else:
        frames[0] = replace(frames[0], timestamp_s=0.04)
    with open_video(mission.video, load_camera(mission.camera)) as (video, images):
        with pytest.raises(InputError, match=message):
            list(align_frames(images, video, frames, tolerance_ms=20))


def test_video_returns_matching_telemetry_and_bgr_frames(sample_dir: Path) -> None:
    mission = sample_inputs(sample_dir)
    frames = load_telemetry(mission.telemetry)
    with open_video(mission.video, load_camera(mission.camera)) as (video, images):
        first = next(align_frames(images, video, frames, tolerance_ms=20))
        assert first.telemetry == frames[0]
        assert first.image.shape == (320, 480, 3)
        assert first.image.dtype == np.uint8
