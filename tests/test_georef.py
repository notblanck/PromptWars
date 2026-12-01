"""Verify coordinate conventions with independent WGS 84 control values."""

from dataclasses import replace
from pathlib import Path

import pytest

from floodr.georef.evaluation import ControlKey, measure, read_controls, simulate_noise
from floodr.georef.projection import GEOD, GroundPoint, GroundProjector
from floodr.ingest.camera import CameraIntrinsics
from floodr.ingest.telemetry import TelemetryFrame
from floodr.inputs import InputError


CAMERA = CameraIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0, ())
POSE = TelemetryFrame(0, 0, 13.1, 79.0, 100.0, 220.0, 0, -90, 0)


def test_nadir_center_is_directly_below_aircraft() -> None:
    (position,) = GroundProjector(CAMERA).project([(320, 240)], POSE)
    assert position is not None
    assert position.latitude == pytest.approx(POSE.latitude_deg, abs=1e-10)
    assert position.longitude == pytest.approx(POSE.longitude_deg, abs=1e-10)


@pytest.mark.parametrize(("yaw", "expected_bearing"), [(0, 90), (90, 180), (-90, 0)])
def test_nadir_image_right_offsets_are_east_then_rotate_with_yaw(yaw: float, expected_bearing: float) -> None:
    pose = replace(POSE, yaw_deg=yaw)
    (position,) = GroundProjector(CAMERA).project([(420, 240)], pose)
    assert position is not None
    longitude, latitude, _ = GEOD.fwd(POSE.longitude_deg, POSE.latitude_deg, expected_bearing, 20.0)
    assert position == GroundPoint(pytest.approx(latitude, abs=1e-8), pytest.approx(longitude, abs=1e-8))


def test_roll_and_distortion_use_image_axis_conventions() -> None:
    camera = replace(CAMERA, distortion_coefficients=(0.15, 0, 0, 0, 0))
    pose = replace(POSE, roll_deg=90)
    x = 320 + 500 * 0.2 * (1 + 0.15 * 0.2 ** 2)
    (position,) = GroundProjector(camera).project([(x, 240)], pose)
    assert position is not None
    longitude, latitude, _ = GEOD.fwd(pose.longitude_deg, pose.latitude_deg, 180, 20)
    assert position == GroundPoint(pytest.approx(latitude, abs=1e-8), pytest.approx(longitude, abs=1e-8))


def test_flat_ground_height_and_horizon_intersections() -> None:
    projector = GroundProjector(CAMERA)
    assert projector.project([(320, 240)], replace(POSE, pitch_deg=0)) == [None]
    assert projector.project([(320, 240)], POSE, ground_msl_m=225) == [None]
    (position,) = projector.project([(420, 240)], POSE, ground_msl_m=170)
    assert position is not None
    _, _, distance = GEOD.inv(POSE.longitude_deg, POSE.latitude_deg, position.longitude, position.latitude)
    assert distance == pytest.approx(10, abs=1e-6)


def test_accuracy_threshold_and_noise_sensitivity() -> None:
    truth = GroundPoint(13, 79)
    offset_lon, offset_lat, _ = GEOD.fwd(79, 13, 0, 22)
    accuracy, errors = measure([(truth, truth), (GroundPoint(offset_lat, offset_lon), truth)])
    assert errors == pytest.approx([0, 22], abs=1e-7)
    assert accuracy.mean_m == pytest.approx(11)
    assert accuracy.median_m == pytest.approx(11)
    assert accuracy.rmse_m == pytest.approx(15.556349)
    assert accuracy.p90_m == pytest.approx(19.8)
    assert not accuracy.passed
    estimates = simulate_noise(50)
    assert estimates[0]["mean_m"] == pytest.approx(0, abs=1e-7)
    assert estimates[1]["passed"] is True
    assert estimates[-1]["passed"] is False


def test_controls_can_specify_multiple_tracks_of_the_same_class(tmp_path: Path) -> None:
    path = tmp_path / "truth.csv"
    header = "frame_index,object_class,track_id,latitude,longitude\n"
    path.write_text(header + "0,person,2,12,3\n0,person,3,13,3\n")
    assert read_controls(path) == {ControlKey(0, "person", 2): GroundPoint(12, 3),
                                   ControlKey(0, "person", 3): GroundPoint(13, 3)}
    path.write_text(header + "0,person,2,12,3\n0,person,2,13,3\n")
    with pytest.raises(InputError, match="unique"):
        read_controls(path)
