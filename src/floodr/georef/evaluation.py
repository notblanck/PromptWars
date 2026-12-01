"""Measure WGS 84 positional error and report a reproducible pose-noise study."""

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from floodr.georef.projection import GEOD, GroundPoint, GroundProjector
from floodr.ingest.camera import CameraIntrinsics
from floodr.ingest.telemetry import TelemetryFrame
from floodr.inputs import InputError


@dataclass(frozen=True)
class Accuracy:
    """Metric residuals against known positions."""

    count: int
    mean_m: float
    median_m: float
    rmse_m: float
    p90_m: float
    passed: bool


@dataclass(frozen=True)
class ControlKey:
    """Identify one independent object match within a sampled frame."""

    frame_index: int
    object_class: str
    track_id: int | None = None


def measure(pairs: list[tuple[GroundPoint, GroundPoint]]) -> tuple[Accuracy, list[float]]:
    """Compare estimates and surveyed references on the WGS 84 ellipsoid."""
    if not pairs:
        raise InputError("Accuracy evaluation requires matched control points")
    errors = [
        GEOD.inv(estimate.longitude, estimate.latitude, actual.longitude, actual.latitude)[2]
        for estimate, actual in pairs
    ]
    values = np.asarray(errors)
    mean = float(values.mean())
    return Accuracy(
        len(errors), mean, float(np.median(values)), float(np.sqrt(np.mean(values ** 2))),
        float(np.percentile(values, 90)), mean <= 10.0,
    ), errors


def simulate_noise(trials: int = 150) -> list[dict[str, object]]:
    """Project independent nadir controls under seeded Gaussian pose noise."""
    rng = np.random.default_rng(2026)
    camera = CameraIntrinsics(480, 320, 400, 400, 239.5, 159.5, (), True)
    pose = TelemetryFrame(0, 0, 0, 3, 100, 100, 0, -90, 0, True)
    pixels = [(239.5, 159.5), (359.5, 79.5), (159.5, 259.5)]
    controls: list[GroundPoint] = []
    for east, north in ((0, 0), (30, 20), (-20, -25)):
        lon, lat, _ = GEOD.fwd(3, 0, np.degrees(np.arctan2(east, north)), np.hypot(east, north))
        controls.append(GroundPoint(lat, lon))
    projector = GroundProjector(camera)
    scenarios: list[dict[str, object]] = []
    for multiplier in (0, 1, 2, 4, 8):
        pairs: list[tuple[GroundPoint, GroundPoint]] = []
        for _ in range(trials):
            east, north, altitude, yaw, pitch, roll = rng.normal(size=6) * multiplier
            lon, lat, _ = GEOD.fwd(3, 0, np.degrees(np.arctan2(east, north)), np.hypot(east, north) * 1.5)
            noisy = replace(pose, longitude_deg=lon, latitude_deg=lat, altitude_agl_m=100 + 2 * altitude,
                            yaw_deg=yaw, pitch_deg=-90 + pitch, roll_deg=roll)
            pairs.extend((point, truth) for point, truth in zip(projector.project(pixels, noisy), controls)
                         if point is not None)
        accuracy, _ = measure(pairs)
        scenarios.append({"noise_multiplier": multiplier, "synthetic": True, **asdict(accuracy)})
    return scenarios


def read_controls(path: Path) -> dict[ControlKey, GroundPoint]:
    """Read WGS 84 controls by frame and class with optional track IDs."""
    from floodr.inputs import number, read_text

    rows = csv.DictReader(read_text(path, 1024 * 1024).splitlines(), strict=True)
    required = {"frame_index", "object_class", "latitude", "longitude"}
    fields = rows.fieldnames or []
    if len(set(fields)) != len(fields) or not required <= set(fields) <= required | {"track_id"}:
        raise InputError("Control CSV needs frame_index, object_class, latitude, longitude, and optional track_id")
    controls: dict[ControlKey, GroundPoint] = {}
    try:
        for row in rows:
            key = ControlKey(int(row["frame_index"]), row["object_class"],
                             int(row["track_id"]) if row.get("track_id") else None)
            if (None in row or key.frame_index < 0 or (key.track_id is not None and key.track_id < 1)
                    or key.object_class not in {"person", "vehicle", "building"} or key in controls):
                raise InputError("Control points need unique, valid frame, class and optional track IDs")
            controls[key] = GroundPoint(
                number(float(row["latitude"]), "control latitude", -90, 90),
                number(float(row["longitude"]), "control longitude", -180, 180),
            )
    except (TypeError, ValueError, csv.Error) as error:
        raise InputError(f"Invalid control CSV: {error}") from error
    if not controls:
        raise InputError("Control CSV is empty")
    return controls


def write_report(
    directory: Path, accuracy: Accuracy | None, errors: list[dict[str, object]], *, synthetic: bool,
    expected_controls: int,
) -> None:
    """Write JSON residuals, a Markdown report and an independent simulation plot."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    directory.mkdir(parents=True, exist_ok=True)
    scenarios = simulate_noise()
    summary = asdict(accuracy) if accuracy else None
    (directory / "accuracy.json").write_text(json.dumps({
        "synthetic": synthetic, "target_mean_m": 10, "control_accuracy": summary,
        "expected_controls": expected_controls, "object_errors": errors, "synthetic_noise": scenarios,
    }, indent=2), encoding="utf-8")

    title = "Synthetic controls" if synthetic else "Supplied controls"
    lines = ["# Georeferencing evaluation", "", f"**{title}**", ""]
    if accuracy:
        result = "PASS" if accuracy.passed else "FAIL"
        if expected_controls != accuracy.count:
            result = "INCOMPLETE"
        lines.extend([
            f"{accuracy.count}/{expected_controls} matched controls. Mean {accuracy.mean_m:.2f} m, "
            f"median {accuracy.median_m:.2f} m, RMSE {accuracy.rmse_m:.2f} m, "
            f"90th percentile {accuracy.p90_m:.2f} m. Target mean ≤ 10 m. **{result}**.",
        ])
    else:
        lines.append("No matched controls. Accuracy against the 10 m target is unverified.")
    lines.extend([
        "", "## Synthetic noise study", "",
        "One noise unit is 1.5 m GNSS horizontal standard deviation per axis, "
        "2 m AGL and 1° per orientation axis. Three known nadir controls and 150 trials per level.",
        "", "| Noise units | Mean (m) | Median (m) | RMSE (m) | P90 (m) | Target |",
        "| ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in scenarios:
        result = "PASS" if row["passed"] else "FAIL"
        lines.append(
            f"| {row['noise_multiplier']} | {row['mean_m']:.2f} | {row['median_m']:.2f} | "
            f"{row['rmse_m']:.2f} | {row['p90_m']:.2f} | {result} |"
        )
    lines.extend(["", "![Synthetic pose noise plot](synthetic_pose_noise.png)", "",
                  "The synthetic study measures sensitivity under a flat-ground assumption. "
                  "Real flight accuracy requires surveyed controls and representative camera poses.", ""])
    (directory / "README.md").write_text("\n".join(lines), encoding="utf-8")
    figure = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    x = [row["noise_multiplier"] for row in scenarios]
    for key, label in (("mean_m", "Mean"), ("p90_m", "90th percentile")):
        axes.plot(x, [row[key] for row in scenarios], marker="o", label=label)
    axes.axhline(10, color="#ad243e", linestyle="--", label="10 m mean target")
    axes.set(xlabel="Pose noise multiplier (synthetic)", ylabel="Position error (m)")
    axes.set_title("Georeferencing sensitivity to pose noise")
    axes.grid(alpha=0.25)
    axes.legend()
    figure.savefig(directory / "synthetic_pose_noise.png", dpi=125)
