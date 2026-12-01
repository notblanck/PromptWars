"""Exercise Floodr through its installed command-line entry point."""

import json
import subprocess
import sys
from pathlib import Path


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "floodr", *args],
                          capture_output=True, text=True, timeout=15)


def test_offline_cli_smoke(tmp_path: Path) -> None:
    bundle = tmp_path / "synthetic_demo"
    generated = _run("--verbose", "generate-sample", "--output", str(bundle))
    assert generated.returncode == 0, generated.stderr
    assert "Generated 48 synthetic frames" in generated.stderr

    manifest_path = bundle / "synthetic_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["synthetic"] is True
    assert manifest["files"] == sorted(path.name for path in bundle.iterdir())
    assert all(name.startswith("synthetic_") for name in manifest["files"])

    validated = _run("validate", "--sample", str(bundle))
    assert validated.returncode == 0, validated.stderr
    summary = json.loads(validated.stdout)
    assert summary["frame_count"] == 48
    assert summary["duration_s"] == 4.0
    assert summary["video"] == {"width": 480, "height": 320, "fps": 12.0, "synthetic": True}
    assert summary["synthetic"] is True
    assert all(layer["synthetic"] for layer in summary["imagery"].values())

    rerun = _run("generate-sample", "--output", str(bundle))
    assert rerun.returncode == 1
    assert "already exists" in rerun.stderr
    assert json.loads(manifest_path.read_text()) == manifest


def test_explicit_paths_without_imagery_are_supported(sample_dir: Path) -> None:
    result = _run(
        "validate", "--video", str(sample_dir / "synthetic_uav.avi"),
        "--telemetry", str(sample_dir / "synthetic_telemetry.json"),
        "--camera", str(sample_dir / "synthetic_camera.json"),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["imagery"] == {}


def test_explicit_imagery_requires_a_pair(sample_dir: Path) -> None:
    files = (
        "validate", "--video", str(sample_dir / "synthetic_uav.avi"),
        "--telemetry", str(sample_dir / "synthetic_telemetry.srt"),
        "--camera", str(sample_dir / "synthetic_camera.json"),
        "--before", str(sample_dir / "synthetic_before.tif"),
    )
    incomplete = _run(*files)
    assert incomplete.returncode == 1
    assert "requires both --before and --after" in incomplete.stderr

    result = _run(*files, "--after", str(sample_dir / "synthetic_after.tif"))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["imagery"].keys() == {"before", "after"}


def test_sar_can_be_disabled_in_config(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("sample: {include_sar: false, frame_count: 5}\n")
    bundle = tmp_path / "synthetic_no_sar"
    generated = _run("--config", str(config), "generate-sample", "--output", str(bundle))
    assert generated.returncode == 0, generated.stderr
    result = _run("validate", "--sample", str(bundle))
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["frame_count"] == 5
    assert summary["imagery"].keys() == {"before", "after"}


def test_cli_invalid_arguments_report_a_useful_error(tmp_path: Path) -> None:
    failed = _run("validate", "--sample", str(tmp_path), "--video", "other.avi")
    assert failed.returncode == 1
    assert "Use --sample by itself" in failed.stderr
    assert not failed.stdout
