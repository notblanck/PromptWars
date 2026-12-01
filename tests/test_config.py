"""Check defaults, overrides, and unsafe or malformed settings."""

from pathlib import Path

import pytest

from floodr.config import SampleSettings, Settings, load_settings
from floodr.inputs import InputError


def test_yaml_overrides_keep_other_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("sample:\n  fps: 15\n  include_sar: false\ningest:\n  timestamp_tolerance_ms: 3.5\n")
    assert load_settings() == Settings()
    assert load_settings(path) == Settings(SampleSettings(48, 15, False), 3.5)


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [
        ("sample: {fps: 12, fps: 15}", "unique strings"),
        ("sample: &repeat {fps: 12}\ningest: *repeat", "anchors"),
        ("sample: !!python/name:builtins.len ''", "Invalid YAML"),
        ("sample: {framerate: 12}", "unsupported fields"),
        ("sample: {fps: true}", "must be an integer"),
        ("sample: {frame_count: 1}", "must be an integer"),
        ("sample: {include_sar: 'false'}", "must be true or false"),
        ("ingest: {timestamp_tolerance_ms: .inf}", "finite number"),
        ("[]", "must be a mapping"),
    ],
)
def test_invalid_settings(tmp_path: Path, yaml_text: str, message: str) -> None:
    path = tmp_path / "sample.yaml"
    path.write_text(yaml_text)
    with pytest.raises(InputError, match=message):
        load_settings(path)


def test_config_file_size_is_bounded(tmp_path: Path) -> None:
    path = tmp_path / "large.yaml"
    path.write_text(" " * (64 * 1024 + 1))
    with pytest.raises(InputError, match="byte limit"):
        load_settings(path)
