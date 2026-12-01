"""Load and validate Phase 1 settings from YAML."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from yaml.nodes import MappingNode
from yaml.tokens import AliasToken, AnchorToken

from floodr.inputs import InputError, boolean, check_fields, integer, mapping, number, read_text

MAX_CONFIG_BYTES = 64 * 1024


@dataclass(frozen=True)
class SampleSettings:
    """Parameters for a short, CPU-friendly synthetic video."""

    frame_count: int = 48
    fps: int = 12
    include_sar: bool = True


@dataclass(frozen=True)
class Settings:
    """Settings used by the demo generator and mission validator."""

    sample: SampleSettings = SampleSettings()
    timestamp_tolerance_ms: float = 20.0


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(
        self, node: MappingNode, deep: bool = False
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in fields:
                raise InputError("YAML keys must be unique strings")
            fields[key] = self.construct_object(value_node, deep=deep)
        return fields


def read_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a bounded YAML mapping without custom tags, anchors or aliases."""
    data = read_text(path, MAX_CONFIG_BYTES)
    try:
        if any(isinstance(token, (AliasToken, AnchorToken)) for token in yaml.scan(data)):
            raise InputError("YAML aliases and anchors are unsupported")
        return mapping(yaml.load(data, Loader=_ConfigLoader), "Configuration")
    except InputError:
        raise
    except (yaml.YAMLError, RecursionError, ValueError) as error:
        raise InputError(f"Invalid YAML in {path.name!r}") from error


def load_settings(path: Path | None = None) -> Settings:
    """Read optional YAML overrides with safe constructors and strict keys."""
    defaults = Settings()
    if path is None:
        return defaults

    root = read_yaml_mapping(path)
    check_fields(root, "Configuration", required=set(), optional={"sample", "ingest"})

    sample = mapping(root.get("sample", {}), "sample")
    check_fields(sample, "sample", required=set(), optional={"frame_count", "fps", "include_sar"})
    ingest = mapping(root.get("ingest", {}), "ingest")
    check_fields(ingest, "ingest", required=set(), optional={"timestamp_tolerance_ms"})

    return Settings(
        sample=SampleSettings(
            frame_count=integer(
                sample.get("frame_count", defaults.sample.frame_count),
                "sample.frame_count", 2, 600,
            ),
            fps=integer(sample.get("fps", defaults.sample.fps), "sample.fps", 1, 60),
            include_sar=boolean(
                sample.get("include_sar", defaults.sample.include_sar), "sample.include_sar"
            ),
        ),
        timestamp_tolerance_ms=number(
            ingest.get("timestamp_tolerance_ms", defaults.timestamp_tolerance_ms),
            "ingest.timestamp_tolerance_ms", 0, 500,
        ),
    )
