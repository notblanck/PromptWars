"""Validate per-facility inventories and configurable priority weights."""

from dataclasses import dataclass
from pathlib import Path

from floodr.config import read_yaml_mapping
from floodr.inputs import InputError, check_fields, integer, mapping, number

KINDS = ("teams", "boats", "ambulances", "supplies")
DEFAULT_WEIGHTS = {"people": 35.0, "damage": 25.0, "population": 15.0,
                   "vulnerability": 15.0, "accessibility": 10.0}
_DEFAULT_SAMPLE = {
    "hospital": {"teams": 1, "boats": 0, "ambulances": 1, "supplies": 24},
    "shelter": {"teams": 1, "boats": 1, "ambulances": 0, "supplies": 36},
    "fire": {"teams": 1, "boats": 1, "ambulances": 0, "supplies": 24},
}


@dataclass(frozen=True)
class PlanningSettings:
    """Priority formula and available resources."""

    weights: dict[str, float]
    resources: dict[str, dict[str, int]]


def load_planning(path: Path | None, *, synthetic_demo: bool) -> PlanningSettings:
    """Read explicit local inventories or use the fictional demo inventory."""
    if path is None:
        return PlanningSettings(
            DEFAULT_WEIGHTS.copy(),
            {key: value.copy() for key, value in _DEFAULT_SAMPLE.items()} if synthetic_demo else {},
        )
    fields = read_yaml_mapping(path)
    check_fields(fields, "Planning configuration", required={"facilities"}, optional={"risk_weights", "synthetic"})
    if fields.get("synthetic", False) is not False and not synthetic_demo:
        raise InputError("A real mission requires resources from a live inventory")
    weights = DEFAULT_WEIGHTS.copy()
    overrides = mapping(fields.get("risk_weights", {}), "risk_weights")
    check_fields(overrides, "risk_weights", required=set(), optional=set(weights))
    for name, value in overrides.items():
        weights[name] = number(value, f"risk_weights.{name}", 0, 100)
    if sum(weights.values()) == 0:
        raise InputError("At least one risk weight must be positive")

    resources: dict[str, dict[str, int]] = {}
    for key, values in mapping(fields["facilities"], "facilities").items():
        resource = mapping(values, f"resources.{key}")
        check_fields(resource, f"resources.{key}", required=set(), optional=set(KINDS))
        resources[key] = {
            kind: integer(resource.get(kind, 0), f"resources.{key}.{kind}", 0, 100_000)
            for kind in KINDS
        }
    return PlanningSettings(weights, resources)
