"""Validation shared by Floodr's local file readers."""

import json
from pathlib import Path
from typing import Any


class InputError(ValueError):
    """An input cannot be used without correction."""


def local_file(path: Path) -> Path:
    """Resolve a local regular file before handing it to a native reader."""
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise InputError(f"Expected a regular file: {path.name!r}")
    return resolved


def read_text(path: Path, limit: int) -> str:
    """Read bounded UTF-8 input, accepting a BOM from spreadsheet exports."""
    with local_file(path).open("rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise InputError(f"{path.name!r} exceeds the {limit:,}-byte limit")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise InputError(f"{path.name!r} must be UTF-8") from error


def _unique_json_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key, value in pairs:
        if key in fields:
            raise InputError(f"Duplicate JSON key {key!r}")
        fields[key] = value
    return fields


def read_json(path: Path, limit: int) -> object:
    """Load JSON and reject duplicate fields and malformed documents."""
    data = read_text(path, limit)
    try:
        return json.loads(data, object_pairs_hook=_unique_json_fields)
    except (RecursionError, ValueError) as error:
        raise InputError(f"Invalid JSON in {path.name!r}: {error}") from error


def mapping(value: object, name: str) -> dict[str, Any]:
    """Require a mapping with string keys."""
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise InputError(f"{name} must be a mapping with string keys")
    return value


def check_fields(
    fields: dict[str, Any],
    name: str,
    *,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    """Reject missing and misspelled fields instead of silently using defaults."""
    missing = required - fields.keys()
    extra = fields.keys() - required - (optional or set())
    if missing:
        raise InputError(f"{name} is missing fields: {sorted(missing)!r}")
    if extra:
        raise InputError(f"{name} contains unsupported fields: {sorted(extra)!r}")


def number(value: object, name: str, minimum: float, maximum: float) -> float:
    """Return a finite number within inclusive bounds."""
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise InputError(f"{name} must be a finite number in [{minimum}, {maximum}]")
    return float(value)


def integer(value: object, name: str, minimum: int, maximum: int) -> int:
    """Return a bounded integer and reject booleans and fractional values."""
    if type(value) is not int or not minimum <= value <= maximum:
        raise InputError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def boolean(value: object, name: str) -> bool:
    """Require a boolean so text and numbers cannot silently become true."""
    if not isinstance(value, bool):
        raise InputError(f"{name} must be true or false")
    return value


def is_synthetic(path: Path, metadata: bool = False) -> bool:
    """Preserve either an explicit synthetic label or the sample filename marker."""
    return metadata or path.name.casefold().startswith("synthetic_")
