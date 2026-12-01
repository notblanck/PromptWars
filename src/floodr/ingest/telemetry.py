"""Normalize CSV, JSON and per-frame SRT into one telemetry schema."""

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

from floodr.inputs import InputError, boolean, check_fields, integer, is_synthetic, mapping, number
from floodr.inputs import read_json, read_text

MAX_TELEMETRY_BYTES = 16 * 1024 * 1024
MAX_FRAMES = 100_000
_LIMITS = {
    "timestamp_s": (0, 86_400),
    "latitude_deg": (-90, 90),
    "longitude_deg": (-180, 180),
    "altitude_agl_m": (0, 100_000),
    "altitude_msl_m": (-12_000, 100_000),
    "yaw_deg": (-360, 360),
    "pitch_deg": (-90, 90),
    "roll_deg": (-180, 180),
}
_FIELDS = {"frame_index", *_LIMITS}
_SRT_TIME = re.compile(r"(\d{2}):([0-5]\d):([0-5]\d)[,.](\d{3})", re.ASCII)
_SRT_FIELD = re.compile(r"(?:^|[\s\[])([a-zA-Z_]+)\s*:\s*([^\s\[\]<>]+)")
_SRT_ALIASES = {
    "latitude": "latitude_deg", "longitude": "longitude_deg",
    "gb_yaw": "yaw_deg", "gb_pitch": "pitch_deg", "gb_roll": "roll_deg",
}


@dataclass(frozen=True)
class TelemetryFrame:
    """Position and world-referenced camera orientation for one video frame."""

    frame_index: int
    timestamp_s: float
    latitude_deg: float
    longitude_deg: float
    altitude_agl_m: float
    altitude_msl_m: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    synthetic: bool = False


def _seconds(text: str) -> float:
    match = _SRT_TIME.fullmatch(text)
    if not match:
        raise InputError("SRT cue time must use HH:MM:SS,mmm")
    hours, minutes, seconds, milliseconds = map(int, match.groups())
    return hours * 3600 + minutes * 60 + seconds + milliseconds / 1000


def _srt_rows(text: str) -> list[dict[str, str]]:
    cues = re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n").strip())
    rows: list[dict[str, str]] = []
    for index, cue in enumerate(cues):
        lines = cue.splitlines()
        if len(lines) < 3 or lines[0].strip() != str(index + 1):
            raise InputError(f"SRT cue {index + 1} must have a sequential index, times and telemetry")
        start, separator, end = lines[1].partition("-->")
        timestamp = _seconds(start.strip())
        if not separator or _seconds(end.strip()) <= timestamp:
            raise InputError(f"SRT cue {index + 1} must end after it starts")
        row = {"frame_index": str(index), "timestamp_s": str(timestamp)}
        for name, value in _SRT_FIELD.findall("\n".join(lines[2:])):
            field = _SRT_ALIASES.get(name, name)
            if field in _FIELDS or field == "synthetic":
                if field in row:
                    raise InputError(f"Duplicate SRT field {field!r} in cue {index + 1}")
                row[field] = value
        rows.append(row)
    return rows


def _csv_rows(text: str) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    try:
        header = reader.fieldnames or []
        if len(set(header)) != len(header):
            raise InputError("CSV field names must be unique")
        check_fields(dict.fromkeys(header), "Telemetry CSV header",
                     required=_FIELDS, optional={"synthetic"})
        return list(reader)
    except csv.Error as error:
        raise InputError(f"Invalid telemetry CSV at line {reader.line_num}: {error}") from error


def _text_float(value: object, field: str) -> float:
    try:
        return float(value)
    except (ValueError, TypeError) as error:
        raise InputError(f"{field} must be a number") from error


def _text_frame_index(value: object) -> int:
    try:
        return int(value)
    except (ValueError, TypeError) as error:
        raise InputError("frame_index must be an integer") from error


def _normalize(raw: object, *, text_fields: bool, synthetic_name: bool) -> TelemetryFrame:
    row = mapping(raw, "Telemetry row")
    check_fields(row, "Telemetry row", required=_FIELDS, optional={"synthetic"})
    index = row["frame_index"]
    marker = row.get("synthetic", False)
    if text_fields:
        index = _text_frame_index(index)
        if "synthetic" in row:
            if not isinstance(marker, str) or marker.lower() not in {"true", "false"}:
                raise InputError("synthetic must be true or false")
            marker = marker.lower() == "true"
    values = {
        field: number(
            _text_float(row[field], field) if text_fields else row[field],
            field, minimum, maximum,
        )
        for field, (minimum, maximum) in _LIMITS.items()
    }
    return TelemetryFrame(
        frame_index=integer(index, "frame_index", 0, MAX_FRAMES - 1),
        synthetic=boolean(marker, "synthetic") or synthetic_name,
        **values,
    )


def load_telemetry(path: Path) -> list[TelemetryFrame]:
    """Read ordered, contiguous frame records with video-relative timestamps."""
    extension = path.suffix.lower()
    if extension == ".json":
        raw = read_json(path, MAX_TELEMETRY_BYTES)
    elif extension == ".csv":
        raw = _csv_rows(read_text(path, MAX_TELEMETRY_BYTES))
    elif extension == ".srt":
        raw = _srt_rows(read_text(path, MAX_TELEMETRY_BYTES))
    else:
        raise InputError("Telemetry must be a CSV, JSON or SRT file")
    if not isinstance(raw, list) or not 0 < len(raw) <= MAX_FRAMES:
        raise InputError(f"Telemetry must contain between 1 and {MAX_FRAMES:,} frame records")

    frames: list[TelemetryFrame] = []
    synthetic_name = is_synthetic(path)
    for index, row in enumerate(raw):
        try:
            frame = _normalize(row, text_fields=extension != ".json",
                               synthetic_name=synthetic_name)
            if frame.frame_index != index:
                raise InputError(f"Expected frame_index {index}, found {frame.frame_index}")
            if frames and frame.timestamp_s <= frames[-1].timestamp_s:
                raise InputError("timestamp_s must increase strictly")
        except InputError as error:
            raise InputError(f"{path.name!r}, record {index + 1}: {error}") from error
        frames.append(frame)
    return frames
