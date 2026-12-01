"""Camera calibration for decoded, unrotated UAV images."""

from dataclasses import dataclass
from pathlib import Path

from floodr.inputs import InputError, boolean, check_fields, integer, is_synthetic, mapping, number, read_json

MAX_FRAME_PIXELS = 4096 * 2160
_COMMON_FIELDS = {
    "image_width", "image_height", "cx_px", "cy_px", "distortion_coefficients",
}
_PIXEL_FIELDS = {"fx_px", "fy_px"}
_PHYSICAL_FIELDS = {"focal_length_mm", "sensor_width_mm", "sensor_height_mm"}


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole calibration with OpenCV distortion coefficients."""

    image_width: int
    image_height: int
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    distortion_coefficients: tuple[float, ...]
    synthetic: bool = False


def load_camera(path: Path) -> CameraIntrinsics:
    """Read canonical JSON calibration, converting physical dimensions if needed."""
    fields = mapping(read_json(path, 64 * 1024), "Camera calibration")
    focal_fields = _PHYSICAL_FIELDS if fields.keys() & _PHYSICAL_FIELDS else _PIXEL_FIELDS
    check_fields(fields, "Camera calibration", required=_COMMON_FIELDS | focal_fields,
                 optional={"synthetic"})
    width = integer(fields["image_width"], "image_width", 1, MAX_FRAME_PIXELS)
    height = integer(fields["image_height"], "image_height", 1, MAX_FRAME_PIXELS)
    if width * height > MAX_FRAME_PIXELS:
        raise InputError(f"Camera image exceeds {MAX_FRAME_PIXELS:,} pixels")
    if focal_fields == _PHYSICAL_FIELDS:
        focal_mm = number(fields["focal_length_mm"], "focal_length_mm", 0.01, 10_000)
        sensor_width = number(fields["sensor_width_mm"], "sensor_width_mm", 0.01, 10_000)
        sensor_height = number(fields["sensor_height_mm"], "sensor_height_mm", 0.01, 10_000)
        fx, fy = focal_mm * width / sensor_width, focal_mm * height / sensor_height
    else:
        fx = number(fields["fx_px"], "fx_px", 1e-6, 1e12)
        fy = number(fields["fy_px"], "fy_px", 1e-6, 1e12)

    distortion = fields["distortion_coefficients"]
    if not isinstance(distortion, list) or len(distortion) not in (0, 4, 5, 8, 12, 14):
        raise InputError("distortion_coefficients must be an array of 0, 4, 5, 8, 12, or 14 numbers")
    return CameraIntrinsics(
        image_width=width,
        image_height=height,
        fx_px=fx,
        fy_px=fy,
        cx_px=number(fields["cx_px"], "cx_px", 0, width - 1),
        cy_px=number(fields["cy_px"], "cy_px", 0, height - 1),
        distortion_coefficients=tuple(
            number(value, f"distortion_coefficients[{index}]", -1e6, 1e6)
            for index, value in enumerate(distortion)
        ),
        synthetic=is_synthetic(path, boolean(fields.get("synthetic", False), "synthetic")),
    )
