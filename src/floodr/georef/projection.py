"""Cast an undistorted camera ray to a local horizontal surface."""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from pyproj import Geod

from floodr.ingest.camera import CameraIntrinsics
from floodr.ingest.telemetry import TelemetryFrame

GEOD = Geod(ellps="WGS84")


@dataclass(frozen=True)
class GroundPoint:
    """WGS 84 position of a valid ground intersection."""

    latitude: float
    longitude: float


class GroundProjector:
    """Translate image points into WGS 84 using pose and camera calibration."""

    def __init__(self, camera: CameraIntrinsics) -> None:
        self._matrix = np.array([
            [camera.fx_px, 0, camera.cx_px], [0, camera.fy_px, camera.cy_px], [0, 0, 1],
        ], dtype=np.float64)
        self._distortion = np.array(camera.distortion_coefficients, dtype=np.float64)

    def project(
        self,
        pixels: list[tuple[float, float]],
        pose: TelemetryFrame,
        *,
        ground_msl_m: float | None = None,
    ) -> list[GroundPoint | None]:
        """Intersect rays with the AGL plane or an explicitly supplied surface elevation."""
        if not pixels:
            return []
        height = pose.altitude_agl_m if ground_msl_m is None else pose.altitude_msl_m - ground_msl_m
        if not math.isfinite(height) or height <= 0:
            return [None] * len(pixels)

        yaw, pitch, roll = map(math.radians, (pose.yaw_deg, pose.pitch_deg, pose.roll_deg))
        forward = np.array([math.cos(pitch) * math.sin(yaw),
                            math.cos(pitch) * math.cos(yaw), math.sin(pitch)])
        right = np.array([math.cos(yaw), -math.sin(yaw), 0])
        down = np.cross(forward, right)
        rolled_right = math.cos(roll) * right + math.sin(roll) * down
        rolled_down = math.cos(roll) * down - math.sin(roll) * right

        image_points = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        normalized = cv2.undistortPoints(image_points, self._matrix, self._distortion).reshape(-1, 2)
        rays = forward + normalized[:, 0, None] * rolled_right + normalized[:, 1, None] * rolled_down
        points: list[GroundPoint | None] = []
        for east, north, up in rays:
            if not all(map(math.isfinite, (east, north, up))) or up >= -1e-9:
                points.append(None)
                continue
            distance = math.hypot(east, north) * -height / up
            if distance > 50_000:
                points.append(None)
                continue
            bearing = math.degrees(math.atan2(east, north))
            longitude, latitude, _ = GEOD.fwd(pose.longitude_deg, pose.latitude_deg, bearing, distance)
            points.append(GroundPoint(latitude, longitude))
        return points
