"""Flat-ground target geolocation for a fixed nadir-facing camera."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .telemetry import TelemetrySample


@dataclass(frozen=True, slots=True)
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        horizontal_fov_deg: float,
        vertical_fov_deg: float,
    ) -> "CameraModel":
        if width <= 0 or height <= 0:
            raise ValueError("camera dimensions must be positive")
        if not 0.0 < horizontal_fov_deg < 180.0:
            raise ValueError("horizontal FOV must be in (0, 180) degrees")
        if not 0.0 < vertical_fov_deg < 180.0:
            raise ValueError("vertical FOV must be in (0, 180) degrees")
        fx = (width / 2.0) / math.tan(math.radians(horizontal_fov_deg) / 2.0)
        fy = (height / 2.0) / math.tan(math.radians(vertical_fov_deg) / 2.0)
        return cls(width, height, fx, fy, width / 2.0, height / 2.0)

    def ray_camera(self, u: float, v: float) -> np.ndarray:
        """Return an unnormalised ray in camera optical coordinates."""

        if not math.isfinite(u) or not math.isfinite(v):
            raise ValueError("pixel coordinates must be finite")
        return np.array(
            [(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0],
            dtype=float,
        )


@dataclass(frozen=True, slots=True)
class GeolocationResult:
    latitude: float
    longitude: float
    north_m: float
    east_m: float
    slant_range_m: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


class FlatGroundGeolocator:
    """Intersect image rays with a ground plane below the UAV.

    World coordinates are North-East-Down (NED), UAV body coordinates are
    Forward-Right-Down (FRD), and attitude uses aerospace yaw-pitch-roll in
    degrees. At zero attitude, the nadir camera's image top points forward.
    """

    def __init__(self, camera: CameraModel) -> None:
        self.camera = camera

    def locate(
        self, u: float, v: float, telemetry: TelemetrySample
    ) -> GeolocationResult:
        if telemetry.altitude <= 0.0:
            raise ValueError("telemetry altitude must be positive AGL")

        ray_camera = self.camera.ray_camera(u, v)
        # Camera [right, image-down, optical-forward] to body FRD. A pixel
        # below image centre lies behind/south of a north-facing UAV.
        ray_body = np.array(
            [-ray_camera[1], ray_camera[0], ray_camera[2]], dtype=float
        )
        ray_ned = self._body_to_ned(
            telemetry.roll, telemetry.pitch, telemetry.yaw
        ) @ ray_body

        down_component = float(ray_ned[2])
        if down_component <= 1e-9:
            raise ValueError("camera ray does not intersect the ground plane")
        scale = telemetry.altitude / down_component
        north_m = float(ray_ned[0] * scale)
        east_m = float(ray_ned[1] * scale)
        latitude, longitude = self._offset_wgs84(
            telemetry.latitude, telemetry.longitude, north_m, east_m
        )
        return GeolocationResult(
            latitude=latitude,
            longitude=longitude,
            north_m=north_m,
            east_m=east_m,
            slant_range_m=float(np.linalg.norm(ray_ned * scale)),
        )

    @staticmethod
    def _body_to_ned(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
        roll, pitch, yaw = map(math.radians, (roll_deg, pitch_deg, yaw_deg))
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        # 3-2-1 aerospace direction-cosine matrix: Rz(yaw) Ry(pitch) Rx(roll).
        return np.array(
            [
                [cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                [-sp, sr * cp, cr * cp],
            ],
            dtype=float,
        )

    @staticmethod
    def _offset_wgs84(
        latitude_deg: float, longitude_deg: float, north_m: float, east_m: float
    ) -> tuple[float, float]:
        # Local tangent-plane approximation using WGS84 curvature radii.
        a = 6_378_137.0
        eccentricity_sq = 6.69437999014e-3
        latitude = math.radians(latitude_deg)
        sin_latitude = math.sin(latitude)
        denominator = math.sqrt(1.0 - eccentricity_sq * sin_latitude**2)
        prime_vertical_radius = a / denominator
        meridional_radius = (
            a * (1.0 - eccentricity_sq) / denominator**3
        )
        cosine = math.cos(latitude)
        if abs(cosine) < 1e-12 and abs(east_m) > 0.0:
            raise ValueError("east/west offset is undefined at a geographic pole")

        target_latitude = latitude + north_m / meridional_radius
        target_longitude = math.radians(longitude_deg)
        if abs(east_m) > 0.0:
            target_longitude += east_m / (prime_vertical_radius * cosine)
        longitude = (math.degrees(target_longitude) + 180.0) % 360.0 - 180.0
        return math.degrees(target_latitude), longitude
