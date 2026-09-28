"""Configuration models for recorded-video processing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class PipelineConfig:
    """Runtime options for the MVP pipeline.

    ``altitude`` values in telemetry are interpreted as height above the local
    ground plane (AGL), not altitude above mean sea level.
    """

    video_path: Path
    telemetry_path: Path
    model: str = "yolo11n.pt"
    tracker: str = "botsort_reid.yaml"
    confidence: float = 0.25
    iou: float = 0.70
    device: str | None = None
    classes: tuple[int, ...] | None = None
    horizontal_fov_deg: float = 78.0
    vertical_fov_deg: float = 64.0
    max_sync_gap_s: float | None = None
    frame_stride: int = 1
    output_jsonl: Path | None = None
    output_video: Path | None = None
    show: bool = False
    realtime: bool = False

    def validate(self, *, require_inputs: bool = True) -> None:
        if require_inputs and not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        if require_inputs and not self.telemetry_path.is_file():
            raise FileNotFoundError(
                f"Telemetry CSV file not found: {self.telemetry_path}"
            )
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError("confidence must be in (0, 1]")
        if not 0.0 < self.iou <= 1.0:
            raise ValueError("iou must be in (0, 1]")
        if not 0.0 < self.horizontal_fov_deg < 180.0:
            raise ValueError("horizontal_fov_deg must be in (0, 180)")
        if not 0.0 < self.vertical_fov_deg < 180.0:
            raise ValueError("vertical_fov_deg must be in (0, 180)")
        if self.frame_stride < 1:
            raise ValueError("frame_stride must be at least 1")
        if self.max_sync_gap_s is not None and self.max_sync_gap_s < 0.0:
            raise ValueError("max_sync_gap_s cannot be negative")


@dataclass(slots=True)
class SimulationConfig:
    """Runtime options for PX4 SITL + Gazebo live processing."""

    camera_topic: str = "auto"
    mavsdk_address: str = "udpin://0.0.0.0:14540"
    model: str = "yolo11n.pt"
    tracker: str = "botsort_reid.yaml"
    confidence: float = 0.25
    iou: float = 0.70
    device: str | None = None
    classes: tuple[int, ...] | None = None
    horizontal_fov_deg: float = 99.7
    vertical_fov_deg: float = 83.3
    max_sync_gap_s: float = 0.50
    telemetry_rate_hz: float = 20.0
    connection_timeout_s: float = 30.0
    camera_timeout_s: float = 30.0
    output_jsonl: Path | None = None
    output_video: Path | None = None
    output_fps: float = 30.0
    show: bool = False

    def validate(self) -> None:
        if self.camera_topic != "auto" and not self.camera_topic.startswith("/"):
            raise ValueError("camera_topic must be 'auto' or an absolute topic")
        if not self.mavsdk_address:
            raise ValueError("mavsdk_address cannot be empty")
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError("confidence must be in (0, 1]")
        if not 0.0 < self.iou <= 1.0:
            raise ValueError("iou must be in (0, 1]")
        if not 0.0 < self.horizontal_fov_deg < 180.0:
            raise ValueError("horizontal_fov_deg must be in (0, 180)")
        if not 0.0 < self.vertical_fov_deg < 180.0:
            raise ValueError("vertical_fov_deg must be in (0, 180)")
        if self.max_sync_gap_s <= 0.0:
            raise ValueError("max_sync_gap_s must be positive")
        if self.telemetry_rate_hz <= 0.0:
            raise ValueError("telemetry_rate_hz must be positive")
        if self.connection_timeout_s <= 0.0 or self.camera_timeout_s <= 0.0:
            raise ValueError("connection and camera timeouts must be positive")
        if self.output_fps <= 0.0:
            raise ValueError("output_fps must be positive")
