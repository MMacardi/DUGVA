"""Ground-station UAV detection, tracking, and geolocation pipeline."""

from .config import PipelineConfig, SimulationConfig
from .models import BoundingBox, TrackedDetection

__all__ = [
    "BoundingBox",
    "PipelineConfig",
    "SimulationConfig",
    "TrackedDetection",
]
__version__ = "0.1.0"
