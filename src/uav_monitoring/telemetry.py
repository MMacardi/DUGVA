"""Telemetry CSV loading and nearest-timestamp synchronization."""

from __future__ import annotations

import csv
import math
import threading
from bisect import bisect_left
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class TelemetrySample:
    """UAV pose at one instant.

    Angles are degrees and ``altitude`` is metres above the local ground plane.
    """

    timestamp: float
    latitude: float
    longitude: float
    altitude: float
    roll: float
    pitch: float
    yaw: float

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not -90.0 <= self.latitude <= 90.0:
            raise ValueError("latitude must be in [-90, 90]")
        if not -180.0 <= self.longitude <= 180.0:
            raise ValueError("longitude must be in [-180, 180]")

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


class TelemetrySeries:
    """Immutable, timestamp-ordered telemetry samples."""

    REQUIRED_COLUMNS = (
        "timestamp",
        "latitude",
        "longitude",
        "altitude",
        "roll",
        "pitch",
        "yaw",
    )

    def __init__(self, samples: Iterable[TelemetrySample]) -> None:
        self._samples = tuple(sorted(samples, key=lambda sample: sample.timestamp))
        if not self._samples:
            raise ValueError("telemetry must contain at least one sample")
        self._timestamps = tuple(sample.timestamp for sample in self._samples)

    @classmethod
    def from_csv(cls, path: str | Path) -> "TelemetrySeries":
        source = Path(path)
        try:
            handle = source.open("r", encoding="utf-8-sig", newline="")
        except OSError as exc:
            raise OSError(f"Could not open telemetry CSV {source}: {exc}") from exc

        samples: list[TelemetrySample] = []
        with handle:
            reader = csv.DictReader(handle)
            headers = set(reader.fieldnames or ())
            missing = [name for name in cls.REQUIRED_COLUMNS if name not in headers]
            if missing:
                raise ValueError(
                    "Telemetry CSV is missing required column(s): "
                    + ", ".join(missing)
                )
            for line_number, row in enumerate(reader, start=2):
                if not row or all(not str(value or "").strip() for value in row.values()):
                    continue
                try:
                    values = {
                        name: float(row[name]) for name in cls.REQUIRED_COLUMNS
                    }
                    samples.append(TelemetrySample(**values))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid telemetry at {source}:{line_number}: {exc}"
                    ) from exc
        return cls(samples)

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def first_timestamp(self) -> float:
        return self._timestamps[0]

    @property
    def last_timestamp(self) -> float:
        return self._timestamps[-1]

    def nearest(
        self, timestamp: float, *, max_gap_s: float | None = None
    ) -> TelemetrySample:
        """Return the closest sample, preferring the earlier one on a tie."""

        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if max_gap_s is not None and (
            not math.isfinite(max_gap_s) or max_gap_s < 0.0
        ):
            raise ValueError("max_gap_s must be finite and non-negative")

        index = bisect_left(self._timestamps, timestamp)
        if index == 0:
            result = self._samples[0]
        elif index == len(self._samples):
            result = self._samples[-1]
        else:
            earlier = self._samples[index - 1]
            later = self._samples[index]
            if timestamp - earlier.timestamp <= later.timestamp - timestamp:
                result = earlier
            else:
                result = later

        gap = abs(result.timestamp - timestamp)
        if max_gap_s is not None and gap > max_gap_s:
            raise LookupError(
                f"No telemetry within {max_gap_s:g}s of video timestamp "
                f"{timestamp:g}s (nearest gap: {gap:g}s)"
            )
        return result


class LiveTelemetryBuffer:
    """Bounded thread-safe telemetry history for live frame synchronization."""

    def __init__(self, max_samples: int = 1_024) -> None:
        if max_samples < 2:
            raise ValueError("max_samples must be at least 2")
        self._samples: deque[TelemetrySample] = deque(maxlen=max_samples)
        self._condition = threading.Condition()

    def append(self, sample: TelemetrySample) -> None:
        with self._condition:
            self._samples.append(sample)
            self._condition.notify_all()

    def __len__(self) -> int:
        with self._condition:
            return len(self._samples)

    def wait_until_ready(self, timeout: float | None = None) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: bool(self._samples), timeout)

    def nearest(self, timestamp: float, *, max_gap_s: float) -> TelemetrySample:
        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if not math.isfinite(max_gap_s) or max_gap_s < 0.0:
            raise ValueError("max_gap_s must be finite and non-negative")
        with self._condition:
            if not self._samples:
                raise LookupError("No live telemetry has been received")
            ordered = sorted(self._samples, key=lambda sample: sample.timestamp)

        timestamps = [sample.timestamp for sample in ordered]
        index = bisect_left(timestamps, timestamp)
        if index == 0:
            result = ordered[0]
        elif index == len(ordered):
            result = ordered[-1]
        else:
            earlier, later = ordered[index - 1], ordered[index]
            result = (
                earlier
                if timestamp - earlier.timestamp <= later.timestamp - timestamp
                else later
            )
        gap = abs(result.timestamp - timestamp)
        if gap > max_gap_s:
            raise LookupError(
                f"Nearest live telemetry is {gap:.3f}s from camera frame "
                f"(allowed {max_gap_s:.3f}s)"
            )
        return result
