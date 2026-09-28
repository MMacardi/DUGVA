"""PX4 MAVLink telemetry input through MAVSDK-Python."""

from __future__ import annotations

import asyncio
import math
import threading
import time
from collections.abc import Callable
from typing import Any

from .telemetry import TelemetrySample

TelemetryPublisher = Callable[[TelemetrySample], None]


def telemetry_sample_from_mavsdk(
    position: Any, attitude: Any, timestamp: float
) -> TelemetrySample:
    """Combine MAVSDK position and attitude messages into one sample."""

    values = (
        float(position.latitude_deg),
        float(position.longitude_deg),
        float(position.relative_altitude_m),
        float(attitude.roll_deg),
        float(attitude.pitch_deg),
        float(attitude.yaw_deg),
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("MAVSDK telemetry contains a non-finite value")
    return TelemetrySample(float(timestamp), *values)


class MavsdkTelemetrySource:
    """Receive synchronized GNSS/attitude snapshots from PX4 SITL."""

    def __init__(
        self,
        system_address: str = "udpin://0.0.0.0:14540",
        *,
        rate_hz: float = 20.0,
        connection_timeout_s: float = 30.0,
    ) -> None:
        self.system_address = system_address
        self.rate_hz = rate_hz
        self.connection_timeout_s = connection_timeout_s
        self.connected = threading.Event()

    def run(
        self, stop_event: threading.Event, publish: TelemetryPublisher
    ) -> None:
        """Block until stopped while publishing telemetry from an async client."""

        try:
            from mavsdk import System
        except ImportError as exc:
            raise RuntimeError(
                "MAVSDK is required for PX4 telemetry. Install the simulation "
                "extra with `python -m pip install -e '.[simulation]'`."
            ) from exc
        asyncio.run(self._run(System, stop_event, publish))

    async def _run(
        self,
        System: Any,
        stop_event: threading.Event,
        publish: TelemetryPublisher,
    ) -> None:
        drone = System()
        await drone.connect(system_address=self.system_address)

        async def wait_for_connection() -> None:
            async for state in drone.core.connection_state():
                if state.is_connected:
                    return
            raise RuntimeError("MAVSDK connection-state stream ended")

        try:
            await asyncio.wait_for(
                wait_for_connection(), timeout=self.connection_timeout_s
            )
        except TimeoutError as exc:
            raise TimeoutError(
                f"PX4 did not connect on {self.system_address} within "
                f"{self.connection_timeout_s:g}s"
            ) from exc
        self.connected.set()

        try:
            await drone.telemetry.set_rate_position(self.rate_hz)
            await drone.telemetry.set_rate_attitude_euler(self.rate_hz)
        except Exception as exc:
            raise RuntimeError(
                f"PX4 rejected telemetry rate {self.rate_hz:g}Hz: {exc}"
            ) from exc

        latest_position: Any | None = None
        latest_attitude: Any | None = None

        def publish_if_complete() -> None:
            if latest_position is None or latest_attitude is None:
                return
            try:
                sample = telemetry_sample_from_mavsdk(
                    latest_position, latest_attitude, time.monotonic()
                )
            except ValueError:
                return
            publish(sample)

        async def positions() -> None:
            nonlocal latest_position
            async for value in drone.telemetry.position():
                latest_position = value
                publish_if_complete()
            raise RuntimeError("MAVSDK position stream ended unexpectedly")

        async def attitudes() -> None:
            nonlocal latest_attitude
            async for value in drone.telemetry.attitude_euler():
                latest_attitude = value
                publish_if_complete()
            raise RuntimeError("MAVSDK attitude stream ended unexpectedly")

        position_task = asyncio.create_task(positions())
        attitude_task = asyncio.create_task(attitudes())
        stop_task = asyncio.create_task(asyncio.to_thread(stop_event.wait))
        tasks = (position_task, attitude_task, stop_task)
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if stop_task not in done:
                completed = next(iter(done))
                await completed
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
