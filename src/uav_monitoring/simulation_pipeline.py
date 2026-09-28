"""Live PX4 SITL + Gazebo monitoring pipeline."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import cv2

from .config import SimulationConfig
from .gazebo import CapturedFrame, GazeboCameraSource
from .geolocation import CameraModel, FlatGroundGeolocator
from .mavsdk_source import MavsdkTelemetrySource, TelemetryPublisher
from .pipeline import FrameCallback, FrameTracker, PipelineSummary, VideoPipeline
from .telemetry import LiveTelemetryBuffer
from .vision import UltralyticsBotSort


class CameraSource(Protocol):
    def frames(self, stop_event: threading.Event): ...


class TelemetrySource(Protocol):
    def run(
        self, stop_event: threading.Event, publish: TelemetryPublisher
    ) -> None: ...


class SimulationPipeline:
    """Combine a Gazebo image topic with live PX4 MAVSDK telemetry."""

    def __init__(
        self,
        config: SimulationConfig,
        *,
        tracker: FrameTracker | None = None,
        camera_source: CameraSource | None = None,
        telemetry_source: TelemetrySource | None = None,
        telemetry_buffer: LiveTelemetryBuffer | None = None,
    ) -> None:
        self.config = config
        self._tracker = tracker
        self._camera_source = camera_source
        self._telemetry_source = telemetry_source
        self._telemetry_buffer = telemetry_buffer or LiveTelemetryBuffer()

    def run(
        self,
        *,
        on_frame: FrameCallback | None = None,
        encode_jpeg: bool = False,
        stop_event: threading.Event | None = None,
    ) -> PipelineSummary:
        self.config.validate()
        event = stop_event or threading.Event()
        started_at = time.monotonic()
        telemetry_errors: list[BaseException] = []
        telemetry_lock = threading.Lock()
        telemetry_source = self._telemetry_source or MavsdkTelemetrySource(
            self.config.mavsdk_address,
            rate_hz=self.config.telemetry_rate_hz,
            connection_timeout_s=self.config.connection_timeout_s,
        )
        camera_source = self._camera_source or GazeboCameraSource(
            self.config.camera_topic,
            timeout_s=self.config.camera_timeout_s,
        )

        def telemetry_runner() -> None:
            try:
                telemetry_source.run(event, self._telemetry_buffer.append)
                if not event.is_set():
                    raise RuntimeError("PX4 telemetry source stopped unexpectedly")
            except BaseException as exc:
                with telemetry_lock:
                    telemetry_errors.append(exc)
                event.set()

        telemetry_thread = threading.Thread(
            target=telemetry_runner,
            name="px4-mavsdk-telemetry",
            daemon=True,
        )
        telemetry_thread.start()

        writer = None
        json_file = None
        frames_read = 0
        frames_processed = 0
        observations = 0
        stopped = False
        try:
            tracker = self._tracker or UltralyticsBotSort(
                self.config.model,
                tracker=self.config.tracker,
                confidence=self.config.confidence,
                iou=self.config.iou,
                device=self.config.device,
                classes=self.config.classes,
            )
            self._wait_for_telemetry(event, telemetry_errors, telemetry_lock)

            if self.config.output_jsonl is not None:
                self.config.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
                json_file = self.config.output_jsonl.open(
                    "w", encoding="utf-8", newline="\n"
                )

            geolocator: FlatGroundGeolocator | None = None
            for captured in camera_source.frames(event):
                if event.is_set():
                    with telemetry_lock:
                        if telemetry_errors:
                            raise RuntimeError(
                                f"PX4 telemetry failed: {telemetry_errors[0]}"
                            ) from telemetry_errors[0]
                    stopped = True
                    break
                frames_read += 1
                frame = captured.frame
                if geolocator is None:
                    height, width = frame.shape[:2]
                    camera = CameraModel.from_fov(
                        width,
                        height,
                        self.config.horizontal_fov_deg,
                        self.config.vertical_fov_deg,
                    )
                    geolocator = FlatGroundGeolocator(camera)
                    writer = self._open_video_writer(width, height)

                sample = self._telemetry_buffer.nearest(
                    captured.received_at, max_gap_s=self.config.max_sync_gap_s
                )
                processing_started = time.perf_counter()
                detections, annotated = tracker.track(frame)
                frame_timestamp = max(0.0, captured.received_at - started_at)
                targets = VideoPipeline._geolocate_targets(
                    detections,
                    geolocator,
                    sample,
                    frame_id=frames_read - 1,
                    timestamp_s=frame_timestamp,
                )
                frame_elapsed = time.perf_counter() - processing_started
                frames_processed += 1
                observations += len(targets)

                uav = sample.as_dict()
                uav["timestamp"] = max(0.0, sample.timestamp - started_at)
                record: dict[str, Any] = {
                    "frame_id": frames_read - 1,
                    "timestamp": frame_timestamp,
                    "source_timestamp": captured.source_timestamp_s,
                    "processing_fps": (
                        1.0 / frame_elapsed if frame_elapsed > 0.0 else None
                    ),
                    "uav": uav,
                    "targets": targets,
                }
                if json_file is not None:
                    json_file.write(
                        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    json_file.flush()
                if writer is not None:
                    writer.write(annotated)

                jpeg: bytes | None = None
                if encode_jpeg:
                    encoded, buffer = cv2.imencode(".jpg", annotated)
                    if encoded:
                        jpeg = buffer.tobytes()
                if on_frame is not None:
                    on_frame(record, jpeg)
                if self.config.show:
                    cv2.imshow("PX4 Gazebo UAV AI Monitoring", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        stopped = True
                        break

            with telemetry_lock:
                if telemetry_errors and not stopped:
                    raise RuntimeError(
                        f"PX4 telemetry failed: {telemetry_errors[0]}"
                    ) from telemetry_errors[0]
            if event.is_set():
                stopped = True
        finally:
            event.set()
            telemetry_thread.join(timeout=5.0)
            if writer is not None:
                writer.release()
            if json_file is not None:
                json_file.close()
            if self.config.show:
                cv2.destroyAllWindows()

        elapsed = time.monotonic() - started_at
        return PipelineSummary(
            frames_read=frames_read,
            frames_processed=frames_processed,
            target_observations=observations,
            elapsed_s=elapsed,
            average_processing_fps=(frames_processed / elapsed if elapsed else 0.0),
            stopped=stopped,
        )

    def _wait_for_telemetry(
        self,
        stop_event: threading.Event,
        errors: list[BaseException],
        error_lock: threading.Lock,
    ) -> None:
        deadline = time.monotonic() + self.config.connection_timeout_s
        while time.monotonic() < deadline:
            if self._telemetry_buffer.wait_until_ready(timeout=0.1):
                return
            with error_lock:
                if errors:
                    raise RuntimeError(f"PX4 telemetry failed: {errors[0]}") from errors[0]
            if stop_event.is_set():
                raise RuntimeError("Stopped while waiting for PX4 telemetry")
        raise TimeoutError(
            f"No complete PX4 position/attitude sample arrived within "
            f"{self.config.connection_timeout_s:g}s"
        )

    def _open_video_writer(self, width: int, height: int):
        output: Path | None = self.config.output_video
        if output is None:
            return None
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.config.output_fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create output video: {output}")
        return writer
