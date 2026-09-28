"""Direct Gazebo Transport camera input for PX4 SITL.

The Gazebo bindings are imported lazily because they are installed through
Ubuntu apt rather than PyPI. Camera callbacks only decode and enqueue the most
recent frame; inference runs in the pipeline thread so latency cannot build up.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from importlib import import_module
from queue import Empty, Full, Queue
from typing import Any, Iterator

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    frame: np.ndarray
    received_at: float
    source_timestamp_s: float | None = None


def decode_gazebo_image(message: Any, pixel_format_name: str) -> np.ndarray:
    """Convert a ``gz.msgs.Image`` payload to an OpenCV BGR array."""

    width, height = int(message.width), int(message.height)
    if width <= 0 or height <= 0:
        raise ValueError("Gazebo image dimensions must be positive")
    name = pixel_format_name.upper()
    channels_by_format = {
        "RGB_INT8": 3,
        "BGR_INT8": 3,
        "RGBA_INT8": 4,
        "BGRA_INT8": 4,
        "L_INT8": 1,
        "BAYER_RGGB8": 1,
        "BAYER_BGGR8": 1,
        "BAYER_GBRG8": 1,
        "BAYER_GRBG8": 1,
    }

    if name == "L_INT16":
        step = int(message.step) or width * 2
        if step < width * 2 or len(message.data) < step * height:
            raise ValueError("Gazebo L_INT16 image has an invalid row stride")
        words_per_row = step // 2
        raw = np.frombuffer(
            message.data, dtype=np.dtype("<u2"), count=words_per_row * height
        ).reshape(height, words_per_row)
        gray = (raw[:, :width] >> 8).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    channels = channels_by_format.get(name)
    if channels is None:
        raise ValueError(f"Unsupported Gazebo camera pixel format: {name}")
    step = int(message.step) or width * channels
    required_row_bytes = width * channels
    if step < required_row_bytes or len(message.data) < step * height:
        raise ValueError(
            f"Gazebo {name} image data/stride does not match {width}x{height}"
        )
    rows = np.frombuffer(
        message.data, dtype=np.uint8, count=step * height
    ).reshape(height, step)
    pixels = rows[:, :required_row_bytes].reshape(height, width, channels)

    if name == "RGB_INT8":
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    if name == "BGR_INT8":
        return pixels.copy()
    if name == "RGBA_INT8":
        return cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGR)
    if name == "BGRA_INT8":
        return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
    if name == "L_INT8":
        return cv2.cvtColor(pixels[:, :, 0], cv2.COLOR_GRAY2BGR)

    bayer_codes = {
        "BAYER_RGGB8": cv2.COLOR_BAYER_RG2BGR,
        "BAYER_BGGR8": cv2.COLOR_BAYER_BG2BGR,
        "BAYER_GBRG8": cv2.COLOR_BAYER_GB2BGR,
        "BAYER_GRBG8": cv2.COLOR_BAYER_GR2BGR,
    }
    return cv2.cvtColor(pixels[:, :, 0], bayer_codes[name])


def choose_camera_topic(topics: list[str], model_hint: str) -> str | None:
    """Choose a Gazebo RGB image topic, preferring the requested PX4 model."""

    candidates = sorted(
        topic
        for topic in topics
        if topic.endswith("/image") and "/sensor/" in topic
    )
    preferred = [topic for topic in candidates if model_hint in topic]
    if preferred:
        return preferred[0]
    return candidates[0] if len(candidates) == 1 else None


def _load_gazebo_bindings(version: int | None = None) -> tuple[Any, Any, Any]:
    versions = {13: 10, 14: 11, 15: 12}
    candidates = [version] if version is not None else [13, 15, 14]
    errors: list[str] = []
    for transport_version in candidates:
        if transport_version not in versions:
            raise ValueError(f"Unsupported Gazebo Transport version: {transport_version}")
        messages_version = versions[transport_version]
        try:
            transport = import_module(f"gz.transport{transport_version}")
            image_module = import_module(f"gz.msgs{messages_version}.image_pb2")
        except ImportError as exc:
            errors.append(str(exc))
            continue
        return transport.Node, image_module.Image, image_module.PixelFormatType
    detail = errors[-1] if errors else "bindings not found"
    raise RuntimeError(
        "Gazebo Python bindings are unavailable. For Gazebo Harmonic install "
        f"`sudo apt install python3-gz-transport13`. Last import error: {detail}"
    )


class GazeboCameraSource:
    """Yield latest-only RGB frames from a Gazebo Transport image topic."""

    def __init__(
        self,
        topic: str = "auto",
        *,
        timeout_s: float = 30.0,
        model_hint: str = "x500_mono_cam_down",
        transport_version: int | None = None,
    ) -> None:
        self.topic = topic
        self.timeout_s = timeout_s
        self.model_hint = model_hint
        self.transport_version = transport_version
        self.selected_topic: str | None = None

    def frames(self, stop_event: threading.Event) -> Iterator[CapturedFrame]:
        Node, Image, PixelFormatType = _load_gazebo_bindings(
            self.transport_version
        )
        node = Node()
        topic = self._resolve_topic(node, stop_event)
        self.selected_topic = topic
        queue: Queue[CapturedFrame] = Queue(maxsize=1)
        queue_lock = threading.Lock()
        error_lock = threading.Lock()
        callback_error: list[BaseException] = []

        def on_image(message: Any) -> None:
            try:
                received_at = time.monotonic()
                format_name = PixelFormatType.Name(message.pixel_format_type)
                frame = decode_gazebo_image(message, format_name)
                source_timestamp = _image_timestamp(message)
                captured = CapturedFrame(
                    frame=frame,
                    received_at=received_at,
                    source_timestamp_s=source_timestamp,
                )
                with queue_lock:
                    try:
                        queue.put_nowait(captured)
                    except Full:
                        try:
                            queue.get_nowait()
                        except Empty:
                            pass
                        queue.put_nowait(captured)
            except BaseException as exc:
                with error_lock:
                    if not callback_error:
                        callback_error.append(exc)

        if not node.subscribe(Image, topic, on_image):
            raise RuntimeError(f"Gazebo refused camera subscription to {topic}")

        deadline = time.monotonic() + self.timeout_s
        while not stop_event.is_set():
            with error_lock:
                if callback_error:
                    raise RuntimeError(
                        f"Failed to decode Gazebo camera frame: {callback_error[0]}"
                    ) from callback_error[0]
            try:
                captured = queue.get(timeout=0.25)
            except Empty:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"No images arrived on Gazebo topic {topic} for "
                        f"{self.timeout_s:g}s. Ensure simulation is unpaused."
                    )
                continue
            deadline = time.monotonic() + self.timeout_s
            yield captured

    def _resolve_topic(self, node: Any, stop_event: threading.Event) -> str:
        if self.topic != "auto":
            return self.topic
        deadline = time.monotonic() + self.timeout_s
        last_candidates: list[str] = []
        while not stop_event.is_set() and time.monotonic() < deadline:
            topics = list(node.topic_list())
            last_candidates = sorted(topic for topic in topics if topic.endswith("/image"))
            selected = choose_camera_topic(topics, self.model_hint)
            if selected is not None:
                return selected
            stop_event.wait(0.25)
        suffix = f" Found: {last_candidates}" if last_candidates else ""
        raise TimeoutError(
            "Could not auto-select a Gazebo camera topic. Pass --camera-topic "
            "using a value from `gz topic -l | grep image`." + suffix
        )


def _image_timestamp(message: Any) -> float | None:
    try:
        stamp = message.header.stamp
        return float(stamp.sec) + float(stamp.nsec) * 1e-9
    except (AttributeError, TypeError, ValueError):
        return None
