import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from uav_monitoring.config import SimulationConfig
from uav_monitoring.gazebo import (
    CapturedFrame,
    choose_camera_topic,
    decode_gazebo_image,
)
from uav_monitoring.mavsdk_source import telemetry_sample_from_mavsdk
from uav_monitoring.models import BoundingBox, TrackedDetection
from uav_monitoring.simulation_pipeline import SimulationPipeline
from uav_monitoring.telemetry import LiveTelemetryBuffer, TelemetrySample


class GazeboInputTests(unittest.TestCase):
    def test_decodes_rgb_image_with_row_padding_to_bgr(self):
        message = SimpleNamespace(
            width=2,
            height=1,
            step=8,
            data=bytes([1, 2, 3, 10, 20, 30, 99, 99]),
        )

        frame = decode_gazebo_image(message, "RGB_INT8")

        np.testing.assert_array_equal(
            frame,
            np.array([[[3, 2, 1], [30, 20, 10]]], dtype=np.uint8),
        )

    def test_camera_topic_prefers_down_camera_model(self):
        topics = [
            "/world/aruco/model/other/link/camera/sensor/rgb/image",
            "/world/aruco/model/x500_mono_cam_down_0/link/camera_link/sensor/camera/image",
        ]

        self.assertEqual(
            choose_camera_topic(topics, "x500_mono_cam_down"), topics[1]
        )


class TelemetryInputTests(unittest.TestCase):
    def test_live_buffer_matches_closest_receive_time(self):
        buffer = LiveTelemetryBuffer()
        earlier = TelemetrySample(10.0, 30.0, 70.0, 20.0, 0.0, 0.0, 0.0)
        later = TelemetrySample(10.2, 30.1, 70.1, 21.0, 1.0, 2.0, 3.0)
        buffer.append(later)
        buffer.append(earlier)

        self.assertIs(buffer.nearest(10.11, max_gap_s=0.2), later)
        with self.assertRaises(LookupError):
            buffer.nearest(11.0, max_gap_s=0.2)

    def test_converts_mavsdk_position_and_euler_attitude(self):
        position = SimpleNamespace(
            latitude_deg=43.2389,
            longitude_deg=76.8897,
            relative_altitude_m=30.5,
        )
        attitude = SimpleNamespace(roll_deg=1.0, pitch_deg=-2.0, yaw_deg=90.0)

        sample = telemetry_sample_from_mavsdk(position, attitude, 123.0)

        self.assertEqual(sample.timestamp, 123.0)
        self.assertEqual(sample.latitude, 43.2389)
        self.assertEqual(sample.longitude, 76.8897)
        self.assertEqual(sample.altitude, 30.5)
        self.assertEqual((sample.roll, sample.pitch, sample.yaw), (1.0, -2.0, 90.0))


class _FakeTracker:
    def track(self, frame):
        detection = TrackedDetection(
            tracking_id=4,
            class_id=2,
            class_name="car",
            confidence=0.9,
            bbox=BoundingBox(20.0, 10.0, 44.0, 38.0),
        )
        return [detection], frame.copy()


class _FakeTelemetrySource:
    def run(self, stop_event, publish):
        while not stop_event.is_set():
            publish(
                TelemetrySample(
                    time.monotonic(), 43.2389, 76.8897, 30.0, 0.0, 0.0, 0.0
                )
            )
            stop_event.wait(0.005)


class _FakeCameraSource:
    def frames(self, stop_event):
        for index in range(2):
            if stop_event.is_set():
                return
            yield CapturedFrame(
                frame=np.zeros((48, 64, 3), dtype=np.uint8),
                received_at=time.monotonic(),
                source_timestamp_s=index / 30.0,
            )


class SimulationPipelineTests(unittest.TestCase):
    def test_live_pipeline_combines_camera_telemetry_and_tracking(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "targets.jsonl"
            config = SimulationConfig(
                horizontal_fov_deg=90.0,
                vertical_fov_deg=90.0,
                max_sync_gap_s=0.5,
                connection_timeout_s=1.0,
                camera_timeout_s=1.0,
                output_jsonl=output,
            )
            records = []
            pipeline = SimulationPipeline(
                config,
                tracker=_FakeTracker(),
                camera_source=_FakeCameraSource(),
                telemetry_source=_FakeTelemetrySource(),
            )

            summary = pipeline.run(
                on_frame=lambda record, _jpeg: records.append(record)
            )

            self.assertEqual(summary.frames_read, 2)
            self.assertEqual(summary.frames_processed, 2)
            self.assertEqual(summary.target_observations, 2)
            self.assertFalse(summary.stopped)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["source_timestamp"], 0.0)
            self.assertEqual(records[0]["targets"][0]["tracking_id"], 4)
            self.assertAlmostEqual(records[0]["targets"][0]["north_m"], 0.0)
            self.assertAlmostEqual(records[0]["targets"][0]["east_m"], 0.0)
            self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
