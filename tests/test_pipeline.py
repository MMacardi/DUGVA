import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from uav_monitoring.config import PipelineConfig
from uav_monitoring.models import BoundingBox, TrackedDetection
from uav_monitoring.pipeline import VideoPipeline


ROOT = Path(__file__).resolve().parents[1]


class FakeTracker:
    def track(self, frame):
        detection = TrackedDetection(
            tracking_id=7,
            class_id=2,
            class_name="car",
            confidence=0.9,
            bbox=BoundingBox(20.0, 10.0, 44.0, 38.0),
        )
        return [detection], frame.copy()


class VideoPipelineTests(unittest.TestCase):
    def test_synthetic_video_runs_end_to_end_without_model(self):
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            video = temp / "input.avi"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 48)
            )
            if not writer.isOpened():
                self.skipTest("OpenCV build cannot create an MJPG test video")
            for index in range(3):
                frame = np.full((48, 64, 3), index * 20, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            output = temp / "targets.jsonl"
            config = PipelineConfig(
                video_path=video,
                telemetry_path=ROOT / "data" / "telemetry" / "simulated.csv",
                horizontal_fov_deg=90.0,
                vertical_fov_deg=90.0,
                output_jsonl=output,
            )
            published = []
            summary = VideoPipeline(config, tracker=FakeTracker()).run(
                on_frame=lambda record, jpeg: published.append((record, jpeg)),
                encode_jpeg=True,
            )

            self.assertEqual(summary.frames_read, 3)
            self.assertEqual(summary.frames_processed, 3)
            self.assertEqual(summary.target_observations, 3)
            self.assertEqual(len(published), 3)
            self.assertTrue(all(jpeg for _, jpeg in published))
            first_target = published[0][0]["targets"][0]
            self.assertEqual(first_target["tracking_id"], 7)
            self.assertEqual(first_target["class"], "car")
            self.assertAlmostEqual(first_target["north_m"], 0.0)
            self.assertAlmostEqual(first_target["east_m"], 0.0)

            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[-1]["frame_id"], 2)


if __name__ == "__main__":
    unittest.main()
