import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from uav_monitoring.cli import build_parser, _config


class CliTests(unittest.TestCase):
    def test_detection_only_needs_no_telemetry(self):
        args = build_parser().parse_args(["run", "--video", "footage.mp4"])
        config = _config(args, realtime=False)
        self.assertIsNone(config.telemetry_path)
        self.assertEqual(config.confidence,.3)
        config.validate(require_inputs=False)

    def test_geolocation_requires_explicit_camera_fov(self):
        args = build_parser().parse_args(["run","--video","footage.mp4","--telemetry","flight.csv"])
        config = _config(args,realtime=False)
        with self.assertRaisesRegex(ValueError,"explicitly"):
            config.validate(require_inputs=False)

    def test_old_command_removed(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["serve-sim"])
