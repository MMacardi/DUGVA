import unittest
from pathlib import Path

from uav_monitoring.telemetry import TelemetrySample, TelemetrySeries


ROOT = Path(__file__).resolve().parents[1]


class TelemetrySeriesTests(unittest.TestCase):
    def test_loads_sample_csv(self):
        series = TelemetrySeries.from_csv(
            ROOT / "data" / "telemetry" / "simulated.csv"
        )
        self.assertEqual(len(series), 51)
        self.assertEqual(series.first_timestamp, 0.0)
        self.assertEqual(series.last_timestamp, 10.0)

    def test_nearest_prefers_earlier_sample_on_tie(self):
        series = TelemetrySeries(
            [
                TelemetrySample(0.0, 30.0, 70.0, 40.0, 0.0, 0.0, 0.0),
                TelemetrySample(1.0, 31.0, 71.0, 40.0, 0.0, 0.0, 0.0),
            ]
        )
        self.assertEqual(series.nearest(0.5).timestamp, 0.0)

    def test_rejects_sample_outside_max_gap(self):
        series = TelemetrySeries(
            [TelemetrySample(0.0, 30.0, 70.0, 40.0, 0.0, 0.0, 0.0)]
        )
        with self.assertRaises(LookupError):
            series.nearest(1.0, max_gap_s=0.2)

    def test_rejects_invalid_coordinates(self):
        with self.assertRaises(ValueError):
            TelemetrySample(0.0, 91.0, 70.0, 40.0, 0.0, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
