"""Input contract checks for simulation and future telemetry publishers."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telinha.telemetry_sources import SharedDashTelemetry, SimulatedSpeeduino


class TelemetrySourcesTest(unittest.TestCase):
    def test_simulation_controls(self):
        source = SimulatedSpeeduino()
        source.set_indicator("left")
        source.adjust_fuel(-100)
        reading = source.read(0)
        self.assertTrue(reading.left_turn)
        self.assertFalse(reading.right_turn)
        self.assertEqual(reading.fuel, 0)
        source.set_indicator("hazard")
        source.adjust_fuel(200)
        reading = source.read(0)
        self.assertTrue(reading.left_turn and reading.right_turn)
        self.assertEqual(reading.fuel, 100)

    def test_shared_frame_accepts_optional_instruments(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.json"
            source = SharedDashTelemetry(path)
            frame = {"speed": 42, "rpm": 2150, "coolant": 88, "throttle": 17}
            path.write_text(json.dumps(frame))
            self.assertIsNone(source.read(0).fuel)
            frame.update(fuel=68, left_turn=False, right_turn=True)
            path.write_text(json.dumps(frame))
            reading = source.read(0)
            self.assertEqual(reading.fuel, 68)
            self.assertTrue(reading.right_turn)
            frame["fuel"] = 120
            path.write_text(json.dumps(frame))
            self.assertIsNone(source.read(0))


if __name__ == "__main__":
    unittest.main()
