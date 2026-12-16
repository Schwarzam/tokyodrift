import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.dash_input import DashInput, LAMPS
from backend.telemetry_stream import TelemetryStream


class DashInputTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "dash.json"
        self.stream = TelemetryStream(DashInput(self.path), False)

    def snapshot(self, seconds=0.1):
        with patch("backend.telemetry_stream.monotonic", return_value=self.stream.started + seconds):
            return self.stream.snapshot()["reading"]

    def test_lamps_and_temperatures(self):
        data = dict.fromkeys(LAMPS, True)
        data.update(analog_temp=87.5, digital_temp=91)
        self.path.write_text(json.dumps(data))
        self.assertEqual(self.snapshot(), dict(data, turn_lit=True))
        self.assertEqual(self.snapshot(0.6), dict(data, turn_lit=False))
        data["turn_pulses"] = True
        self.path.write_text(json.dumps(data))
        self.assertTrue(self.snapshot(0.6)["turn_lit"])
        os.utime(self.path, (0, 0))
        self.assertIsNone(self.snapshot())

    def test_legacy_and_invalid_fields(self):
        self.path.write_text('{"coolant":89,"battery_warning":"false","oil_warning":true}')
        self.assertEqual(self.snapshot(), dict(coolant=89, analog_temp=89, digital_temp=89, oil_warning=True))
        self.path.write_text('{"digital_temp":93}')
        self.assertEqual(self.snapshot(), {"digital_temp": 93})
        self.path.write_text('{"oil_warning":')
        self.assertIsNone(self.snapshot())
