"""Read one atomic Pi dashboard snapshot, including optional instrument inputs."""
import json
import os
from pathlib import Path
from time import time

LAMPS = ("left_turn", "right_turn", "low_beam", "high_beam", "battery_warning", "oil_warning")


class DashInput:
    def __init__(self, filename):
        self.path = Path(filename)

    def read(self, seconds):
        try:
            with self.path.open(encoding="utf-8") as stream:
                if abs(time() - os.fstat(stream.fileno()).st_mtime) > 2:
                    return None
                data = json.loads(stream.read(4096))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None

        result = {}
        for key in ("speed", "rpm", "throttle", "fuel"):
            value = data.get(key)
            if type(value) is int and value >= 0 and (key in ("speed", "rpm") or value <= 100):
                result[key] = value
        for key in ("coolant", "analog_temp", "digital_temp"):
            value = data.get(key)
            if type(value) in (int, float) and -273.15 <= value <= 999:
                result[key] = round(value, 1)
        for key in LAMPS:
            if type(data.get(key)) is bool:
                result[key] = data[key]
        if data.get("turn_pulses") is True:
            result["turn_pulses"] = True
        return result if any(key != "turn_pulses" for key in result) else None
