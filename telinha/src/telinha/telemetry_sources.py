"""Telemetry inputs. Hardware adapters will implement TelemetrySource.read()."""

import json
from dataclasses import dataclass
from math import sin
from os import fstat
from pathlib import Path
from time import time
from typing import Protocol


@dataclass(frozen=True)
class Reading:
    speed: int       # km/h
    rpm: int
    coolant: int     # °C
    throttle: int    # percent
    fuel: int | None = None  # percent; None until a sensor is connected
    left_turn: bool = False
    right_turn: bool = False


class TelemetrySource(Protocol):
    def read(self, seconds: float) -> Reading | None:
        """Return the latest complete frame, or None when data is unavailable."""
        ...


class SimulatedSpeeduino:
    def __init__(self):
        self.fuel = 68
        self.left_turn = False
        self.right_turn = False

    def set_indicator(self, side: str):
        if side == "left":
            self.left_turn, self.right_turn = not self.left_turn or self.right_turn, False
        elif side == "right":
            self.left_turn, self.right_turn = False, not self.right_turn or self.left_turn
        elif side == "hazard":
            active = not (self.left_turn and self.right_turn)
            self.left_turn = self.right_turn = active
        elif side == "off":
            self.left_turn = self.right_turn = False

    def adjust_fuel(self, delta: int):
        self.fuel = max(0, min(100, self.fuel + delta))

    def read(self, seconds: float) -> Reading:
        load = (1 + sin(seconds / 4)) / 2
        return Reading(
            speed=round(24 + 96 * load),
            rpm=round(900 + 5000 * load),
            coolant=round(87 + 4 * sin(seconds / 15)),
            throttle=round(8 + 82 * load),
            fuel=self.fuel,
            left_turn=self.left_turn,
            right_turn=self.right_turn,
        )


class SharedDashTelemetry:
    """Read frames published atomically by another local process."""

    def __init__(self, filename):
        self._path = Path(filename)

    def read(self, seconds: float) -> Reading | None:
        try:
            with self._path.open(encoding="utf-8") as stream:
                if abs(time() - fstat(stream.fileno()).st_mtime) > 2:
                    return None
                frame = json.loads(stream.read(4096))
            keys = ("speed", "rpm", "coolant", "throttle")
            if not isinstance(frame, dict) or any(type(frame.get(key)) is not int for key in keys):
                return None
            if frame["speed"] < 0 or frame["rpm"] < 0 or not 0 <= frame["throttle"] <= 100:
                return None
            fuel = frame.get("fuel")
            left = frame.get("left_turn", False)
            right = frame.get("right_turn", False)
            if fuel is not None and (type(fuel) is not int or not 0 <= fuel <= 100):
                return None
            if type(left) is not bool or type(right) is not bool:
                return None
            return Reading(*(frame[key] for key in keys), fuel, left, right)
        except (OSError, ValueError):
            return None
