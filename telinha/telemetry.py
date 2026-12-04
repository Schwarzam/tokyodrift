import json
from os import fstat
from pathlib import Path
from dataclasses import dataclass
from math import sin
from time import monotonic, time

from PyQt6.QtCore import QObject, QTimer, pyqtProperty, pyqtSignal, pyqtSlot


@dataclass(frozen=True)
class Reading:
    speed: int
    rpm: int
    coolant: int
    throttle: int


class SimulatedSpeeduino:
    def read(self, seconds: float) -> Reading:
        load = (1 + sin(seconds / 4)) / 2
        return Reading(
            speed=round(24 + 96 * load),
            rpm=round(900 + 5000 * load),
            coolant=round(87 + 4 * sin(seconds / 15)),
            throttle=round(8 + 82 * load),
        )


class SharedDashTelemetry:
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
            return Reading(*(frame[key] for key in keys))
        except (OSError, ValueError):
            return None


class TelemetryModel(QObject):
    readingChanged = pyqtSignal()
    pausedChanged = pyqtSignal()

    def __init__(self, source):
        super().__init__()
        self._source = source
        self._started = monotonic()
        self._paused_at = None
        self._reading = source.read(0)
        self._timer = QTimer(self, interval=100)
        self._timer.timeout.connect(self._update)
        self._timer.start()

    def _update(self):
        reading = self._source.read(monotonic() - self._started)
        if reading != self._reading:
            self._reading = reading
            self.readingChanged.emit()

    @pyqtProperty(bool, constant=True)
    def simulated(self):
        return isinstance(self._source, SimulatedSpeeduino)

    @pyqtProperty(bool, notify=readingChanged)
    def available(self):
        return self._reading is not None

    @pyqtProperty(int, notify=readingChanged)
    def speed(self):
        return self._reading.speed if self.available else 0

    @pyqtProperty(int, notify=readingChanged)
    def rpm(self):
        return self._reading.rpm if self.available else 0

    @pyqtProperty(int, notify=readingChanged)
    def coolant(self):
        return self._reading.coolant if self.available else 0

    @pyqtProperty(int, notify=readingChanged)
    def throttle(self):
        return self._reading.throttle if self.available else 0

    @pyqtProperty(bool, notify=pausedChanged)
    def paused(self):
        return self._paused_at is not None

    @pyqtSlot()
    def togglePaused(self):
        if not self.simulated:
            return
        now = monotonic()
        if self._paused_at is None:
            self._paused_at = now
            self._timer.stop()
        else:
            self._started += now - self._paused_at
            self._paused_at = None
            self._timer.start()
        self.pausedChanged.emit()
