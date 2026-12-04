from dataclasses import dataclass
from math import sin
from time import monotonic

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

    @pyqtProperty(int, notify=readingChanged)
    def speed(self):
        return self._reading.speed

    @pyqtProperty(int, notify=readingChanged)
    def rpm(self):
        return self._reading.rpm

    @pyqtProperty(int, notify=readingChanged)
    def coolant(self):
        return self._reading.coolant

    @pyqtProperty(int, notify=readingChanged)
    def throttle(self):
        return self._reading.throttle

    @pyqtProperty(bool, notify=pausedChanged)
    def paused(self):
        return self._paused_at is not None

    @pyqtSlot()
    def togglePaused(self):
        now = monotonic()
        if self._paused_at is None:
            self._paused_at = now
            self._timer.stop()
        else:
            self._started += now - self._paused_at
            self._paused_at = None
            self._timer.start()
        self.pausedChanged.emit()
