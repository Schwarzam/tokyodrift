from time import monotonic

from PyQt6.QtCore import QObject, QTimer, pyqtProperty, pyqtSignal, pyqtSlot
from .telemetry_sources import SimulatedSpeeduino, TelemetrySource


class TelemetryModel(QObject):
    readingChanged = pyqtSignal()
    pausedChanged = pyqtSignal()

    def __init__(self, source: TelemetrySource):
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

    @pyqtProperty(bool, notify=readingChanged)
    def fuelAvailable(self):
        return self.available and self._reading.fuel is not None

    @pyqtProperty(int, notify=readingChanged)
    def fuel(self):
        return self._reading.fuel if self.fuelAvailable else 0

    @pyqtProperty(bool, notify=readingChanged)
    def leftTurn(self):
        return self.available and self._reading.left_turn

    @pyqtProperty(bool, notify=readingChanged)
    def rightTurn(self):
        return self.available and self._reading.right_turn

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

    def _refresh_simulation(self):
        seconds = (self._paused_at if self.paused else monotonic()) - self._started
        self._reading = self._source.read(seconds)
        self.readingChanged.emit()

    @pyqtSlot(str)
    def setIndicator(self, side):
        if self.simulated and side in {"left", "right", "hazard", "off"}:
            self._source.set_indicator(side)
            self._refresh_simulation()

    @pyqtSlot(int)
    def adjustFuel(self, delta):
        if self.simulated:
            self._source.adjust_fuel(delta)
            self._refresh_simulation()
