"""Desktop-only Bluetooth and media demo with the same QML contract as PhoneModel."""

from PyQt6.QtCore import pyqtProperty, pyqtSlot

from .center import PhoneModel


DEMO_ADDRESS = "02:00:00:00:00:01"
DEMO_PHONE = "Demo phone"
DEMO_TRACKS = (
    ("Night Drive", "Telinha Demo"),
    ("City Lights", "Telinha Demo"),
    ("Open Road", "Telinha Demo"),
)


class SimulatedPhoneModel(PhoneModel):
    """Exercise pairing and playback UI without a radio, BlueZ, or Spotify."""

    def __init__(self):
        super().__init__()
        self._paired = False
        self._connected = False
        self._track_index = 0
        self._status = "Simulated Bluetooth · pair the demo phone"

    @pyqtProperty(bool, constant=True)
    def simulated(self):
        return True

    @pyqtSlot()
    def refresh(self):
        self._pairing = False
        self._devices = [self._demo_device()] if self._paired else []
        self._status = ("Simulated Bluetooth · tap Demo phone to connect" if self._paired
                        else "Simulated Bluetooth · no paired devices")
        self.changed.emit()

    @pyqtSlot(str)
    def connectDevice(self, address):
        if self._paired and address == DEMO_ADDRESS:
            self._connected = True
            self._devices = [self._demo_device()]
            self._status = "Simulated Bluetooth · Demo phone connected"
            self._update_media()

    @pyqtSlot()
    def showOnPhone(self):
        if self._visible:
            self._visible = False
            self._confirmation = ""
            self._status = "Simulated pairing stopped"
        else:
            self._pairing = False
            self._visible = True
            self._confirmation = "482731"
            self._status = "Simulated pairing · confirm the demo code"
        self.changed.emit()

    @pyqtSlot()
    def scan(self):
        self._pairing = True
        self._visible = False
        self._confirmation = ""
        self._devices = [] if self._paired else [self._demo_device()]
        self._status = ("Simulated scan · no new phones" if self._paired
                        else "Simulated scan · tap Demo phone to pair")
        self.changed.emit()

    @pyqtSlot(str)
    def pairDevice(self, address):
        if self._pairing and address == DEMO_ADDRESS and not self._paired:
            self._confirmation = "482731"
            self._status = "Simulated pairing · confirm the demo code"
            self.changed.emit()

    @pyqtSlot(bool)
    def confirm(self, accepted):
        if not self._confirmation:
            return
        self._confirmation = ""
        self._visible = False
        self._pairing = False
        if accepted:
            self._paired = True
            self._devices = [self._demo_device()]
            self._status = "Simulated pairing complete · tap Demo phone to connect"
        else:
            self._status = "Simulated pairing rejected"
        self.changed.emit()

    @pyqtSlot(str)
    def media(self, action):
        if action not in {"Play", "Pause", "Next", "Previous"}:
            return
        if not self._connected:
            self._status = "Simulated phone is disconnected · connect it in Phone"
            self.changed.emit()
            return
        if action == "Next":
            self._track_index = (self._track_index + 1) % len(DEMO_TRACKS)
            self._playback_status = "playing"
        elif action == "Previous":
            self._track_index = (self._track_index - 1) % len(DEMO_TRACKS)
            self._playback_status = "playing"
        else:
            self._playback_status = "playing" if action == "Play" else "paused"
        self._update_media()

    @pyqtSlot()
    def refreshMedia(self):
        if self._connected:
            self._update_media()
        else:
            self._track_title = ""
            self._track_artist = ""
            self._playback_status = "unavailable"
            self._status = "Simulated phone is disconnected · connect it in Phone"
            self.changed.emit()

    def _demo_device(self):
        return {"address": DEMO_ADDRESS, "name": DEMO_PHONE, "connected": self._connected}

    def _update_media(self):
        self._track_title, self._track_artist = DEMO_TRACKS[self._track_index]
        self._status = "Simulated media · " + self._playback_status
        self.changed.emit()
