import json
import math
import os
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

from PyQt6.QtCore import QObject, QProcess, pyqtProperty, pyqtSignal, pyqtSlot


class PhoneModel(QObject):
    changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._devices = []
        self._status = "Refresh to find paired phones"
        self._process = QProcess(self)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._error)
        self._action = ""
        self._pairing = False
        self._visible = False
        self._confirmation = ""
        self._helper = QProcess(self)
        self._helper.readyReadStandardOutput.connect(self._helper_output)
        self._helper.finished.connect(self._helper_finished)

    @pyqtProperty("QVariantList", notify=changed)
    def devices(self):
        return self._devices

    @pyqtProperty(str, notify=changed)
    def status(self):
        return self._status

    @pyqtProperty(bool, notify=changed)
    def busy(self):
        return bool(self._action) or self._helper.state() != QProcess.ProcessState.NotRunning

    def _run(self, action, arguments, status):
        if self.busy:
            return
        self._action = action
        self._status = status
        self.changed.emit()
        self._process.start("bluetoothctl", ["--timeout", "12", *arguments])

    @pyqtSlot()
    def refresh(self):
        if self.busy:
            return
        self._pairing = False
        self._devices = []
        self._run("list", ["devices", "Paired"], "Checking paired devices…")

    @pyqtSlot(str)
    def connectDevice(self, address):
        if any(device["address"] == address for device in self._devices):
            self._run("connect", ["connect", address], "Connecting…")

    @pyqtProperty(bool, notify=changed)
    def pairing(self):
        return self._pairing

    @pyqtProperty(str, notify=changed)
    def confirmation(self):
        return self._confirmation

    def _start_helper(self, arguments, status):
        if self.busy:
            return
        self._status = status
        self._helper.start(sys.executable, [str(Path(__file__).with_name("bluetooth_agent.py")), *arguments])
        self.changed.emit()

    @pyqtProperty(bool, notify=changed)
    def discoverable(self):
        return self._visible

    @pyqtSlot()
    def showOnPhone(self):
        if self._visible:
            self._helper.write(b"cancel\n")
        elif not self.busy:
            self._pairing = False
            self._start_helper(["discoverable"], "Making the Pi visible…")

    @pyqtSlot()
    def scan(self):
        if self.busy:
            return
        self._devices = []
        self._pairing = True
        self._start_helper(["scan"], "Scanning… Keep Bluetooth settings open on your phone.")

    @pyqtSlot(str)
    def pairDevice(self, address):
        if self._pairing and any(device["address"] == address for device in self._devices):
            self._start_helper(["pair", address], "Check your phone for a pairing prompt.")

    @pyqtSlot(bool)
    def confirm(self, accepted):
        if self._confirmation and self.busy:
            self._helper.write(b"yes\n" if accepted else b"no\n")
            self._confirmation = ""
            self.changed.emit()

    @pyqtSlot(str)
    def media(self, action):
        if action in {"Play", "Pause", "Next", "Previous"}:
            self._start_helper([action], "Sending playback command…")

    def _helper_output(self):
        while self._helper.canReadLine():
            try:
                message = json.loads(bytes(self._helper.readLine()))
            except ValueError:
                continue
            kind, value = message["kind"], message["value"]
            if kind == "devices":
                self._devices = value
                self._status = "Select your phone to pair" if value else "No discoverable devices found"
            elif kind == "visible":
                self._visible = True
                self._status = f'Open Bluetooth on your phone and select “{value}” (90 seconds).'
            elif kind == "confirm":
                self._confirmation = value
                self._status = ("Accept the pairing request from your phone." if value == "pairing"
                                else "Confirm the matching code on both screens.")
            elif kind == "dismiss":
                self._confirmation = ""
            elif kind == "display":
                self._status = f"Enter {value} on your phone"
            else:
                self._status = value
            self.changed.emit()

    def _helper_finished(self, code, _exit_status):
        self._helper_output()
        self._confirmation = ""
        self._visible = False
        if code and self._helper.readAllStandardError():
            self._status = "Bluetooth helper unavailable. Check BlueZ, python3-dbus and python3-gi."
        self.changed.emit()

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._action = ""
            self._status = "Bluetooth requires BlueZ (bluetoothctl)"
            self.changed.emit()

    def _finished(self, code, exit_status):
        output = bytes(self._process.readAllStandardOutput()).decode(errors="replace")
        errors = bytes(self._process.readAllStandardError()).decode(errors="replace")
        success = code == 0 and exit_status == QProcess.ExitStatus.NormalExit
        if self._action == "list":
            entries = re.findall(r"^Device ((?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}) (.+)$",
                                 output, re.MULTILINE)
            self._devices = ([{"address": address, "name": name.strip()}
                              for address, name in entries] if success else [])
            self._status = (f"{len(self._devices)} paired devices" if self._devices
                            else "No paired devices found")
        else:
            self._status = "Bluetooth connected" if success and "Connection successful" in output else "Connection could not be confirmed"
        if not success:
            lines = (errors or output).strip().splitlines()
            self._status = lines[-1] if lines else "Bluetooth command failed"
        self._action = ""
        self.changed.emit()


def load_route():
    filename = os.environ.get("TELINHA_GPX")
    if not filename:
        return [], "Set TELINHA_GPX to preview a saved route"
    try:
        root = ElementTree.parse(Path(filename)).getroot()
        segments = []
        for parent, tag in (("trkseg", "trkpt"), ("rte", "rtept")):
            for segment in root.findall(f".//{{*}}{parent}"):
                points = []
                for point in segment.findall(f"{{*}}{tag}"):
                    lat, lon = float(point.attrib["lat"]), float(point.attrib["lon"])
                    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                        raise ValueError("Invalid coordinates")
                    points.append((lon, lat))
                if len(points) >= 2:
                    segments.append(points)
        if not segments:
            return [], "This GPX file contains no route or track"
        points = [point for segment in segments for point in segment]
        south, north = min(p[1] for p in points), max(p[1] for p in points)
        west = min(p[0] for p in points)
        longitude_scale = math.cos(math.radians((south + north) / 2))
        route = [[[(lon - west) * longitude_scale, north - lat] for lon, lat in segment]
                 for segment in segments]
        return route, Path(filename).name
    except (OSError, ElementTree.ParseError, KeyError, ValueError):
        return [], "Unable to read the GPX route"
