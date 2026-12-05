import json
import sys
from pathlib import Path

from PyQt6.QtCore import QObject, QProcess, QTimer, pyqtProperty, pyqtSignal, pyqtSlot
from PyQt6.QtNetwork import QAbstractSocket, QNetworkInterface


class WifiModel(QObject):
    changed = pyqtSignal()
    addressesChanged = pyqtSignal()
    connected = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._networks = []
        self._status = "Scan to find Wi-Fi networks"
        self._addresses = ""
        self._payload = b""
        self._process = QProcess(self)
        self._process.started.connect(self._send_input)
        self._process.errorOccurred.connect(self._process_error)
        self._process.finished.connect(self._finished)
        self._poll = QTimer(self, interval=2000)
        self._poll.timeout.connect(self._refresh_addresses)
        self._poll.start()
        self._refresh_addresses()

    @pyqtProperty("QVariantList", notify=changed)
    def networks(self):
        return self._networks

    @pyqtProperty(str, notify=changed)
    def status(self):
        return self._status

    @pyqtProperty(bool, notify=changed)
    def busy(self):
        return self._process.state() != QProcess.ProcessState.NotRunning

    @pyqtProperty(str, notify=addressesChanged)
    def addresses(self):
        return self._addresses

    def _refresh_addresses(self):
        addresses = []
        flags = QNetworkInterface.InterfaceFlag
        for interface in QNetworkInterface.allInterfaces():
            if interface.flags() & flags.IsLoopBack or not interface.flags() & flags.IsUp:
                continue
            for entry in interface.addressEntries():
                address = entry.ip()
                if address.protocol() == QAbstractSocket.NetworkLayerProtocol.IPv4Protocol:
                    addresses.append(f"{interface.name()}  {address.toString()}")
        text = "  ·  ".join(sorted(addresses))
        if text != self._addresses:
            self._addresses = text
            self.addressesChanged.emit()

    def _run(self, action, status, payload=b""):
        if self.busy:
            return
        self._status = status
        self._payload = payload
        helper = Path(__file__).with_name("wifi_backend.py")
        self._process.start(sys.executable, [str(helper), action])
        self.changed.emit()

    def _send_input(self):
        if self._payload:
            self._process.write(self._payload)
        self._payload = b""
        self._process.closeWriteChannel()

    @pyqtSlot()
    def scan(self):
        self._run("scan", "Scanning for Wi-Fi…")

    @pyqtSlot(int, str)
    def join(self, index, password):
        if not 0 <= index < len(self._networks):
            return
        network = self._networks[index]
        payload = json.dumps({"radio": network["radio"], "path": network["path"],
                              "password": password}).encode()
        self._run("connect", f"Joining {network['ssid']}…", payload)

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._payload = b""
            self._status = "Could not start the Wi-Fi helper"
            self.changed.emit()

    def _finished(self, code, exit_status):
        output = bytes(self._process.readAllStandardOutput())
        self._process.readAllStandardError()
        try:
            result = json.loads(output) if code == 0 else {}
        except ValueError:
            result = {}
        if "networks" in result:
            self._networks = result["networks"]
            self._status = "Select a network" if self._networks else "No Wi-Fi networks found"
        elif result.get("connected"):
            self._refresh_addresses()
            self._status = "Connected to Wi-Fi"
            self.connected.emit()
        else:
            self._status = result.get("error", "Wi-Fi requires NetworkManager and python3-dbus")
        self.changed.emit()
