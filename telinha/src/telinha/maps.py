import base64
import json
import math
import os
import sqlite3
from collections import OrderedDict
from pathlib import Path

from PyQt6.QtCore import QObject, QStandardPaths, QTimer, QUrl, pyqtProperty, pyqtSignal, pyqtSlot
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkDiskCache, QNetworkReply, QNetworkRequest, QTcpSocket
from .google_tiles import GoogleTiles


class MapTiles(QObject):
    tileReady = pyqtSignal(str, str)
    tileFailed = pyqtSignal(str)
    sourceReady = pyqtSignal()
    sourceError = pyqtSignal(str)
    attributionChanged = pyqtSignal()
    sourceChanged = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pack = os.environ.get("TELINHA_MAP_PACK")
        google_key = os.environ.get("TELINHA_GOOGLE_MAPS_KEY") if not self._pack else None
        self._provider = "offline" if self._pack else "google" if google_key else "osm"
        self._generation = 0
        self._template = os.environ.get(
            "TELINHA_TILE_URL", "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        )
        self._db = None
        self._position = []
        self._gps_status = "GPS disabled"
        self._has_receiver = False
        if os.environ.get("TELINHA_GPSD", "1") != "0":
            self._gps_status = "Looking for GPS service"
            self._gps_socket = QTcpSocket(self)
            self._gps_socket.connected.connect(self._gps_connected)
            self._gps_socket.errorOccurred.connect(self._gps_disconnected)
            self._gps_socket.readyRead.connect(self._gps_data)
            self._gps_socket.disconnected.connect(self._gps_disconnected)
            self._gps_expiry = QTimer(self, interval=8000, singleShot=True)
            self._gps_expiry.timeout.connect(self._clear_gps)
            self._gps_retry = QTimer(self, interval=5000)
            self._gps_retry.timeout.connect(self._retry_gps)
            self._gps_retry.start()
            self._connect_gps()
        self._memory = OrderedDict()
        self._pending = set()
        self.network = QNetworkAccessManager(self)
        self._google = GoogleTiles(self.network, google_key, self) if google_key else None
        if self._google:
            self._google.ready.connect(self._google_ready)
            self._google.attributionChanged.connect(self.attributionChanged)
            self._google.error.connect(self._google_error)
        self._osm_network = QNetworkAccessManager(self) if self._google else self.network
        if not self._pack:
            cache = QNetworkDiskCache(self._osm_network)
            cache_dir = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
            cache.setCacheDirectory(str(Path(cache_dir) / "map-tiles"))
            cache.setMaximumCacheSize(100 * 1024 * 1024)
            self._osm_network.setCache(cache)
        if self._pack:
            try:
                uri = Path(self._pack).resolve().as_uri() + "?mode=ro"
                self._db = sqlite3.connect(uri, uri=True)
            except (OSError, sqlite3.Error):
                pass

    positionChanged = pyqtSignal()
    gpsStatusChanged = pyqtSignal()

    def _google_ready(self):
        if self._provider == "google":
            self.sourceReady.emit()

    def _google_error(self, message):
        if self._provider == "google":
            self.selectSource("osm")
            self.sourceError.emit("Google Maps unavailable · OpenStreetMap selected")

    def _connect_gps(self):
        self._gps_socket.connectToHost("127.0.0.1", 2947)

    def _retry_gps(self):
        if self._gps_socket.state() == QTcpSocket.SocketState.UnconnectedState:
            self._connect_gps()

    def _set_gps_status(self, status):
        if self._gps_status != status:
            self._gps_status = status
            self.gpsStatusChanged.emit()

    def _gps_connected(self):
        self._set_gps_status("Checking for a GPS receiver")
        self._gps_socket.write(b'?WATCH={"enable":true,"json":true};\n')

    def _gps_disconnected(self, *_args):
        self._has_receiver = False
        self._gps_expiry.stop()
        self._clear_gps()
        self._set_gps_status("GPS service unavailable")

    def _clear_gps(self):
        self._set_gps_status("Waiting for a GPS fix" if self._has_receiver else "No GPS receiver detected")
        if self._position:
            self._position = []
            self.positionChanged.emit()

    def _gps_data(self):
        while self._gps_socket.canReadLine():
            try:
                report = json.loads(bytes(self._gps_socket.readLine()))
            except ValueError:
                continue
            if isinstance(report, dict):
                self._gps_report(report)

    def _gps_report(self, report):
        kind = report.get("class")
        if kind == "DEVICES":
            self._has_receiver = bool(report.get("devices"))
            if not self._has_receiver:
                self._gps_expiry.stop()
                self._clear_gps()
            elif not self._position:
                self._set_gps_status("Waiting for a GPS fix")
        elif kind == "TPV":
            self._has_receiver = True
            mode, lat, lon = report.get("mode"), report.get("lat"), report.get("lon")
            if (mode in (2, 3) and type(lat) in (int, float) and type(lon) in (int, float)
                    and -90 <= lat <= 90 and -180 <= lon <= 180):
                self._position = [lon, lat]
                self._gps_expiry.start()
                self._set_gps_status("GPS position available")
                self.positionChanged.emit()
            elif not self._position:
                self._set_gps_status("Waiting for a GPS fix")

    @pyqtProperty(str, notify=gpsStatusChanged)
    def gpsStatus(self):
        return self._gps_status

    @pyqtProperty("QVariantList", notify=positionChanged)
    def position(self):
        return self._position

    @pyqtProperty(str, notify=attributionChanged)
    def attribution(self):
        if self._provider == "google":
            return self._google.attribution
        return os.environ.get("TELINHA_MAP_ATTRIBUTION", "© OpenStreetMap contributors")

    @pyqtProperty(str, notify=sourceChanged)
    def sourceName(self):
        return "Offline map pack" if self._pack else "Google Maps" if self._provider == "google" else "OpenStreetMap"

    @pyqtProperty(str, notify=sourceChanged)
    def provider(self):
        return self._provider

    @pyqtProperty(bool, constant=True)
    def googleAvailable(self):
        return self._google is not None

    @pyqtSlot(str)
    def selectSource(self, provider):
        if self._pack or provider not in {"osm", "google"}:
            return
        if provider == "google" and not self._google:
            return
        if provider == self._provider:
            return
        self._provider = provider
        self._generation += 1
        self._memory.clear()
        self.sourceChanged.emit()
        self.attributionChanged.emit()

    @pyqtSlot(int, float, float, float, float)
    def updateViewport(self, zoom, north, south, east, west):
        if self._provider == "google":
            self._google.set_viewport(zoom, north, south, east, west)

    @pyqtProperty("QVariantList", constant=True)
    def startPosition(self):
        configured = os.environ.get("TELINHA_MAP_START")
        if configured:
            try:
                lon, lat, zoom = map(float, configured.split(","))
                if all(map(math.isfinite, (lon, lat, zoom))):
                    return [lon, lat, round(zoom)]
            except ValueError:
                pass
        if self._db:
            try:
                row = self._db.execute("SELECT value FROM metadata WHERE name = 'center'").fetchone()
                if row:
                    lon, lat, zoom = map(float, row[0].split(","))
                    if all(map(math.isfinite, (lon, lat, zoom))):
                        return [lon, lat, round(zoom)]
            except (sqlite3.Error, ValueError):
                pass
        return [0, 20, 2]

    @staticmethod
    def _image(data):
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "png"
        elif data.startswith(b"\xff\xd8"):
            mime = "jpeg"
        elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            mime = "webp"
        else:
            return ""
        return f"data:image/{mime};base64," + base64.b64encode(data).decode("ascii")

    @pyqtSlot(int, int, int, result=str)
    def tile(self, z, x, y):
        if not 0 <= z <= 19 or not 0 <= y < 2**z:
            return ""
        x %= 2**z
        key = f"{z}/{x}/{y}"
        if key in self._memory:
            self._memory.move_to_end(key)
            return self._memory[key]
        if self._pack:
            image = self._offline_tile(z, x, y)
            if image:
                self._remember(key, image)
            return image
        generation = self._generation
        if (generation, key) not in self._pending:
            if self._provider == "google":
                url = self._google.tile_url(z, x, y)
                if url is None:
                    return ""
            else:
                url = QUrl(self._template.replace("{z}", str(z)).replace("{x}", str(x)).replace("{y}", str(y)))
            request = QNetworkRequest(url)
            request.setRawHeader(b"User-Agent", b"Telinha/1.0 (Raspberry Pi center display)")
            request.setTransferTimeout(8000)
            network = self.network if self._provider == "google" else self._osm_network
            reply = network.get(request)
            self._pending.add((generation, key))
            reply.finished.connect(lambda: self._download_finished(generation, key, reply))
        return ""

    def _offline_tile(self, z, x, y):
        if self._db is None:
            return ""
        try:
            row = self._db.execute(
                "SELECT tile_data FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?",
                (z, x, 2**z - 1 - y),
            ).fetchone()
            return self._image(row[0]) if row else ""
        except sqlite3.Error:
            return ""

    def _remember(self, key, image):
        self._memory[key] = image
        if len(self._memory) > 64:
            self._memory.popitem(last=False)

    def _download_finished(self, generation, key, reply):
        self._pending.discard((generation, key))
        if generation != self._generation:
            reply.deleteLater()
            return
        if reply.error() == QNetworkReply.NetworkError.NoError:
            data = bytes(reply.readAll())
            if len(data) <= 1024 * 1024:
                image = self._image(data)
                if image:
                    if self._provider != "google":
                        self._remember(key, image)
                    self.tileReady.emit(key, image)
                    reply.deleteLater()
                    return
        self.tileFailed.emit(key)
        reply.deleteLater()
