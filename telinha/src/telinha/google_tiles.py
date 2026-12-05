"""Optional online Google Map Tiles session and viewport attribution."""

import json
from time import time
from urllib.parse import urlencode

from PyQt6.QtCore import QObject, QTimer, QUrl, pyqtSignal
from PyQt6.QtNetwork import QNetworkReply, QNetworkRequest


class GoogleTiles(QObject):
    ready = pyqtSignal()
    attributionChanged = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, network, key, parent=None):
        super().__init__(parent)
        self._network = network
        self._key = key
        self._session = ""
        self._expiry = 0
        self._opening = False
        self._attribution = "Google Maps"
        self._ready_once = False
        self._viewport = None
        self._viewport_timer = QTimer(self, singleShot=True, interval=350)
        self._viewport_timer.timeout.connect(self._request_viewport)

    @property
    def attribution(self):
        return self._attribution

    def _url(self, path, **params):
        return QUrl("https://tile.googleapis.com/" + path + "?" + urlencode(params))

    def _open_session(self):
        if self._opening:
            return
        self._opening = True
        self._ready_once = False
        request = QNetworkRequest(self._url("v1/createSession", key=self._key))
        request.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
        request.setTransferTimeout(8000)
        body = json.dumps({"mapType": "roadmap", "language": "pt-BR", "region": "BR"}).encode()
        reply = self._network.post(request, body)
        reply.finished.connect(lambda: self._session_finished(reply))

    def _session_finished(self, reply):
        self._opening = False
        success = False
        try:
            if reply.error() == QNetworkReply.NetworkError.NoError:
                data = json.loads(bytes(reply.readAll()))
                self._session = str(data["session"])
                self._expiry = int(data["expiry"])
                success = True
                if self._viewport:
                    self._request_viewport()
        except (ValueError, KeyError, TypeError):
            pass
        if not success:
            self.error.emit("Google Maps unavailable. Check the API key, billing, and connection.")
        reply.deleteLater()

    def tile_url(self, z, x, y):
        if not self._session or self._expiry <= time() + 30:
            self._open_session()
            return None
        if not self._ready_once:
            return None
        return self._url(f"v1/2dtiles/{z}/{x}/{y}", session=self._session, key=self._key)

    def set_viewport(self, zoom, north, south, east, west):
        self._viewport = (zoom, north, south, east, west)
        if self._session and self._expiry > time() + 30:
            self._viewport_timer.start()
        else:
            self._open_session()

    def _request_viewport(self):
        if not self._session or not self._viewport:
            return
        viewport = self._viewport
        zoom, north, south, east, west = viewport
        request = QNetworkRequest(self._url(
            "tile/v1/viewport", session=self._session, key=self._key,
            zoom=zoom, north=north, south=south, east=east, west=west
        ))
        request.setTransferTimeout(8000)
        reply = self._network.get(request)
        reply.finished.connect(lambda: self._viewport_finished(reply, viewport))

    def _viewport_finished(self, reply, viewport):
        success = False
        try:
            if viewport == self._viewport and reply.error() == QNetworkReply.NetworkError.NoError:
                copyright_text = json.loads(bytes(reply.readAll())).get("copyright", "")
                if copyright_text:
                    success = True
                    value = "Google Maps · " + copyright_text
                    if value != self._attribution:
                        self._attribution = value
                        self.attributionChanged.emit()
                    if not self._ready_once:
                        self._ready_once = True
                        self.ready.emit()
        except (ValueError, TypeError):
            pass
        if viewport == self._viewport and not success:
            self.error.emit("Google Maps attribution unavailable. Try reloading the map.")
        reply.deleteLater()
