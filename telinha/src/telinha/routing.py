"""On-demand driving routes and visual maneuver progress."""
import json
import math
import os
from bisect import bisect_left, bisect_right

from PyQt6.QtCore import QObject, QTimer, QUrl, QUrlQuery, pyqtProperty, pyqtSignal, pyqtSlot
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest


def decode_shape(encoded):
    points = []
    lat = lon = offset = 0

    def delta():
        nonlocal offset
        value = shift = 0
        while offset < len(encoded) and shift <= 30:
            digit = ord(encoded[offset]) - 63
            offset += 1
            if not 0 <= digit <= 63:
                break
            value |= (digit & 31) << shift
            if digit < 32:
                return ~(value >> 1) if value & 1 else value >> 1
            shift += 5
        raise ValueError("Invalid route polyline")

    while offset < len(encoded):
        lat += delta()
        lon += delta()
        points.append([lon / 1e6, lat / 1e6])
    if len(points) < 2:
        raise ValueError("No route shape")
    return points


def displacement(origin, point):
    east = ((point[0] - origin[0] + 180) % 360 - 180) * math.cos(math.radians(origin[1]))
    return east * 111195, (point[1] - origin[1]) * 111195


class RouteModel(QObject):
    changed = pyqtSignal()
    routeReady = pyqtSignal()
    progressChanged = pyqtSignal()
    searchChanged = pyqtSignal()

    def __init__(self, tiles, parent=None, simulate_navigation=False):
        super().__init__(parent)
        self._tiles = tiles
        self._tiles.positionChanged.connect(self._update_progress)
        self.changed.connect(self.progressChanged)
        self._network = QNetworkAccessManager(self)
        self._reply = None
        self._origin = []
        self._destination = []
        self._points = []
        self._steps = []
        self._distances = []
        self._progress = None
        self._off_route = False
        self._following = False
        self._simulate_navigation = simulate_navigation
        self._demo_position = []
        self._demo_timer = QTimer(self, interval=1000)
        self._demo_timer.timeout.connect(self._advance_demo)
        self._step = 0
        self._status = ""
        self._summary = ""
        self._search_reply = None
        self._search_results = []
        self._search_status = ""

    @pyqtProperty("QVariantList", notify=changed)
    def origin(self):
        return self._origin

    @pyqtProperty("QVariantList", notify=changed)
    def destination(self):
        return self._destination

    @pyqtProperty("QVariantList", notify=changed)
    def points(self):
        return self._points

    @pyqtProperty(str, notify=changed)
    def status(self):
        return self._status

    @pyqtProperty(str, notify=changed)
    def summary(self):
        return self._summary

    @pyqtProperty(bool, notify=progressChanged)
    def following(self):
        return self._following

    @pyqtProperty(bool, constant=True)
    def demoAvailable(self):
        return self._simulate_navigation

    @pyqtProperty("QVariantList", notify=progressChanged)
    def demoPosition(self):
        return self._demo_position

    @pyqtProperty(bool, notify=changed)
    def busy(self):
        return self._reply is not None

    @pyqtProperty(bool, notify=progressChanged)
    def canRoute(self):
        return bool(self._destination and (self._origin or self._tiles.position))

    @pyqtProperty(str, notify=changed)
    def instruction(self):
        if not self._steps:
            return ""
        instruction, start, _ = self._steps[self._step]
        if self._following:
            if not (self._tiles.position or self._demo_position):
                return "Aguardando sinal do GPS"
            if self._off_route:
                return "Fora da rota · toque em Calcular para atualizar"
            if self._progress is not None:
                if self._distances[-1] - self._progress <= 15:
                    return "Você chegou ao destino"
                remaining = self._distances[start] - self._progress
                return f"{max(0, round(remaining))} m · {instruction}"
        return instruction

    @pyqtProperty(str, notify=changed)
    def stepLabel(self):
        return f"{self._step + 1}/{len(self._steps)}" if self._steps else ""

    @pyqtProperty("QVariantList", notify=searchChanged)
    def searchResults(self):
        return self._search_results

    @pyqtProperty(str, notify=searchChanged)
    def searchStatus(self):
        return self._search_status

    @pyqtProperty(bool, notify=searchChanged)
    def searching(self):
        return self._search_reply is not None

    @pyqtSlot(str, float, float)
    def search(self, text, lon, lat):
        text = text.strip()
        if len(text) < 3:
            self.clearSearch()
            return
        self._search_request(text, lon, lat)

    @pyqtSlot()
    def clearSearch(self):
        if self._search_reply is not None:
            reply, self._search_reply = self._search_reply, None
            reply.abort()
            reply.deleteLater()
        self._search_results = []
        self._search_status = ""
        self.searchChanged.emit()

    def _search_request(self, text, lon, lat):
        if self._search_reply is not None:
            reply, self._search_reply = self._search_reply, None
            reply.abort()
            reply.deleteLater()
        url = QUrl(os.environ.get("TELINHA_SEARCH_URL", "https://photon.komoot.io/api/"))
        query = QUrlQuery(url)
        query.addQueryItem("q", text)
        query.addQueryItem("limit", "5")
        if -180 <= lon <= 180 and -85 <= lat <= 85:
            query.addQueryItem("lon", str(lon))
            query.addQueryItem("lat", str(lat))
        url.setQuery(query)
        request = QNetworkRequest(url)
        request.setRawHeader(b"User-Agent", b"Telinha/1.0 (Raspberry Pi center display)")
        request.setTransferTimeout(10000)
        self._search_results = []
        self._search_status = "Buscando endereço…"
        reply = self._network.get(request)
        self._search_reply = reply
        reply.finished.connect(lambda: self._search_finished(reply))
        self.searchChanged.emit()

    def _search_finished(self, reply):
        if reply is not self._search_reply:
            reply.deleteLater()
            return
        self._search_reply = None
        self._search_status = "Busca indisponível. Confira a internet e tente novamente."
        if reply.error() == QNetworkReply.NetworkError.NoError:
            try:
                data = json.loads(bytes(reply.readAll()))
                results = []
                for feature in data["features"][:5]:
                    lon, lat = feature["geometry"]["coordinates"]
                    props = feature["properties"]
                    if not (-180 <= lon <= 180 and -85 <= lat <= 85):
                        continue
                    street = " ".join(filter(None, (props.get("street"), props.get("housenumber"))))
                    labels = dict.fromkeys(filter(None, (props.get("name"), street,
                                                        props.get("city"), props.get("state"),
                                                        props.get("country"))))
                    if labels:
                        results.append({"lon": lon, "lat": lat, "label": ", ".join(labels)})
                self._search_results = results
                self._search_status = "Escolha um resultado" if results else "Nenhum endereço encontrado."
            except (KeyError, ValueError, TypeError):
                pass
        reply.deleteLater()
        self.searchChanged.emit()

    def _clear_route(self):
        if self._reply is not None:
            reply, self._reply = self._reply, None
            reply.abort()
        self._points = []
        self._steps = []
        self._distances = []
        self._step = 0
        self._progress = None
        self._off_route = False
        self._following = False
        self._demo_timer.stop()
        self._demo_position = []
        self._summary = ""
        self._status = ""

    @pyqtSlot()
    def clear(self):
        self._clear_route()
        self._origin = []
        self._destination = []
        self.changed.emit()

    @pyqtSlot(str, float, float)
    def setPoint(self, name, lon, lat):
        if name not in {"origin", "destination"} or not (-180 <= lon <= 180 and -85 <= lat <= 85):
            return
        self._clear_route()
        if name == "origin":
            self._origin = [lon, lat]
        else:
            self._destination = [lon, lat]
        self.changed.emit()

    @pyqtSlot()
    def swapPoints(self):
        if len(self._origin) != 2 or len(self._destination) != 2:
            return
        self._clear_route()
        self._origin, self._destination = self._destination, self._origin
        self.changed.emit()

    @pyqtSlot()
    def useGpsOrigin(self):
        self._clear_route()
        self._origin = []
        self.changed.emit()

    @pyqtSlot()
    def example(self):
        if self.busy:
            return
        self.setPoint("origin", -46.6559, -23.5614)
        self.setPoint("destination", -46.6351, -23.5504)
        self.calculate()

    @pyqtSlot()
    def calculate(self):
        if self.busy or not self.canRoute:
            return

        self._clear_route()
        origin = self._origin or self._tiles.position
        payload = {
            "locations": [{"lon": lon, "lat": lat} for lon, lat in (origin, self._destination)],
            "costing": "auto", "units": "kilometers", "language": "pt-BR"
        }
        url = QUrl(os.environ.get("TELINHA_ROUTING_URL", "https://valhalla1.openstreetmap.de/route"))
        query = QUrlQuery(url)
        query.addQueryItem("json", json.dumps(payload, separators=(",", ":")))
        url.setQuery(query)
        request = QNetworkRequest(url)
        request.setRawHeader(b"User-Agent", b"Telinha/1.0 (Raspberry Pi center display)")
        request.setRawHeader(b"X-Client-Id", b"telinha-raspberry-pi")
        request.setTransferTimeout(12000)
        self._status = "Calculando rota…"
        reply = self._network.get(request)
        self._reply = reply
        reply.finished.connect(lambda: self._finished(reply))
        self.changed.emit()

    def _finished(self, reply):
        if reply != self._reply:
            reply.deleteLater()
            return
        self._reply = None
        data = bytes(reply.readAll())
        result = reply.error()
        reply.deleteLater()
        self._status = "Não foi possível calcular. Confira a internet e os pontos escolhidos."
        if result == QNetworkReply.NetworkError.NoError:
            try:
                self._apply_trip(json.loads(data)["trip"])
                self._status = ""
                self.routeReady.emit()
            except (KeyError, ValueError, TypeError, IndexError, OverflowError):
                self._clear_route()
                self._status = "O servidor não retornou uma rota válida."
        self.changed.emit()

    def _apply_trip(self, trip):
        leg, = trip["legs"]
        points = decode_shape(leg["shape"])
        steps = [(item["instruction"], item["begin_shape_index"], item["end_shape_index"])
                 for item in leg["maneuvers"]]
        if not steps or any(not 0 <= start <= end < len(points) for _, start, end in steps):
            raise ValueError("Invalid maneuver")
        distances = [0.0]
        for start, end in zip(points, points[1:]):
            distances.append(distances[-1] + math.hypot(*displacement(start, end)))
        summary = trip["summary"]
        self._summary = f"{summary['length']:.1f} km · {max(1, round(summary['time'] / 60))} min"
        self._points, self._steps, self._distances = points, steps, distances

    @pyqtSlot(int)
    def browse(self, offset):
        if self._steps:
            self._following = False
            self._demo_timer.stop()
            self._demo_position = []
            self._step = min(len(self._steps) - 1, max(0, self._step + offset))
            self.progressChanged.emit()

    @pyqtSlot()
    def follow(self):
        if self._points:
            self._following = not self._following
            self._progress = None
            if self._following and not self._tiles.position and self._simulate_navigation:
                self._progress = 0.0
                self._off_route = False
                self._step = 0
                self._demo_position = self._points[0]
                self._demo_timer.start()
                self.changed.emit()
            else:
                self._demo_timer.stop()
                self._demo_position = []
                self._update_progress()

    def _advance_demo(self):
        if not self._following or not self._points:
            self._demo_timer.stop()
            return
        self._progress = min(self._distances[-1], (self._progress or 0) + 25)
        end = bisect_right(self._distances, self._progress)
        index = min(len(self._points) - 2, max(0, end - 1))
        span = self._distances[index + 1] - self._distances[index]
        fraction = min(1, max(0, (self._progress - self._distances[index]) / span)) if span else 0
        start, finish = self._points[index:index + 2]
        self._demo_position = [start[0] + (finish[0] - start[0]) * fraction,
                               start[1] + (finish[1] - start[1]) * fraction]
        self._step = next((i for i, (_, start_index, _) in enumerate(self._steps)
                           if self._distances[start_index] > self._progress + 15), len(self._steps) - 1)
        if self._progress >= self._distances[-1]:
            self._demo_timer.stop()
        self.changed.emit()

    def _update_progress(self):
        position = self._tiles.position
        if self._following and position and self._points:
            self._demo_timer.stop()
            self._demo_position = []
            self._match_position(position)
        self.progressChanged.emit()

    def _match_position(self, position):
        start = 0
        end = len(self._points) - 1
        if self._progress is not None:
            start = max(0, bisect_left(self._distances, self._progress - 20) - 1)
            end = min(end, bisect_right(self._distances, self._progress + 350))

        best_distance = math.inf
        progress = self._progress or 0
        for i in range(start, end):
            ax, ay = displacement(position, self._points[i])
            bx, by = displacement(position, self._points[i + 1])
            dx, dy = bx - ax, by - ay
            squared = dx*dx + dy*dy
            t = min(1, max(0, -(ax*dx + ay*dy) / squared)) if squared else 0
            distance = math.hypot(ax + t*dx, ay + t*dy)
            if distance < best_distance:
                best_distance = distance
                progress = self._distances[i] + t * (self._distances[i + 1] - self._distances[i])

        self._off_route = best_distance > 65
        if not self._off_route:
            self._progress = max(progress, self._progress or 0)
            self._step = next((i for i, (_, start, _) in enumerate(self._steps)
                               if self._distances[start] > self._progress + 15), len(self._steps) - 1)
