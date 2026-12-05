import os
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PyQt6.QtCore import QPointF, Qt, QTimer, QObject, pyqtSignal
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtNetwork import QNetworkReply
from PyQt6.QtQuick import QQuickView
from PyQt6.QtTest import QTest

from telinha.main import create_view
from telinha.telemetry import TelemetryModel
from telinha.telemetry_sources import SimulatedSpeeduino


def visual_items(item):
    yield item
    for child in item.childItems():
        yield from visual_items(child)


def click_item(view, root, name, x_fraction=0.5, y_fraction=0.5):
    item = next(item for item in visual_items(root) if item.objectName() == name)
    point = item.mapToScene(QPointF(item.width() * x_fraction,
                                    item.height() * y_fraction)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=point)
    QTest.qWait(60)


def encoded_route(points):
    result = []
    lat = lon = 0
    for next_lon, next_lat in points:
        next_lat, next_lon = round(next_lat * 1e6), round(next_lon * 1e6)
        for delta in (next_lat - lat, next_lon - lon):
            value = ~(delta << 1) if delta < 0 else delta << 1
            while value >= 32:
                result.append(chr(63 + (32 | (value & 31))))
                value >>= 5
            result.append(chr(63 + value))
        lat, lon = next_lat, next_lon
    return "".join(result)


class FakeRouteReply(QObject):
    finished = pyqtSignal()

    def __init__(self, trip):
        super().__init__()
        self.trip = trip

    def error(self):
        return QNetworkReply.NetworkError.NoError

    def readAll(self):
        return json.dumps({"trip": self.trip}).encode()

    def abort(self):
        pass


class FakeRouteNetwork:
    def __init__(self, trip):
        self.trip = trip
        self.reply = None

    def get(self, _request):
        self.reply = FakeRouteReply(self.trip)
        return self.reply


def main():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    os.environ["TELINHA_GPSD"] = "1"
    os.environ["TELINHA_THEME"] = "dark"
    app = QGuiApplication([])
    model = TelemetryModel(SimulatedSpeeduino())
    view = create_view(model)
    assert view.status() == QQuickView.Status.Ready, view.errors()
    tiles = view.rootContext().contextProperty("mapTiles")
    tiles._gps_retry.stop()
    tiles._gps_socket.abort()
    if not os.environ.get("TELINHA_MAP_PACK"):
        tiles._pack = "offline-smoke-test"
    routing = view.rootContext().contextProperty("routing")
    wifi = view.rootContext().contextProperty("wifi")
    searches = []

    def fake_search(text, lon, lat):
        searches.append(text)
        routing._search_results = ([{"label": "Rio de Janeiro", "lon": -43.209, "lat": -22.903}]
                                   if text == "rio" else
                                   [{"label": "Praça da Sé", "lon": -46.634, "lat": -23.551}])
        routing.searchChanged.emit()

    routing._search_request = fake_search
    requests = []

    def fake_wifi_request(action, status, payload=b""):
        if action == "scan":
            wifi._networks = [{"ssid": "Test hotspot", "mode": "wpa-psk", "strength": 100,
                               "radio": "/test/radio", "path": "/test/ap", "active": False}]
            wifi.changed.emit()
        else:
            requests.append(payload)

    wifi._run = fake_wifi_request
    view.show()

    for width, height in [(1280, 400), (1024, 600)]:
        view.resize(width, height)
        QTest.qWait(150)
        root = view.rootObject()
        assert (root.width(), root.height()) == (width, height)
        frame = view.grabWindow()
        assert not frame.isNull()
        assert frame.pixelColor(0, 0).name() == "#080d14"
        assert len({frame.pixelColor(x, height // 2).name()
                    for x in range(0, width, 8)}) > 2

        button = next(item for item in visual_items(root)
                      if item.objectName() == "simulationButton")
        point = button.mapToScene(QPointF(button.width() / 2, button.height() / 2)).toPoint()

        rpm_text = next(item for item in visual_items(root)
                        if item.objectName() == "rpmValue")
        initial_rpm = model.rpm
        QTest.qWait(250)
        assert model.rpm != initial_rpm
        assert rpm_text.property("text") == str(model.rpm)
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=point)
        assert model.paused
        frozen_rpm = model.rpm
        QTest.qWait(250)
        assert model.rpm == frozen_rpm
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=point)
        assert not model.paused
        QTest.qWait(250)
        assert model.rpm != frozen_rpm

        for page in (1, 2, 3, 4, 0):
            tab = next(item for item in visual_items(root)
                       if item.objectName() == f"tab{page}")
            assert tab.property("caption") == ""
            target = tab.mapToScene(QPointF(tab.width() / 2, tab.height() / 2)).toPoint()
            QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=target)
            QTest.qWait(50)
            assert root.property("page") == page
            if page == 4:
                for name in ("wifiNetwork0", "wifiKeyq"):
                    QTest.qWait(80)
                    item = next(item for item in visual_items(root) if item.objectName() == name)
                    target = item.mapToScene(QPointF(item.width() / 2, item.height() / 2)).toPoint()
                    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=target)
                field = next(item for item in visual_items(root)
                             if item.objectName() == "wifiPassword")
                assert field.property("text") == "q"
                assert field.property("displayText") != "q"
                join = next(item for item in visual_items(root)
                            if item.objectName() == "wifiConnect")
                target = join.mapToScene(QPointF(join.width() / 2, join.height() / 2)).toPoint()
                QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=target)
                assert json.loads(requests[-1])["password"] == "q"
                assert not field.property("text")
            if page == 3 and os.environ.get("TELINHA_MAP_PACK"):
                tiles = [item for item in visual_items(root)
                         if item.objectName() == "streetTile"]
                assert tiles
                QTest.qWait(200)
                assert any(item.property("tileReady") for item in tiles)
            if page == 3:
                street = next(item for item in visual_items(root) if item.objectName() == "streetMap")
                previous_x = street.property("centerX")
                first = street.mapToScene(QPointF(280, 100)).toPoint()
                middle = street.mapToScene(QPointF(340, 100)).toPoint()
                last = street.mapToScene(QPointF(460, 120)).toPoint()
                QTest.mousePress(view, Qt.MouseButton.LeftButton, pos=first)
                QTest.mouseMove(view, middle, delay=40)
                QTest.mouseMove(view, last, delay=40)
                QTest.mouseRelease(view, Qt.MouseButton.LeftButton, pos=last)
                QTest.qWait(80)
                assert street.property("centerX") < previous_x

                click_item(view, root, "openAddressSearch")
                for key in "sao":
                    click_item(view, root, "addressKey" + key)
                click_item(view, root, "addressKeyBackspace")
                address = next(item for item in visual_items(root)
                               if item.objectName() == "addressInput")
                assert address.property("text") == "sa"
                click_item(view, root, "addressKeyo")
                QTest.qWait(750)
                assert searches[-1] == "sao"
                click_item(view, root, "addressResult0")
                assert routing.destination == [-46.634, -23.551]
                assert street.property("zoom") == 15
                assert any(item.objectName() == "originInput" for item in visual_items(root))
                for key in "rio":
                    click_item(view, root, "addressKey" + key)
                QTest.qWait(750)
                assert searches[-1] == "rio"
                click_item(view, root, "addressResult0")
                assert routing.origin == [-43.209, -22.903]
                click_item(view, root, "swapRoute")
                assert routing.origin == [-46.634, -23.551]
                assert routing.destination == [-43.209, -22.903]
                click_item(view, root, "swapRoute")
                assert routing.destination == [-46.634, -23.551]
                points = [[-46.6559, -23.5614], [-46.6500, -23.5614],
                          [-46.6500, -23.5580]]
                trip = {
                    "summary": {"length": 1, "time": 120},
                    "legs": [{"shape": encoded_route(points), "maneuvers": [
                        {"instruction": "Siga em frente", "begin_shape_index": 0, "end_shape_index": 1},
                        {"instruction": "Vire à esquerda", "begin_shape_index": 1, "end_shape_index": 2},
                        {"instruction": "Destino", "begin_shape_index": 2, "end_shape_index": 2},
                    ]}],
                }
                fake_routes = FakeRouteNetwork(trip)
                routing._network = fake_routes
                preview = next(item for item in visual_items(root)
                               if item.objectName() == "previewRoute")
                assert preview.isEnabled()
                click_item(view, root, "previewRoute")
                assert routing.busy
                fake_routes.reply.finished.emit()
                assert routing.points and not routing.following
                tiles._gps_report({"class": "TPV", "mode": 3,
                                   "lat": -23.5614, "lon": -46.6549})
                click_item(view, root, "openAddressSearch")
                navigate = next(item for item in visual_items(root)
                                if item.objectName() == "navigateRoute")
                assert navigate.isEnabled()
                click_item(view, root, "navigateRoute")
                assert routing.following
                routing.clear()
                click_item(view, root, "pickOrigin")
                click_item(view, root, "streetMap", 0.35, 0.4)
                click_item(view, root, "pickDestination")
                click_item(view, root, "streetMap", 0.65, 0.6)
                assert routing.canRoute
                assert routing.origin != routing.destination

                routing._apply_trip(trip)
                routing.routeReady.emit()
                routing.changed.emit()
                QTest.qWait(150)
                guide = next(item for item in visual_items(root)
                             if item.objectName() == "guidanceCard")
                assert guide.isVisible()
                instruction = next(item for item in visual_items(root)
                                   if item.objectName() == "nextManeuver")
                assert instruction.property("text") == "Siga em frente"
                frame = view.grabWindow()
                assert any(frame.pixelColor(x, y).name() == "#56bdff"
                           for y in range(height // 3, height, 2)
                           for x in range(width // 6, width * 2 // 3, 2))
                tiles._gps_report({"class": "TPV", "mode": 3, "lat": -23.5614, "lon": -46.6549})
                routing.follow()
                assert "Vire à esquerda" in routing.instruction
                routing.clear()
                click_item(view, root, "toggleRouting")

                tiles._gps_report({"class": "DEVICES", "devices": []})
                locate = next(item for item in visual_items(root) if item.objectName() == "locateMe")
                target = locate.mapToScene(QPointF(locate.width() / 2, locate.height() / 2)).toPoint()
                QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=target)
                label = next(item for item in visual_items(root) if item.objectName() == "mapStatus")
                assert label.property("text") == "No GPS receiver detected"
                tiles._gps_report({"class": "DEVICES", "devices": [{"path": "/dev/test"}]})
                assert label.property("text") == "Waiting for a GPS fix"
                tiles._gps_report({"class": "TPV", "mode": 3, "lat": 51.5, "lon": -0.1})
                QTest.qWait(80)
                street = next(item for item in visual_items(root) if item.objectName() == "streetMap")
                assert street.property("zoom") == 15
                assert label.property("text") == "GPS position available"
                tiles._clear_gps()
                assert label.property("text") == "Waiting for a GPS fix"
            if page == 3 and os.environ.get("TELINHA_GPX"):
                toggle = next(item for item in visual_items(root)
                              if item.objectName() == "routeToggle")
                point = toggle.mapToScene(QPointF(toggle.width() / 2, toggle.height() / 2)).toPoint()
                QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=point)
                QTest.qWait(100)
                route = next(item for item in visual_items(root)
                             if item.objectName() == "routeCanvas")
                assert route.isVisible()
                frame = view.grabWindow()
                top = int(route.mapToScene(QPointF()).y())
                assert any(frame.pixelColor(x, y).name() == "#59ded0"
                           for y in range(top, height, 2)
                           for x in range(0, width, 2))

    QTimer.singleShot(0, lambda: QTest.keyClick(view, Qt.Key.Key_Escape))
    QTimer.singleShot(1000, lambda: app.exit(1))
    assert app.exec() == 0, "Escape did not exit the dashboard"
    print("Center-screen rendering, navigation, telemetry controls, and Escape passed.")


if __name__ == "__main__":
    main()
