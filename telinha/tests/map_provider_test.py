"""Check map source switching without making Google API requests."""

import os
import sys
import unittest
import json
from time import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")

from PyQt6.QtCore import QByteArray, QBuffer, QIODevice, QPointF, QObject, Qt, pyqtSignal
from PyQt6.QtGui import QGuiApplication, QImage
from PyQt6.QtQuick import QQuickView
from PyQt6.QtTest import QTest
from PyQt6.QtNetwork import QNetworkReply

from telinha import maps
from telinha.google_tiles import GoogleTiles
from telinha.main import create_view
from telinha.telemetry import TelemetryModel
from telinha.telemetry_sources import SimulatedSpeeduino


class FakeGoogleTiles(QObject):
    ready = pyqtSignal()
    attributionChanged = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, network, key, parent=None):
        super().__init__(parent)
        self.attribution = "Google Maps · Map data ©2026"
        self.viewport = None

    def set_viewport(self, *bounds):
        self.viewport = bounds

    def tile_url(self, *coordinates):
        return None


class FakeReply(QObject):
    finished = pyqtSignal()

    def __init__(self, data):
        super().__init__()
        self.data = json.dumps(data).encode()

    def error(self):
        return QNetworkReply.NetworkError.NoError

    def readAll(self):
        return self.data


class FakeNetwork:
    def __init__(self):
        self.session = FakeReply({"session": "example-session", "expiry": str(int(time()) + 3600)})
        self.viewport = FakeReply({"copyright": "Map data ©2026"})

    def post(self, request, body):
        return self.session

    def get(self, request):
        return self.viewport


class MapProviderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QGuiApplication([])

    def test_google_session_waits_for_viewport_attribution(self):
        network = FakeNetwork()
        google = GoogleTiles(network, "test-key")
        ready = []
        google.ready.connect(lambda: ready.append(True))
        self.assertIsNone(google.tile_url(2, 1, 1))
        google.set_viewport(2, 30, 10, 20, -20)
        network.session.finished.emit()
        self.assertFalse(ready)
        network.viewport.finished.emit()
        self.assertTrue(ready)
        self.assertEqual(google.attribution, "Google Maps · Map data ©2026")
        self.assertIn("/v1/2dtiles/2/1/1", google.tile_url(2, 1, 1).toString())

    def test_google_and_openstreetmap_switch(self):
        with patch.dict(os.environ, {"TELINHA_GOOGLE_MAPS_KEY": "test-key", "TELINHA_GPSD": "0",
                                  "TELINHA_MAP_PACK": "",
                                  "TELINHA_MAP_ATTRIBUTION": "© OpenStreetMap contributors"}):
            with patch.object(maps, "GoogleTiles", FakeGoogleTiles):
                tiles = maps.MapTiles()
                self.assertTrue(tiles.googleAvailable)
                self.assertIsNone(tiles.network.cache())
                self.assertIsNotNone(tiles._osm_network.cache())
                self.assertEqual(tiles.provider, "google")
                self.assertIn("Map data", tiles.attribution)
                tiles.updateViewport(10, 1.0, -1.0, 2.0, -2.0)
                self.assertEqual(tiles._google.viewport, (10, 1.0, -1.0, 2.0, -2.0))
                tiles.selectSource("osm")
                self.assertEqual(tiles.sourceName, "OpenStreetMap")
                self.assertEqual(tiles.attribution, "© OpenStreetMap contributors")
                tiles.selectSource("google")
                self.assertEqual(tiles.sourceName, "Google Maps")
                errors = []
                tiles.sourceError.connect(errors.append)
                tiles._google_error("bad key")
                self.assertEqual(tiles.provider, "osm")
                self.assertIn("OpenStreetMap", errors[-1])

    def test_map_reuses_visible_tiles_and_keeps_previous_zoom_until_ready(self):
        image = QImage(256, 256, QImage.Format.Format_RGB32)
        image.fill(0xff438364)
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        self.assertTrue(image.save(buffer, "PNG"))
        tile_source = maps.MapTiles._image(bytes(data))

        def walk(item):
            yield item
            for child in item.childItems():
                yield from walk(child)

        with patch.dict(os.environ, {"TELINHA_GPSD": "0", "TELINHA_MAP_PACK": "/nonexistent.mbtiles",
                                    "TELINHA_MAP_START": "0,20,4"}):
            with patch.object(maps.MapTiles, "_offline_tile",
                              side_effect=lambda z, x, y: tile_source if z == 4 else ""):
                view = create_view(TelemetryModel(SimulatedSpeeduino()))
                self.assertEqual(view.status(), QQuickView.Status.Ready)
                view.resize(1024, 600)
                view.show()
                view.rootObject().setProperty("page", 3)
                QTest.qWait(300)
                root = view.rootObject()
                street = next(item for item in walk(root) if item.objectName() == "streetMap")

                def tiles():
                    return {item.property("key"): item for item in walk(street)
                            if item.objectName() == "streetTile"}

                before = tiles()
                self.assertTrue(before)
                self.assertTrue(all(item.property("tileReady") for item in before.values()))
                street.setProperty("centerX", street.property("centerX") + 0.04)
                QTest.qWait(250)
                panned = tiles()
                shared = before.keys() & panned.keys()
                self.assertTrue(shared)
                self.assertTrue(all(before[key] is panned[key] for key in shared))
                street.setProperty("zoom", 5)
                QTest.qWait(260)
                zooming = tiles()
                self.assertTrue(any(key.startswith("4/") and item.property("tileReady")
                                    for key, item in zooming.items()))
                current = [key for key in zooming if key.startswith("5/")]
                self.assertTrue(current)
                backend = view.rootContext().contextProperty("mapTiles")
                for key in current:
                    backend.tileReady.emit(key, tile_source)
                QTest.qWait(250)
                self.assertEqual(set(tiles()), set(current))
                view.close()

    def test_map_tab_switches_sources(self):
        with patch.dict(os.environ, {"TELINHA_GOOGLE_MAPS_KEY": "test-key", "TELINHA_GPSD": "0",
                                  "TELINHA_MAP_PACK": "",
                                  "TELINHA_TILE_URL": "file:///nonexistent/{z}/{x}/{y}.png"}):
            with patch.object(maps, "GoogleTiles", FakeGoogleTiles):
                view = create_view(TelemetryModel(SimulatedSpeeduino()))
                self.assertEqual(view.status(), QQuickView.Status.Ready)
                view.resize(1024, 600)
                view.show()
                QTest.qWait(80)

                def find(name):
                    def walk(item):
                        yield item
                        for child in item.childItems():
                            yield from walk(child)
                    return next(item for item in walk(view.rootObject()) if item.objectName() == name)

                tab = find("tab3")
                point = tab.mapToScene(QPointF(tab.width() / 2, tab.height() / 2)).toPoint()
                QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=point)
                QTest.qWait(80)
                button = find("mapSourceToggle")
                self.assertTrue(button.isVisible())
                point = button.mapToScene(QPointF(button.width() / 2, button.height() / 2)).toPoint()
                QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=point)
                self.assertEqual(view.rootContext().contextProperty("mapTiles").provider, "osm")
                view.close()


if __name__ == "__main__":
    unittest.main()
