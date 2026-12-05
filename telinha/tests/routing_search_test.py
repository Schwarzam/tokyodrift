"""Address suggestion requests and route endpoint swapping."""

import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtNetwork import QNetworkReply

from telinha.routing import RouteModel


class FakeTiles(QObject):
    positionChanged = pyqtSignal()
    position = []


class FakeReply(QObject):
    finished = pyqtSignal()

    def __init__(self, label):
        super().__init__()
        self.label = label
        self.aborted = False

    def abort(self):
        self.aborted = True

    def error(self):
        return QNetworkReply.NetworkError.NoError

    def readAll(self):
        return json.dumps({"features": [{
            "geometry": {"coordinates": [-46.63, -23.55]},
            "properties": {"name": self.label},
        }]}).encode()


class FakeNetwork:
    def __init__(self):
        self.replies = []

    def get(self, request):
        reply = FakeReply(request.url().query())
        self.replies.append(reply)
        return reply


class RoutingSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QGuiApplication([])

    def test_latest_autocomplete_result_wins(self):
        route = RouteModel(FakeTiles())
        network = FakeNetwork()
        route._network = network
        route.search("first", -46.6, -23.5)
        old = network.replies[-1]
        route.search("second", -46.6, -23.5)
        latest = network.replies[-1]
        self.assertTrue(old.aborted)
        old.finished.emit()
        self.assertEqual(route.searchResults, [])
        latest.finished.emit()
        self.assertIn("second", route.searchResults[0]["label"])
        route.clearSearch()
        self.assertEqual(route.searchResults, [])

    def test_swap_route_endpoints(self):
        route = RouteModel(FakeTiles())
        route.setPoint("origin", -46.6, -23.5)
        route.setPoint("destination", -43.2, -22.9)
        route.swapPoints()
        self.assertEqual(route.origin, [-43.2, -22.9])
        self.assertEqual(route.destination, [-46.6, -23.5])

    def test_demo_navigation_advances_without_gps(self):
        route = RouteModel(FakeTiles(), simulate_navigation=True)
        route._points = [[0.0, 0.0], [0.001, 0.0]]
        route._distances = [0.0, 111.0]
        route._steps = [("Continue", 0, 1), ("Arrive", 1, 1)]
        route.follow()
        self.assertTrue(route.following)
        self.assertEqual(route.demoPosition, [0.0, 0.0])
        route._advance_demo()
        self.assertGreater(route.demoPosition[0], 0)
        self.assertIn("m ·", route.instruction)
        route.follow()
        self.assertFalse(route.following)
        self.assertEqual(route.demoPosition, [])


if __name__ == "__main__":
    unittest.main()
