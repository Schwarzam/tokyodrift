"""Render both PC simulator screens and check shared telemetry."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtQuick import QQuickView
from PyQt6.QtTest import QTest

from telinha.main import create_view
from telinha.telemetry import TelemetryModel
from telinha.telemetry_sources import SimulatedSpeeduino


def items(root):
    yield root
    for child in root.childItems():
        yield from items(child)


def named(root, name):
    return next(item for item in items(root) if item.objectName() == name)


def main():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    os.environ["TELINHA_GPSD"] = "0"
    os.environ["TELINHA_THEME"] = "dark"
    app = QGuiApplication([])
    model = TelemetryModel(SimulatedSpeeduino())
    view = create_view(model, "Simulator.qml")
    assert view.status() == QQuickView.Status.Ready, view.errors()
    view.resize(1500, 900)
    view.show()
    QTest.qWait(200)

    root = view.rootObject()
    dash = named(root, "dashScreen")
    center = named(root, "centerScreen")
    assert (dash.width(), dash.height()) == (1200, 400)
    assert (center.width(), center.height()) == (1024, 600)
    dash_speed = named(root, "dashSpeedValue")
    center_speed = named(root, "speedValue")
    assert abs(int(dash_speed.property("text")) - model.speed) < 20
    assert not view.grabWindow().isNull()
    if os.environ.get("TELINHA_SCREENSHOT"):
        assert view.grabWindow().save(os.environ["TELINHA_SCREENSHOT"])

    phone = view.rootContext().contextProperty("phone")
    assert phone.simulated
    phone.scan()
    assert phone.pairing and len(phone.devices) == 1
    address = phone.devices[0]["address"]
    phone.pairDevice(address)
    assert phone.confirmation == "482731"
    phone.confirm(True)
    assert not phone.pairing and not phone.confirmation
    phone.connectDevice(address)
    assert phone.devices[0]["connected"]
    phone.refreshMedia()
    assert phone.trackTitle == "Night Drive"
    phone.media("Next")
    assert phone.trackTitle == "City Lights" and phone.playbackStatus == "playing"
    phone.media("Pause")
    assert phone.playbackStatus == "paused"
    phone.refresh()
    assert phone.devices[0]["connected"]

    spotify_tab = named(root, "tab1")
    spotify_point = spotify_tab.mapToScene(QPointF(spotify_tab.width() / 2,
                                                  spotify_tab.height() / 2)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=spotify_point)
    assert center.property("page") == 1
    assert any(item.property("text") == "City Lights" for item in items(center))
    dash_tab = named(root, "tab0")
    dash_point = dash_tab.mapToScene(QPointF(dash_tab.width() / 2,
                                            dash_tab.height() / 2)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=dash_point)
    center_speed = named(root, "speedValue")

    routing = view.rootContext().contextProperty("routing")
    routing.setPoint("origin", -46.6559, -23.5614)
    routing.setPoint("destination", -46.6500, -23.5614)
    routing._points = [[-46.6559, -23.5614], [-46.6500, -23.5614]]
    routing._distances = [0.0, 600.0]
    routing._steps = [("Continue", 0, 1), ("Arrive", 1, 1)]
    routing.changed.emit()
    map_tab = named(root, "tab3")
    map_point = map_tab.mapToScene(QPointF(map_tab.width() / 2,
                                          map_tab.height() / 2)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=map_point)
    search_button = named(root, "openAddressSearch")
    search_point = search_button.mapToScene(QPointF(search_button.width() / 2,
                                                   search_button.height() / 2)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=search_point)
    navigate = named(root, "navigateRoute")
    assert navigate.isEnabled()
    assert navigate.property("caption") == "Go · Demo nav"
    navigate_point = navigate.mapToScene(QPointF(navigate.width() / 2,
                                                navigate.height() / 2)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=navigate_point)
    assert routing.following and routing.demoPosition
    routing.clear()
    dash_tab = named(root, "tab0")
    dash_point = dash_tab.mapToScene(QPointF(dash_tab.width() / 2,
                                            dash_tab.height() / 2)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=dash_point)
    center_speed = named(root, "speedValue")

    appearance = view.rootContext().contextProperty("appearance")
    theme_button = named(root, "themeToggle")
    theme_point = theme_button.mapToScene(QPointF(theme_button.width() / 2,
                                                  theme_button.height() / 2)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=theme_point)
    QTest.qWait(260)
    assert appearance.bright
    assert root.property("color").name() == "#e8f0f4"
    assert dash.property("color").name() == "#e8f0f4"
    assert center.property("color").name() == "#e8f0f4"
    if os.environ.get("TELINHA_BRIGHT_SCREENSHOT"):
        assert view.grabWindow().save(os.environ["TELINHA_BRIGHT_SCREENSHOT"])
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=theme_point)
    assert not appearance.bright

    button = named(root, "simulationButton")
    point = button.mapToScene(QPointF(button.width() / 2, button.height() / 2)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=point)
    assert model.paused
    frozen = model.rpm
    QTest.qWait(500)
    assert model.rpm == frozen
    assert dash_speed.property("text") == center_speed.property("text") == str(model.speed)
    assert named(root, "dashRpmValue").property("text") == str(model.rpm)

    fuel_needle = named(named(root, "fuelGauge"), "gaugeNeedle")
    old_rotation = fuel_needle.property("rotation")
    fuel_plus = named(root, "simFuelPlus")
    fuel_point = fuel_plus.mapToScene(QPointF(fuel_plus.width() / 2, fuel_plus.height() / 2)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=fuel_point)
    QTest.qWait(440)
    assert model.fuel == 78
    assert named(root, "dashFuelValue").property("text") == "78"
    assert fuel_needle.property("rotation") > old_rotation

    left = named(root, "simLeft")
    left_point = left.mapToScene(QPointF(left.width() / 2, left.height() / 2)).toPoint()
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=left_point)
    assert model.leftTurn and not model.rightTurn
    indicator = named(root, "leftIndicator")
    assert indicator.property("active")
    QTest.qWait(550)
    assert not indicator.property("lit")
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=left_point)
    assert not model.leftTurn

    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=point)
    assert not model.paused
    QTest.qWait(250)
    assert model.rpm != frozen

    view.close()
    print("PC simulator renders both screens with shared, interactive telemetry.")


if __name__ == "__main__":
    main()
