import os

from PyQt6.QtCore import QObject, QPoint, Qt
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtQuick import QQuickView
from PyQt6.QtTest import QTest

from main import create_view
from telemetry import SimulatedSpeeduino, TelemetryModel


def visual_items(item):
    yield item
    for child in item.childItems():
        yield from visual_items(child)


def main():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    app = QGuiApplication([])
    model = TelemetryModel(SimulatedSpeeduino())
    view = create_view(model)
    assert view.status() == QQuickView.Status.Ready, view.errors()
    view.show()

    for width, height in [(1280, 400), (1024, 600)]:
        view.resize(width, height)
        QTest.qWait(150)
        root = view.rootObject()
        assert (root.width(), root.height()) == (width, height)
        frame = view.grabWindow()
        assert not frame.isNull()
        assert frame.pixelColor(0, 0).name() == "#10151c"
        assert len({frame.pixelColor(x, height // 2).name()
                    for x in range(0, width, 8)}) > 2

        button = root.findChild(QObject, "simulationButton")
        scale = root.property("scaleUnit")
        x = (width - 1280 * scale) / 2 + (button.property("x") + 105) * scale
        y = (button.property("y") + 26) * scale
        point = QPoint(round(x), round(y))

        rpm_text = next(item for item in visual_items(root)
                        if item.objectName() == "rpmValue")
        assert rpm_text.property("text") == str(model.rpm)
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

    view.close()
    app.processEvents()
    print("Dashboard rendering, telemetry updates, and pause/resume passed at both sizes.")


if __name__ == "__main__":
    main()
