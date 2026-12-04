import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtQuick import QQuickView

from center import PhoneModel, load_route
from maps import MapTiles
from routing import RouteModel
from wifi import WifiModel
from telemetry import SharedDashTelemetry, SimulatedSpeeduino, TelemetryModel


def create_view(model):
    view = QQuickView()
    view.engine().quit.connect(QGuiApplication.quit)
    model.setParent(view)
    view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
    view.rootContext().setContextProperty("telemetry", model)
    phone = PhoneModel()
    phone.setParent(view)
    wifi = WifiModel(view)
    view.rootContext().setContextProperty("wifi", wifi)
    tiles = MapTiles(view)
    view.rootContext().setContextProperty("mapTiles", tiles)
    view.rootContext().setContextProperty("routing", RouteModel(tiles, view))
    route, route_label = load_route()
    view.rootContext().setContextProperty("phone", phone)
    view.rootContext().setContextProperty("routeSegments", route)
    view.rootContext().setContextProperty("routeLabel", route_label)
    source = Path(__file__).resolve().parent / "qml" / "Center.qml"
    view.setSource(QUrl.fromLocalFile(str(source)))
    return view


def main():
    parser = ArgumentParser(description="Run the Telinha dashboard.")
    parser.add_argument("--windowed", action="store_true", help="Use a desktop development window.")
    args, qt_args = parser.parse_known_args()
    if not args.windowed:
        os.environ.setdefault("QT_QPA_PLATFORM", "eglfs")
        os.environ.setdefault("QT_QPA_EGLFS_INTEGRATION", "eglfs_kms")
    app = QGuiApplication([sys.argv[0], *qt_args])
    shared_path = os.environ.get("TELINHA_DASH_JSON")
    source = SharedDashTelemetry(shared_path) if shared_path else SimulatedSpeeduino()
    app.setApplicationName("telinha")
    model = TelemetryModel(source)
    view = create_view(model)
    if view.status() != QQuickView.Status.Ready:
        return 1
    if args.windowed:
        view.setTitle("Telinha")
        available = view.screen().availableSize()
        view.resize(min(1024, available.width()), min(600, available.height()))
        view.show()
    else:
        view.showFullScreen()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
