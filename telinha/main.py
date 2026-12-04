import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtQuick import QQuickView

from telemetry import SimulatedSpeeduino, TelemetryModel


def create_view(model):
    view = QQuickView()
    model.setParent(view)
    view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
    view.rootContext().setContextProperty("telemetry", model)
    source = Path(__file__).resolve().parent / "qml" / "Dashboard.qml"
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
    model = TelemetryModel(SimulatedSpeeduino())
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
