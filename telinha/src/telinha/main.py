import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from PyQt6.QtCore import QLibraryInfo, QUrl
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtQuick import QQuickView

from .appearance import AppearanceModel
from .center import PhoneModel, load_route
from .phone_simulator import SimulatedPhoneModel
from .config import load_env
from .maps import MapTiles
from .routing import RouteModel
from .wifi import WifiModel
from .telemetry import TelemetryModel
from .telemetry_sources import SharedDashTelemetry, SimulatedSpeeduino


def create_view(model, source_name="Center.qml", appearance=None, simulate_phone=None):
    view = QQuickView()
    view.engine().quit.connect(QGuiApplication.quit)
    model.setParent(view)
    view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
    view.rootContext().setContextProperty("telemetry", model)
    appearance = appearance or AppearanceModel(parent=view)
    appearance.setParent(view)
    view.rootContext().setContextProperty("appearance", appearance)
    view.rootContext().setContextProperty(
        "keyboardNative",
        native_keyboard_available() and os.environ.get("QT_IM_MODULE") == "qtvirtualkeyboard",
    )
    if simulate_phone is None:
        simulate_phone = source_name == "Simulator.qml" or os.environ.get("TELINHA_BLUETOOTH") == "simulated"
    phone = SimulatedPhoneModel() if simulate_phone else PhoneModel()
    phone.setParent(view)
    wifi = WifiModel(view)
    view.rootContext().setContextProperty("wifi", wifi)
    tiles = MapTiles(view)
    view.rootContext().setContextProperty("mapTiles", tiles)
    view.rootContext().setContextProperty(
        "routing", RouteModel(tiles, view, simulate_navigation=model.simulated)
    )
    route, route_label = load_route()
    view.rootContext().setContextProperty("phone", phone)
    view.rootContext().setContextProperty("routeSegments", route)
    view.rootContext().setContextProperty("routeLabel", route_label)
    source = Path(__file__).resolve().parent / "qml" / source_name
    view.setSource(QUrl.fromLocalFile(str(source)))
    return view


def native_keyboard_available():
    choice = os.environ.get("TELINHA_KEYBOARD", "auto").lower()
    if choice == "fallback":
        return False
    qml = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.QmlImportsPath))
    plugins = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
    installed = (qml / "QtQuick" / "VirtualKeyboard" / "qmldir").is_file() and any(
        (plugins / "platforminputcontexts").glob("*qtvirtualkeyboard*")
    )
    if choice == "qt" and not installed:
        raise RuntimeError("Qt Virtual Keyboard is not installed")
    return installed


def main():
    parser = ArgumentParser(description="Run the Telinha dashboard.")
    parser.add_argument("--windowed", action="store_true", help="Use a desktop development window.")
    parser.add_argument("--simulator", action="store_true",
                        help="Show the 1200×400 dash and 1024×600 center screen together on a desktop.")
    parser.add_argument("--bright", action="store_true", help="Start with the bright display theme.")
    parser.add_argument("--real-bluetooth", action="store_true",
                        help="Use BlueZ to connect a real phone, including in the PC-style simulator (Linux only).")
    args, qt_args = parser.parse_known_args()
    if args.real_bluetooth and sys.platform != "linux":
        parser.error("real Bluetooth requires Linux with BlueZ; run the simulator on the Pi")
    load_env()
    if native_keyboard_available():
        os.environ.setdefault("QT_IM_MODULE", "qtvirtualkeyboard")
    if not (args.windowed or args.simulator):
        os.environ.setdefault("QT_QPA_PLATFORM", "eglfs")
        os.environ.setdefault("QT_QPA_EGLFS_INTEGRATION", "eglfs_kms")
    app = QGuiApplication([sys.argv[0], *qt_args])
    shared_path = os.environ.get("TELINHA_DASH_JSON")
    source = SharedDashTelemetry(shared_path) if shared_path else SimulatedSpeeduino()
    app.setApplicationName("telinha")
    model = TelemetryModel(source)
    appearance = AppearanceModel(bright=True if args.bright else None)
    bluetooth_mode = os.environ.get("TELINHA_BLUETOOTH", "auto")
    simulate_phone = (
        not args.real_bluetooth
        and (
            bluetooth_mode == "simulated"
            or (bluetooth_mode != "bluez" and
                (args.simulator or (args.windowed and sys.platform != "linux")))
        )
    )
    view = create_view(model, "Simulator.qml" if args.simulator else "Center.qml",
                       appearance, simulate_phone=simulate_phone)
    if view.status() != QQuickView.Status.Ready:
        return 1
    if args.simulator:
        view.setTitle("Telinha · PC simulator")
        available = view.screen().availableSize()
        view.resize(min(1500, available.width()), min(900, available.height()))
        view.show()
    elif args.windowed:
        view.setTitle("Telinha")
        available = view.screen().availableSize()
        view.resize(min(1024, available.width()), min(600, available.height()))
        view.show()
    else:
        view.showFullScreen()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
