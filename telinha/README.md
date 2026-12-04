# Telinha

Telinha is a fullscreen automotive dashboard for a Raspberry Pi 4B with Raspberry Pi OS Lite 64-bit, an HDMI display, and a USB capacitive touchscreen. It displays simulated speed, engine RPM, coolant temperature, and throttle. Tap **Pause simulation** to freeze the readings and **Resume simulation** to continue. The app runs offline with local QML and simulated data.

- `telemetry.py` contains the simulator and Qt telemetry model. A future source can supply the same `read(seconds) -> Reading` interface.
- `qml/Dashboard.qml` contains the touch UI. The cards and RPM bar adapt to the available screen height.
- `main.py` starts the Qt Quick view in fullscreen using EGLFS with the KMS backend.
- `telinha.service` starts the app at boot and restarts it three seconds after a failure. It runs with a dynamic service user and access to the video, render, and input groups.

## Hardware and dependencies inspected

The development host reports a Raspberry Pi 4 Model B Rev 1.4, aarch64, 1843 MiB usable RAM, and Debian 13 (Trixie). The OS identification alone did not establish the Lite image variant. HDMI-A-1 was connected and advertised 1024×600 as its highest mode. HDMI-A-2 was disconnected. Linux listed the WCH USB2IIC capacitive touch controller (USB ID 1a86:e5e3) in `/proc/bus/input/devices`. The session lacked access to `/dev/dri`, `/dev/input`, and the host systemd manager.

Python 3.13.5, PyQt6 6.9.0, Qt 6.8.2, the EGLFS/KMS plugins, and libinput were present. The QML import modules were missing from the host installation and were extracted temporarily for the smoke test.

## Install dependencies

Package installation needs a repository connection or locally cached packages. Dashboard operation is offline.

```sh
sudo apt install --no-install-recommends python3-pyqt6 python3-pyqt6.qtquick \
  python3-pyqt6.qtqml qt6-qpa-plugins qml6-module-qtquick \
  qml6-module-qtqml qml6-module-qtqml-workerscript libinput10 \
  libegl1 libegl-mesa0 libgbm1 libgl1-mesa-dri fonts-dejavu-core
```

## Run directly on the Pi

From the `telinha` folder on the Pi, run the following from a local console with access to the video, render, and input devices. If the service is already running, stop it first with `sudo systemctl stop telinha.service`. Press Ctrl+C to exit.

```sh
/usr/bin/python3 main.py
```

EGLFS uses the Pi's DRM/KMS graphics stack directly. Connect the HDMI display before launching or booting. The app uses the display mode selected by KMS and fills the screen. The attached panel's highest advertised mode is 1024×600. The app sets no custom HDMI mode.

## Start automatically at boot

Run from the `telinha` folder:

```sh
sudo install -d /opt/telinha/qml
sudo install -m 0644 main.py telemetry.py /opt/telinha/
sudo install -m 0644 qml/Dashboard.qml /opt/telinha/qml/
sudo install -m 0644 telinha.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now telinha.service
```

Check the service with `systemctl status telinha.service`. After changing code, repeat the two commands that copy the app files into `/opt/telinha`, then run `sudo systemctl restart telinha.service`.

## Develop from the checkout

In a graphical desktop session, run from the `telinha` folder:

```sh
/usr/bin/python3 main.py --windowed
```

The window reads the Python and QML files directly from the checkout. Restart it after editing. For a headless SSH or Codex session, run `/usr/bin/python3 smoke_test.py` to test without a graphical desktop.

## Verify

Run the offline software smoke test with `/usr/bin/python3 smoke_test.py`. It renders both 1280×400 and 1024×600, checks that the displayed RPM follows the simulator, and uses synthetic pointer clicks to exercise pause and resume.

On the installed Pi, check the display fills the panel and tap the pause and resume control with a finger. Reboot and confirm the dashboard appears automatically. To verify crash recovery, terminate the service process and confirm systemd reports a new PID:

```sh
systemctl show -p MainPID -p NRestarts telinha.service
sudo systemctl kill --kill-whom=main --signal=SIGKILL telinha.service
sleep 4
systemctl show -p MainPID -p NRestarts telinha.service
journalctl -u telinha.service -b --no-pager
```

For EGLFS or touch diagnostics, set the following in `/etc/default/telinha` and restart the service:

```ini
QT_LOGGING_RULES="qt.qpa.eglfs.kms=true;qt.qpa.input=true"
```
