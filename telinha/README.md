# Telinha

Telinha is the fullscreen center display for a Raspberry Pi 4B with Raspberry Pi OS Lite 64-bit, an HDMI display, and a USB capacitive touchscreen. The separate instrument display behind the steering wheel is referred to as the dash. The Dash data tab displays speed, engine RPM, coolant temperature, and throttle. Tap **Pause simulation** to freeze the readings and **Resume simulation** to continue. The app runs offline with local QML and simulated data.

- `telemetry.py` contains the simulator and Qt telemetry model. A future source can supply the same `read(seconds) -> Reading` interface.
- `qml/Dashboard.qml` contains the touch UI. The cards and RPM bar adapt to the available screen height.
- `main.py` starts the Qt Quick view in fullscreen using EGLFS with the KMS backend.
- `telinha.service` starts the app at boot and restarts it three seconds after a failure. It runs with a dedicated service user and access to the video, render, and input groups.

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

From the `telinha` folder on the Pi, run the following from a local console with access to the video, render, and input devices. If the service is already running, stop it first with `sudo systemctl stop telinha.service`. Press Escape on a keyboard connected to the Pi to quit, or press Ctrl+C in the terminal that launched the app.

```sh
/usr/bin/python3 main.py
```

EGLFS uses the Pi's DRM/KMS graphics stack directly. Connect the HDMI display before launching or booting. The app uses the display mode selected by KMS and fills the screen. The attached panel's highest advertised mode is 1024×600. The app sets no custom HDMI mode.

## Start automatically at boot

Run from the `telinha` folder:

```sh
sudo install -d /opt/telinha/qml
sudo install -m 0644 main.py telemetry.py center.py maps.py routing.py bluetooth_agent.py wifi.py wifi_backend.py /opt/telinha/
sudo install -m 0644 qml/Center.qml qml/Dashboard.qml qml/StreetMap.qml qml/RoutePanel.qml qml/WifiPage.qml qml/AddressSearch.qml qml/TouchKeyboard.qml /opt/telinha/qml/
sudo install -d /etc/sysusers.d
sudo install -m 0644 telinha.sysusers.conf /etc/sysusers.d/telinha.conf
sudo systemd-sysusers /etc/sysusers.d/telinha.conf
sudo install -m 0644 telinha.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now telinha.service
```

Check the service with `systemctl status telinha.service`. After changing code, repeat the two commands that copy the app files into `/opt/telinha`, then run `sudo systemctl restart telinha.service`. Use `sudo systemctl stop telinha.service` to stop it from SSH. Pressing Escape also stops the running dashboard and leaves boot startup enabled.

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

## Center-screen integrations

### Phone and Spotify

Install BlueZ and the pairing helper dependencies, then enable Bluetooth:

```sh
sudo apt install bluez python3-dbus python3-gi gir1.2-glib-2.0 \
  pipewire wireplumber libspa-0.2-bluetooth dbus-user-session
sudo systemctl enable --now bluetooth
bluetoothctl power on
```

On the center screen, select **Phone → Pair phone**. Open Bluetooth settings on your phone and select the Pi name shown on Telinha. Confirm the matching code on both screens. The Pi is discoverable for 90 seconds or until you tap **Stop pairing**. **Find** starts a scan from the Pi, and **Refresh** lists previously paired devices.

Open Spotify on the phone and select the car's Bluetooth audio output. The center screen sends Play, Pause, Previous, and Next to one connected phone that exposes Bluetooth media controls through BlueZ. The Pi needs a working Bluetooth A2DP sink and an audio route to the car speakers. The phone handles Spotify streaming, downloads, and account login.

### Wi-Fi and local IP

Install the dependencies and permission rule from the `telinha` folder:

```sh
sudo apt install network-manager polkitd python3-dbus
sudo install -m 0644 50-telinha-wifi.rules /etc/polkit-1/rules.d/
```

The rule authorizes the `telinha` service account to scan, activate, and save NetworkManager connections. In the **Wi-Fi** tab, choose an open or WPA2/WPA3 Personal network and enter its password with the touchscreen keyboard. NetworkManager saves successful connections for later reconnects. The tab displays local IPv4 addresses beside their interface names. For SSH, use the address on the same network as your computer.

### Maps and phone internet

The Maps tab opens a street map. Drag with one finger to pan and use the floating **+** and **−** buttons to zoom. Dragging during navigation pauses GPS following so you can look elsewhere on the map. For online maps using phone data, turn on the phone's Wi-Fi hotspot and join it in Telinha’s **Wi-Fi** tab. Maps automatically retries after the Pi gets a network address. **Reload** retries the current map view on demand. The equivalent terminal command is:

```sh
sudo nmcli --ask device wifi connect "YOUR_PHONE_HOTSPOT"
```

For a local offline map, copy a **raster MBTiles** pack (PNG, JPEG, or WebP) from a provider that allows offline use or export it from your own tile server. Set `TELINHA_MAP_PACK=/absolute/path/to/region.mbtiles` in `/etc/default/telinha`. The service user needs read access. Restart Telinha after changing the file. The offline pack is used for the street map and the app skips network requests in that mode. The online provider can be changed with `TELINHA_TILE_URL` (an XYZ template containing `{z}`, `{x}`, and `{y}`) and `TELINHA_MAP_ATTRIBUTION`. Public OpenStreetMap tiles are for interactive viewing. Use an authorized offline pack for offline coverage.

Set `TELINHA_MAP_START=longitude,latitude,zoom` to control the initial view. **Locate me** uses a GPS receiver connected to the Pi. Install the GPS service and enable its local socket:

```sh
sudo apt install gpsd
sudo systemctl enable --now gpsd.socket
```

Plug in a compatible USB GPS receiver. If gpsd does not detect it automatically, set `DEVICES` in `/etc/default/gpsd` to the receiver's persistent `/dev/serial/by-id/…` path and restart `gpsd.service`. In Maps, tap **Locate me**. The map shows whether a receiver is missing, is waiting for a fix, or has a valid position. A Wi-Fi hotspot provides internet access but does not pass the phone's GPS position to the Pi. `TELINHA_GPSD=0` disables the local GPS connection.

Set `TELINHA_GPX=/absolute/path/to/route.gpx` and tap **Saved route** to preview a previously exported route or track. For an online driving route, select **Maps → Rota**. Tap **Origem** and select a point on the map, or use **Usar GPS** when a fix is available. Tap **Destino**, select a point, then tap **Calcular**. **Ver exemplo** loads a sample route in São Paulo without needing a GPS fix. The route line, total distance, time estimate, and steps are shown on the screen. Tap **Acompanhar** to follow GPS progress and show upcoming maneuvers. If you leave the route, use **Usar GPS → Calcular** to calculate again. Use **Buscar endereço** to enter an origin or destination with the touchscreen keyboard. Tap **Buscar** and select a result to place it on the map. Address lookups go to Photon by default. Set `TELINHA_SEARCH_URL` to use a different Photon-compatible endpoint. Voice directions, live traffic, and automatic rerouting are pending.

Routing sends the selected origin and destination to Valhalla only when requested. The default is the public FOSSGIS Valhalla endpoint for light testing. Configure `TELINHA_ROUTING_URL` with a Valhalla-compatible `/route` endpoint for regular use.

### Shared dash telemetry

Both screens should consume data from the same telemetry producer when run on the same Pi. To switch the center screen from simulation to that feed, set `TELINHA_DASH_JSON=/absolute/path/to/frame.json` in the launch environment or in `/etc/default/telinha` and restart. Publish a new frame several times a second by writing a temporary file in the same directory and atomically renaming it over the target:

```json
{"speed": 42, "rpm": 2150, "coolant": 88, "throttle": 17}
```

Values are integers in km/h, rpm, °C, and percent. Give the service user read access. Missing, invalid, or older-than-two-second frames show unavailable data. A separate computer for the dash will need a transport that feeds the center Pi. No dash producer or cross-Pi transport is installed by this project.
