# Telinha

Telinha is a two-screen automotive UI for a Raspberry Pi 4B. The dash is 1200×400 in landscape orientation; the touch center screen is 1024×600. The PC simulator previews both with one telemetry feed. The default feed is simulated. Speed, RPM, coolant, and fuel have animated dash needles; turn indicators blink when active. The simulator also provides turn-signal and fuel controls. Hardware input is a later phase.

## Project layout

```text
telinha/
  pyproject.toml          package metadata and desktop entry point
  .env.example            local configuration template
  main.py                 checkout and Pi launcher
  src/telinha/            Python application and data-source interfaces
    qml/                 screen roots and reusable visual components
  tests/                  offscreen interaction and rendering checks
  deploy/                 systemd, sysusers, and Wi-Fi policy files
  docs/                   original project brief
```

`src/telinha/telemetry_sources.py` defines `TelemetrySource.read(seconds) -> Reading | None`, with simulation and shared-JSON implementations. A future Speeduino or digital-pin adapter can implement that interface and produce a complete frame; `telemetry.py` exposes it to both QML screens. The dash uses reusable `NeedleGauge.qml` and `TurnIndicator.qml` components. `MapsPage.qml` keeps map, route setup, and guidance together; `NavIcon.qml` draws the center screen's icon rail. `src/telinha/main.py` assembles the models and views.

## Run the two-screen PC simulator

On a desktop computer with Python 3 and PyQt6 installed, run from the `telinha` folder:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/telinha --simulator
```

The simulator shows a 1200×400 horizontal dash above the 1024×600 center screen in one resizable window. Both use the same simulated telemetry. The screens keep their native logical dimensions and scale down to fit. The center screen's left icon rail opens dashboard, music, phone, map, and Wi-Fi; the bottom icon switches light and dark mode. Use **Left**, **Right**, and **Hazard lights** to exercise the blinking arrows, and **− 10** or **+ 10** to move the fuel needle. **Pause simulation** freezes the changing engine readings; the manual controls remain usable. Pass `--bright` to start in bright mode, or set `TELINHA_THEME=bright` in the launch environment. Press Escape to quit. On Windows, use `.venv\Scripts\python -m telinha --simulator` after installation.

The **Phone** and **Spotify** tabs also work in the PC simulator without BlueZ, D-Bus, a Bluetooth adapter, or a Spotify account. In **Phone**, tap **Find → Demo phone → Confirm 482731 → Demo phone** to scan, pair, and connect. You can also tap **Pair phone → Confirm 482731 → Demo phone**. Then use the Spotify controls to play, pause, and change demo tracks. These actions are clearly marked as simulated and do not connect to a real phone. Set `TELINHA_BLUETOOTH=simulated` to use the same demo in a center-only window, or `TELINHA_BLUETOOTH=bluez` to force the real Pi backend. A center-only desktop window uses the simulation automatically on macOS and Windows.

To keep the two-screen simulator layout **and connect a real phone**, run it on the Pi or another Linux computer with BlueZ and a Bluetooth adapter: `/usr/bin/python3 main.py --simulator --real-bluetooth`. Install the phone dependencies below first. The phone pairs with that Linux computer; running the simulator on macOS cannot access the Pi's BlueZ service directly.

For the center screen alone, run `.venv/bin/telinha --windowed`. The checkout launcher `python3 main.py` remains the fullscreen Raspberry Pi launch.

## Hardware and dependencies inspected

The development host reports a Raspberry Pi 4 Model B Rev 1.4, aarch64, 1843 MiB usable RAM, and Debian 13 (Trixie). The OS identification alone did not establish the Lite image variant. HDMI-A-1 was connected and advertised 1024×600 as its highest mode. HDMI-A-2 was disconnected. Linux listed the WCH USB2IIC capacitive touch controller (USB ID 1a86:e5e3) in `/proc/bus/input/devices`. The session lacked access to `/dev/dri`, `/dev/input`, and the host systemd manager.

Python 3.13.5, PyQt6 6.9.0, Qt 6.8.2, the EGLFS/KMS plugins, and libinput were present. The QML import modules were missing from the host installation and were extracted temporarily for the smoke test.

## Install dependencies

Package installation needs a repository connection or locally cached packages. Dashboard operation is offline.

```sh
sudo apt install --no-install-recommends python3-pyqt6 python3-pyqt6.qtquick \
  python3-pyqt6.qtqml qt6-qpa-plugins qml6-module-qtquick \
  qml6-module-qtqml qml6-module-qtqml-workerscript libinput10 \
  libegl1 libegl-mesa0 libgbm1 libgl1-mesa-dri fonts-dejavu-core \
  qml6-module-qtquick-virtualkeyboard qt6-virtualkeyboard-plugin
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
sudo install -d /opt/telinha/src/telinha/qml
sudo install -m 0644 main.py /opt/telinha/main.py
sudo install -m 0644 src/telinha/*.py /opt/telinha/src/telinha/
sudo install -m 0644 src/telinha/qml/*.qml /opt/telinha/src/telinha/qml/
sudo install -d /etc/sysusers.d
sudo install -m 0644 deploy/telinha.sysusers.conf /etc/sysusers.d/telinha.conf
sudo systemd-sysusers /etc/sysusers.d/telinha.conf
sudo install -m 0644 deploy/telinha.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now telinha.service
```

Check the service with `systemctl status telinha.service`. After changing code, repeat the three commands that copy the launcher, Python package, and QML files into `/opt/telinha`, then run `sudo systemctl restart telinha.service`. Use `sudo systemctl stop telinha.service` to stop it from SSH. Pressing Escape also stops the running dashboard and leaves boot startup enabled.

## Develop from the checkout

In a graphical desktop session, run from the `telinha` folder:

```sh
/usr/bin/python3 main.py --windowed
```

The window reads the Python and QML files directly from the checkout. Restart it after editing. For a headless SSH session, run `/usr/bin/python3 tests/smoke_test.py` to test without a graphical desktop.

## Verify

Run `/usr/bin/python3 tests/smoke_test.py`, `/usr/bin/python3 tests/simulator_smoke_test.py`, `/usr/bin/python3 tests/routing_search_test.py`, `/usr/bin/python3 tests/telemetry_sources_test.py`, `/usr/bin/python3 tests/map_provider_test.py`, and `/usr/bin/python3 tests/config_test.py`. These render both screens offscreen, check navigation and shared telemetry, exercise the theme, pause, fuel, turn signals, address suggestions, keyboard deletion, route swapping, and demo navigation, and validate input frames, map-source switching, and `.env` loading.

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

Pairing, device lists, connection, and media controls use BlueZ's D-Bus interfaces. Open Spotify on the phone and select the car's Bluetooth audio output. The center screen reads the track title, artist, and playback status from one connected Bluetooth media player and sends Play, Pause, Previous, and Next to it. The Pi needs a working Bluetooth A2DP sink and an audio route to the car speakers. The phone handles Spotify streaming, downloads, and account login; no Spotify API key is needed. Bluetooth audio routing still needs to be verified on the actual Pi and car audio hardware.

### Wi-Fi and local IP

Install the dependencies and permission rule from the `telinha` folder:

```sh
sudo apt install network-manager polkitd python3-dbus
sudo install -m 0644 deploy/50-telinha-wifi.rules /etc/polkit-1/rules.d/
```

The rule authorizes the `telinha` service account to scan, activate, and save NetworkManager connections. In the **Wi-Fi** tab, choose an open or WPA2/WPA3 Personal network and enter its password with the touchscreen keyboard. NetworkManager saves successful connections for later reconnects. The tab displays local IPv4 addresses beside their interface names. For SSH, use the address on the same network as your computer.

Telinha uses Qt Virtual Keyboard for Wi-Fi passwords and map searches when its QML module and input plugin are installed. It uses the built-in keyboard when they are unavailable, including in a PC simulator without those packages. The built-in keyboard includes accented letters, Shift, symbols, selection-aware insertion, and a working Backspace key. Set `TELINHA_KEYBOARD=fallback` to force the built-in keyboard, or `TELINHA_KEYBOARD=qt` to require Qt Virtual Keyboard. Qt's `InputPanel` and input method follow the [official embedded application setup](https://doc.qt.io/qt-6/qtvirtualkeyboard-deployment-guide.html).

### Maps and phone internet

To use Google's online roadmap tiles, enable the Google Map Tiles API and billing on your own Google Cloud project, then edit the local `telinha/.env` file and paste the key after the equals sign:

```dotenv
TELINHA_GOOGLE_MAPS_KEY=YOUR_MAP_TILES_API_KEY
```

The `.env` file is ignored by Git. Telinha reads it when starting from the project directory; values already set in the process environment take precedence. On the Pi, `/etc/default/telinha` remains supported, or you can put a readable `.env` in `/opt/telinha`.

Start the simulator and open **Maps**:

```sh
.venv/bin/telinha --simulator --bright
```

Google Maps is selected initially; tap the map's source button to switch between Google Maps and OpenStreetMap. If Google returns an error, Telinha switches to OpenStreetMap and displays a notice. Telinha creates a tile session and requests viewport attribution automatically. Google tiles are not stored in the offline map pack or disk cache. An offline MBTiles pack takes priority over online providers. The Google Map Tiles API supplies the basemap; address search and routes still use Photon and Valhalla. Google Map Tiles API usage is billed by tile request and requires visible attribution. See the [session token guide](https://developers.google.com/maps/documentation/tile/session_tokens) and [Map Tiles policies](https://developers.google.com/maps/documentation/tile/policies).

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

Set `TELINHA_GPX=/absolute/path/to/route.gpx` and tap **Saved GPX** to preview a previously exported route or track. For an online driving route, open the map icon on the left rail and tap **Buscar destino ou origem**. Origin and destination stay visible together. Type at least three characters to see address suggestions, choose a result for each place, and use **Swap places** to reverse them. Suggestions are requested after a short pause in typing, and a new request cancels the previous one. **Use GPS as origin** is available with a GPS fix. Tap **Preview route** to calculate and inspect the line and steps on the street map, or **Go · Navigate** to calculate and immediately follow GPS guidance. In the simulator without GPS, the button reads **Go · Demo nav** and animates progress along the calculated route. You can also tap **Rota**, mark origin and destination directly on the map, and tap **Calcular**; **Ver exemplo** requests a sample route in São Paulo. The bottom card shows the next instruction, distance, time, and step controls. Dragging the map pauses following. If you leave the route, use **Usar GPS → Calcular** to calculate again. Address suggestions use Photon by default. Set `TELINHA_SEARCH_URL` to use a different Photon-compatible endpoint. Live guidance on the Pi uses a GPS fix. Voice directions, live traffic, and automatic rerouting are pending.

Routing sends the selected origin and destination to Valhalla only when requested. The default is the public FOSSGIS Valhalla endpoint for light testing. Configure `TELINHA_ROUTING_URL` with a Valhalla-compatible `/route` endpoint for regular use.

### Shared dash telemetry

Both screens should consume data from the same telemetry producer when run on the same Pi. To switch from simulation to that feed, set `TELINHA_DASH_JSON=/absolute/path/to/frame.json` in the launch environment or in `/etc/default/telinha` and restart. Publish a new frame several times a second by writing a temporary file in the same directory and atomically renaming it over the target:

```json
{"speed": 42, "rpm": 2150, "coolant": 88, "throttle": 17,
 "fuel": 68, "left_turn": false, "right_turn": true}
```

Speed, RPM, coolant, and throttle are required integers in km/h, rpm, °C, and percent. Fuel is an optional integer from 0 to 100; when absent, the fuel dial shows unavailable. The two turn fields are optional booleans indicating whether each signal is active; the UI handles blinking. Give the service user read access. Missing, invalid, or older-than-two-second frames show unavailable data. A separate computer for the dash will need a transport that feeds the center Pi. No Speeduino, GPIO, dash producer, or cross-Pi transport is installed by this simulation project.
