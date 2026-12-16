# Telinha Cog

**Start here** · [Run both screens on a PC](#pc-simulator-and-javascript-dashboards) · [Create a JavaScript dashboard](#build-a-dashboard) · [Share your changes](#share-your-changes)

A separate center touchscreen prototype for the Raspberry Pi 4B. Cog runs the local UI in WPE WebKit. Its DRM plugin is intended for fullscreen use without a desktop or Wayland compositor. The current Qt dashboard stays installed while you evaluate this build.

- **Preact and HTM** supply the component-based navigation shell and pages in `web/shell.js` and `web/pages.js`. They run from pinned local modules without a build step on the Pi.
- **Leaflet** supplies touch pan, pinch-to-zoom, tile reuse, and route overlays.
- **simple-keyboard** supplies the touchscreen keyboard for Wi-Fi passwords and address search. Both frontend libraries are served locally from pinned npm packages.
- **FastAPI** serves the UI and exposes a loopback-only API. It reuses the original BlueZ agent and NetworkManager helper without importing Qt. A local simulator provides development telemetry. BlueZ handles phone discoverability, passkey confirmation, and AVRCP media commands. Playback stays on the phone. Phone and Music display the same live BlueZ connection. Music distinguishes a connected phone from active audio and shows the title, playback state, elapsed time, and duration when the phone exposes them over AVRCP.
- The map uses OpenStreetMap tiles, Photon address search, and Valhalla routing. For on-screen turn-by-turn guidance, choose a destination in **Maps**, then tap **Start navigation**. Telinha starts at the current GPS fix, centers the current position in a north-up 2.5D view, shows the distance to the next turn, and requests a new route if you go off course. **End** stops guidance.
- With no internet, the dashboard, local keyboard, Bluetooth, Wi-Fi controls, GPS, and shared dash feed still work. A raster MBTiles pack adds offline map coverage. Route calculation and address search use online services.

## PC simulator and JavaScript dashboards

Use Python 3.11 or newer with pip. Run the commands below from the folder containing `run.py`.

- **Developer ZIP** — Extract `telinha-dev.zip` and open `telinha-cog/`. Browser libraries are included, so you only need Python and a browser.
- **Git checkout** — Open `dashboard_src/`. Install Node.js and run `npm ci --ignore-scripts` once to install the browser libraries.

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --simulation
```

**macOS or Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py --simulation
```

On later launches repeat just the last command. Open
[the simulator](http://127.0.0.1:8766/simulation.html) if the browser does
not open. The top panel is the 1280×400 driver display. Below it, tap
**Dash & runs** on the 1024×600 center display. Switch between S2000,
Track and Orbit, start a recording, then stop and select a plot channel.
Each screen has a link to open it at full size in its own tab.
The server binds to this computer only. Use `--port 9000` to choose another
port, `--no-browser` to skip automatic opening, and Ctrl+C to stop.

The simulator ignores the vehicle feed and saves runs and layout selection
inside `.simulation/`. Phone, Wi-Fi, audio and instrument readings are
simulated. GPS has no fix. Maps, searches and routes can use online services.

### Build a dashboard

1. Copy `web/dash-orbit.json` and `web/dash-orbit.js` to
   `web/dash-night.json` and `web/dash-night.js`. Keep the stems identical.
   Use lowercase letters, digits, hyphens or underscores.
2. Set the JSON to `{"name":"Night","accent":"#87ccff"}`. The accent is
   used by the selector. The JS file owns the entire driver screen.
3. Restart the server to discover a new pair. Select **Night** on the
   center display. For further JS edits just refresh the simulator page.
4. Replace the example with your own HTML, CSS, SVG, Canvas or animation.
   The host calls `mount(root, layout)` once per selection. It passes a
   ShadowRoot and the parsed manifest. Return a synchronous `update(frame)`
   and an optional `destroy()` to cancel timers, animations and listeners.
   Avoid untrusted modules because these run with the app's API access.

Minimal example for the JS file:

```js
export function mount(root, layout) {
  const speed = document.createElement("output");
  speed.style.cssText = "display:grid;place-items:center;height:100%;font:bold 110px monospace";
  speed.style.color = layout.accent;
  root.append(speed);
  return {
    update({reading}) {
      speed.textContent = (reading?.speed ?? "—") + " km/h";
    }
  };
}
```

Frames from `/api/telemetry` arrive at about 8 Hz. Each has `layout`,
`recording`, `simulation`, and `reading`. A null reading means unavailable.
The signal names are listed below under Raspberry Pi dashboard inputs.
Use `reading.turn_lit` for the blink phase. The helpers in `web/drawing.js`
draw the six lamps, status and labels. Orbit shows a full instrument example
with animated dials. Anime.js is also available via
`import { animate } from "/vendor/animejs/anime.esm.min.js"`.
Keep JS, JSON, CSS and HTML files directly inside `web/` for packaging.

### Share your changes

To share just your dashboard, send the matching JS and JSON files along with any custom dependencies. Your friend can copy them into `web/`, restart the simulator and select the dashboard under **Dash & runs**.

To share the whole app, run the command for your platform from the same folder as `run.py`.

| Platform | Build command |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\python.exe package_dev.py` |
| macOS or Linux | `.venv/bin/python package_dev.py` |

Send the resulting `telinha-dev.zip` next to `run.py`. It includes app sources, tests and browser dependencies.
It excludes credentials in `.env`, Git history, the virtual environment and
recorded runs. Check any custom source files for secrets before sharing.
PC simulation needs no other checkout. Raspberry Pi hardware installation
still needs the sibling Linux helpers described below.

## Prepare the Raspberry Pi

Run from the folder containing `run.py`. Keep the sibling `telinha` directory available at install time for the shared Linux helpers.

```sh
sudo apt install cog python3-fastapi python3-uvicorn python3-wsproto python3-dbus python3-gi \
  gir1.2-glib-2.0 bluez network-manager polkitd gpsd dbus-daemon
npm ci --ignore-scripts
```

For a development machine with Python packages installed through pip, install `fastapi`, `uvicorn`, and `wsproto` into a virtual environment. On the Pi use system Python for access to the distro D-Bus and GLib bindings. The Dash screen subscribes to a WebSocket that delivers new readings at up to 20 Hz. A one-second heartbeat keeps stable readings fresh, and the browser reconnects when the link drops. The display can only update as quickly as the telemetry source publishes. Other controls use HTTP. Node and npm are build-time tools. The installed service reads bundled assets from disk.

## Try it without taking the screen

```sh
TELINHA_COG_DEMO=1 /usr/bin/python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/` in a browser on that machine, or use `ssh -L 8765:127.0.0.1:8765 gustavo@raspberrypi.local` and open the same URL on your PC. Demo mode simulates the phone and network controls. Map requests still go online unless configured with an offline pack.

On the Pi, `/usr/bin/python3 tests/cog_smoke.py` runs Cog headlessly against controlled fixtures. It exercises real page JavaScript, Wi-Fi password entry, address search, route rendering, and phone media controls without changing Wi-Fi settings or taking the HDMI output.

## Try the physical touchscreen

```sh
sudo sh deploy/install.sh
sudo systemctl start telinha-cog.service
```

Starting Cog stops the Qt dashboard so only one process owns DRM. If you want to switch back:

```sh
sudo systemctl stop telinha-cog.service telinha-cog-api.service
sudo systemctl start telinha.service
```

To make Cog the boot dashboard after testing:

```sh
sudo systemctl disable telinha.service
sudo systemctl enable --now telinha-cog.service
```

The API and kiosk use separate systemd units. Check them with `journalctl -u telinha-cog.service -u telinha-cog-api.service -b`. The kiosk waits for the API before starting and restarts if the Cog process or web content process exits.

## Wi-Fi and SSH

Open **Wi-Fi** to see the current network and each local IPv4 address with its interface. The page refreshes automatically. **Scan networks** lists other access points. For SSH from another computer, use the address on the network shared by that computer and the Pi.

## Maps

Use the magnifying glass at the lower left to search, or tap the map to choose a destination directly. Choose **Save destination** to give the selected point a name, then use **Saved places** to select it on a later trip. **Home** has a shortcut. The installed API stores places in `/var/lib/telinha-cog/places.sqlite3` and imports the previous browser-saved Home when that browser opens Maps.

Set `TELINHA_HERE_API_KEY` in `/etc/default/telinha-cog` with an API key for a HERE app entitled to the [Traffic Raster Tile API v3](https://docs.here.com/traffic-api/docs/here-traffic-raster-tile-introduction). Restart `telinha-cog-api.service` and reload the dashboard. Open map options and tap **Traffic** and zoom to city or street level to see live flow on covered roads. The Pi keeps the key on the server. Traffic requires internet access. Route calculation continues to use Valhalla.

## Bluetooth audio through the Pi

Install and enable the A2DP receiver in the account that owns the Pi's audio output. Run from that user's Pi terminal:

```sh
sudo apt install pipewire wireplumber libspa-0.2-bluetooth dbus-user-session
sudo sh deploy/enable-phone-audio.sh
```

The setup installs a WirePlumber configuration for that user and keeps their audio session running at boot. Incoming phone audio plays through the user's default PipeWire output. Verify **Audio Sink** is listed in `bluetoothctl show`, and use `wpctl status` to check the default speaker output. Reconnect the phone, select the Pi as its media output, and open Spotify on the phone. The Telinha's Music buttons control that player over Bluetooth.

Use **Music → Volume** to adjust the Pi's default speaker output or mute it. If Bluetooth audio is already configured, run `sudo sh deploy/enable-volume.sh` as the same Pi audio user to enable the volume controls without restarting WirePlumber.

## Local configuration

Set these in `/etc/default/telinha-cog` and restart the API and kiosk after changing them.

| Variable | Effect |
|---|---|
| `TELINHA_DASH_JSON` | Read the existing atomic JSON feed. With no feed configured, the dashboard displays simulated readings. |
| `TELINHA_MAP_PACK` | Absolute path to a raster MBTiles pack. The service account needs read access. |
| `TELINHA_MAP_START` | Initial viewport in `longitude,latitude,zoom` order. Defaults to the MBTiles center or a world view. |
| `TELINHA_SEARCH_URL` | Photon-compatible address search endpoint. |
| `TELINHA_ROUTING_URL` | Valhalla-compatible `/route` endpoint. |

The existing GPIO NEO‑6M setup stays with `gpsd`. Cog reads position from its local socket. The defaults for search and routing use public demo services intended for light use. The map proxies conditional tile requests and retains the source's HTTP cache headers. Use an authorized MBTiles pack for offline coverage.

[Cog DRM backend](https://igalia.github.io/cog/platform-drm.html) · [Leaflet](https://github.com/Leaflet/Leaflet) · [simple-keyboard](https://github.com/hodgef/simple-keyboard) · [BlueZ](https://github.com/bluez/bluez) · [Photon](https://github.com/komoot/photon) · [Valhalla](https://valhalla.github.io/valhalla/)

## Dual HDMI kiosk

The optional Sway session runs the center in Cog. For the driver display,
S2000 and Track default to native PyQt6. Selecting a JS dashboard starts a
separate Cog process for the driver. Switching between native and JS clients
can briefly blank the driver screen while the supervisor replaces the process.
Switching between JS dashboards reuses the same browser.
The gauge window caches a 1280×400 background and repaints only changed gauges. It reads
the local telemetry API up to eight times per second, skips identical frames
and clears readings on failure. The center browser disables decorative motion
and caps gauge updates at eight per second. Normal browser previews keep the
original animation settings when no display parameter is present.
HDMI-A-1 is the Waveshare dashboard, rotated 270° from 400×1280 to 1280×400.
HDMI-A-2 is the 1024×600 center panel (forced because EDID can be unavailable). Touch is mapped to the center panel,
which opens a local Home screen. Tap the red logo to return Home. Map tiles and GPS polling start when Maps opens. Preview the center at `/?display=center`. The `/?display=dashboard` browser
preview uses the web gauges. Run `/usr/bin/python3 deploy/dashboard.py`
in a graphical session with the API running to preview the native version.

After **Prepare**, run from this directory with both displays connected.
This restarts the kiosk and keeps dual mode enabled on subsequent boots.

```sh
sudo apt-get install --no-install-recommends sway seatd python3-pyqt6 qt6-wayland
sudo sh deploy/install.sh --dual
sudo systemctl restart telinha-cog-api.service telinha-cog.service
sudo systemctl enable telinha-cog.service
```

Verify the gauges remain visible when changing center tabs. If the dash is
upside down, change 270 to 90 in `deploy/dual.conf` and reinstall with
`--dual`. If swapping cables, also swap both connector names in that file
and set `TELINHA_DASH_OUTPUT=HDMI-A-2` and `TELINHA_CENTER_OUTPUT=HDMI-A-1`
in `/etc/default/telinha-cog`. Restart the kiosk after changes.
Each output has its own window. The supervisor waits for stable HDMI changes
and restarts only the affected client. Cog runs at nice +5. The display service
has a combined CPU ceiling of 150% (1.5 cores), leaving capacity for the API,
Wi-Fi and other services. Remove CPUQuota from the dual-display override to
undo the ceiling. The supervisor logs active outputs, wlan0 link state and CPU
temperature in millidegrees Celsius on changes and once per minute. Inspect
with `journalctl -b -u telinha-cog.service -g cpu_millidegrees`. Link state
alone does not establish internet reachability.

To restore direct DRM mode, remove only the dual-display override and restart.

```sh
sudo rm /etc/systemd/system/telinha-cog.service.d/dual-display.conf
sudo systemctl daemon-reload
sudo systemctl restart telinha-cog.service
```

### Raspberry Pi dashboard inputs

Set `TELINHA_DASH_JSON` to a readable file that the Pi publisher replaces atomically.
Publish a complete JSON object on each update, at least once per second.
The API clears data older than two seconds. Example frame with temperatures in °C,
speed in km/h, engine speed in RPM and throttle and fuel in percent:

```json
{
  "speed": 72, "rpm": 3200, "throttle": 28, "fuel": 66,
  "analog_temp": 88.5, "digital_temp": 91,
  "left_turn": true, "right_turn": false, "turn_pulses": false,
  "low_beam": true, "high_beam": false,
  "battery_warning": false, "oil_warning": false
}
```

Send calibrated temperatures. If both temperatures are absent, the legacy
`coolant` value supplies both displays. Each lamp accepts a JSON boolean.
Missing or invalid lamp values appear dim, so a dim icon alone cannot confirm
that the sensor is connected. With steady turn flags, both arrows share a
400 ms on / 400 ms off cycle. Set `turn_pulses` to true when the Pi already
reports the flashing state. The dashboard reads the file and does not configure GPIO.

### Driver layouts and run history

In dual-display mode open **Home → Dash & runs** on the center screen.
Tap **S2000** or **Track** to change the driver display on its next
telemetry refresh. Selection persists across boots. Use `/driver.html` to preview the selected layout in a browser. The older
`/?display=dashboard` page remains a fixed web S2000 preview.

Tap **Record run** and use any other center page. **REC** stays visible on the
driver display. Return to **Dash → Stop & save**, choose a run, then choose a
channel. The horizontal axis is elapsed seconds. Simulated runs are marked
**Sim**. Without a live feed configured, the driver display cycles its lamps.

The API samples at about 10 Hz for up to one hour per run. Files are stored
under `$STATE_DIRECTORY/runs` (normally `/var/lib/telinha-cog/runs`).
Each JSONL file begins with the start time in Unix milliseconds and simulation
flag. Following lines are pairs of elapsed seconds and the full reading or
`null` during outages. Long plots use a reduced set of samples retaining
channel extrema. The original files stay at full resolution until removed.
Restarting the API ends recording.

#### Add a native layout

For a JS dashboard use the PC instructions above. A matching JS file takes precedence over native layout settings.

1. Copy `web/dash-track.json` to e.g. `web/dash-night.json`. Use a unique
   lowercase filename with letters, digits, hyphens or underscores.
2. Change `name`, the three hex colors and the order of the four `gauges`.
   Coordinates are pixels on a 1280×400 canvas. The speed area is 420×144
   at y=135, RPM is 280×115 at y=145, and lamps occupy 288×36.
   Use `tachRise: 0` for a straight tach with status below the lamps, or
   start from S2000 for a curved tach with status at top left. Check for
   overlap when moving elements. New gauge shapes require changes in
   `deploy/dashboard.py`.
3. Install the new file and reload the catalog by restarting the services
   between runs. The center menu discovers the layout automatically.

```sh
sudo install -m 0644 web/dash-night.json /opt/telinha-cog/web/
sudo systemctl restart telinha-cog-api.service telinha-cog.service
```
