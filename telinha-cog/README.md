# Telinha Cog

A separate center touchscreen prototype for the Raspberry Pi 4B. Cog runs the local UI in WPE WebKit. Its DRM plugin is intended for fullscreen use without a desktop or Wayland compositor. The current Qt dashboard stays installed while you evaluate this build.

- **Preact and HTM** supply the component-based navigation shell and pages in `web/shell.js` and `web/pages.js`. They run from pinned local modules without a build step on the Pi.
- **Leaflet** supplies touch pan, pinch-to-zoom, tile reuse, and route overlays.
- **simple-keyboard** supplies the touchscreen keyboard for Wi-Fi passwords and address search. Both frontend libraries are served locally from pinned npm packages.
- **FastAPI** serves the UI and exposes a loopback-only API. It reuses the original BlueZ agent, NetworkManager helper, and Speeduino telemetry sources without importing Qt. BlueZ handles phone discoverability, passkey confirmation, and AVRCP media commands. Playback stays on the phone. Phone and Music display the same live BlueZ connection. Music distinguishes a connected phone from active audio and shows the title, playback state, elapsed time, and duration when the phone exposes them over AVRCP.
- The map uses OpenStreetMap tiles, Photon address search, and Valhalla routing. For on-screen turn-by-turn guidance, choose a destination in **Maps**, then tap **Start navigation**. Telinha starts at the current GPS fix, centers the current position in a north-up 2.5D view, shows the distance to the next turn, and requests a new route if you go off course. **End** stops guidance.
- With no internet, the dashboard, local keyboard, Bluetooth, Wi-Fi controls, GPS, and shared dash feed still work. A raster MBTiles pack adds offline map coverage. Route calculation and address search use online services.

## Prepare

Run from `telinha-cog`. Keep the sibling `telinha` directory available at install time for the shared Linux helpers.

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

The optional Sway session runs a native PyQt6 gauge window and one Cog browser.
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
