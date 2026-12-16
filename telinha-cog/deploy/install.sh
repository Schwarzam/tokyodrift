#!/bin/sh
# Stage the prototype and its unit files. Starting it is a separate action.
set -eu
cd "$(dirname "$0")/.."

if [ "$(id -u)" -ne 0 ]; then
    printf '%s\n' "Run with sudo after running npm ci in telinha-cog." >&2
    exit 1
fi
if [ "${1:-}" = "--dual" ]; then
    command -v sway >/dev/null
    /usr/bin/python3 -c "from PyQt6 import QtNetwork, QtWidgets"
fi
shared=../telinha/src/telinha
test -f "$shared/telemetry_sources.py"
test -f node_modules/leaflet/dist/leaflet.js
test -f node_modules/simple-keyboard/build/index.js
test -f node_modules/preact/dist/preact.module.js
test -f node_modules/htm/dist/htm.module.js
test -f node_modules/animejs/dist/bundles/anime.esm.min.js

target=/opt/telinha-cog
install -d "$target/backend" "$target/shared" "$target/web" "$target/deploy" \
    "$target/vendor/leaflet/images" "$target/vendor/simple-keyboard/css" "$target/vendor/preact" "$target/vendor/htm" "$target/vendor/animejs" /etc/sysusers.d /etc/polkit-1/rules.d
install -m 0644 backend/*.py "$target/backend/"
install -m 0644 "$shared/bluetooth_agent.py" "$shared/wifi_backend.py" "$shared/telemetry_sources.py" "$target/shared/"
install -m 0644 web/* "$target/web/"
install -m 0644 deploy/dashboard.py deploy/displays.py deploy/dual.conf deploy/wait_api.py "$target/deploy/"
install -m 0644 node_modules/leaflet/LICENSE node_modules/leaflet/dist/leaflet.js \
    node_modules/leaflet/dist/leaflet.css "$target/vendor/leaflet/"
install -m 0644 node_modules/leaflet/dist/images/* "$target/vendor/leaflet/images/"
install -m 0644 node_modules/simple-keyboard/LICENSE node_modules/simple-keyboard/build/index.js "$target/vendor/simple-keyboard/"
install -m 0644 node_modules/simple-keyboard/build/css/index.css "$target/vendor/simple-keyboard/css/"
install -m 0644 node_modules/preact/LICENSE node_modules/preact/dist/preact.module.js "$target/vendor/preact/"
install -m 0644 node_modules/htm/LICENSE node_modules/htm/dist/htm.module.js "$target/vendor/htm/"
install -m 0644 node_modules/animejs/LICENSE.md node_modules/animejs/dist/bundles/anime.esm.min.js "$target/vendor/animejs/"
if ! getent passwd telinha >/dev/null; then
    install -m 0644 ../telinha/deploy/telinha.sysusers.conf /etc/sysusers.d/telinha.conf
    systemd-sysusers /etc/sysusers.d/telinha.conf
fi
if [ ! -f /etc/polkit-1/rules.d/50-telinha-wifi.rules ]; then
    install -m 0644 ../telinha/deploy/50-telinha-wifi.rules /etc/polkit-1/rules.d/
fi
install -m 0644 deploy/telinha-cog-api.service deploy/telinha-cog.service /etc/systemd/system/
if [ "${1:-}" = "--dual" ]; then
    install -D -m 0644 deploy/dual-display.conf /etc/systemd/system/telinha-cog.service.d/dual-display.conf
fi
systemctl daemon-reload
