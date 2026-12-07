#!/bin/sh
# Update an already provisioned Telinha Pi.
set -eu
cd "$(dirname "$0")/.."

if [ "$(id -u)" -ne 0 ]; then
    printf '%s\n' "Run this script with sudo from the Pi terminal." >&2
    exit 1
fi

if [ -f .env ]; then
    /usr/bin/python3 - <<'PY'
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

config = Path("/etc/default/telinha")
setting = "TELINHA_GOOGLE_MAPS_KEY"
prefix = setting + "="
key_line = next((line.strip() for line in Path(".env").read_text().splitlines()
                 if line.strip().startswith(prefix) and line.strip()[len(prefix):].strip()), None)
if key_line:
    existing = config.read_text().splitlines() if config.exists() else []
    settings = [line for line in existing if line.split("=", 1)[0].strip() != setting]
    with NamedTemporaryFile(mode="w", dir=config.parent, delete=False) as stream:
        stream.write("\n".join([*settings, key_line]) + "\n")
    os.replace(stream.name, config)
PY
fi

install -d /opt/telinha/src/telinha/qml
install -m 0644 main.py /opt/telinha/main.py
install -m 0644 src/telinha/*.py /opt/telinha/src/telinha/
install -m 0644 src/telinha/qml/*.qml /opt/telinha/src/telinha/qml/
install -m 0644 deploy/telinha.service /etc/systemd/system/
systemctl daemon-reload
systemctl restart telinha.service
systemctl show telinha.service -p ActiveState -p SubState -p MainPID
systemctl is-active --quiet telinha.service
