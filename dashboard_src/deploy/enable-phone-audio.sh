#!/bin/sh
# Run as the local user whose PipeWire session owns the physical audio outputs.
set -eu
cd "$(dirname "$0")"
audio_user=${1:-${SUDO_USER:-}}
if [ "$(id -u)" -ne 0 ] || [ -z "$audio_user" ] || [ "$audio_user" = root ]; then
    printf '%s\n' "Run sudo sh deploy/enable-phone-audio.sh from the Pi audio user's terminal." >&2
    exit 1
fi
audio_home=$(getent passwd "$audio_user" | cut -d: -f6)
audio_uid=$(id -u "$audio_user")
test -d "$audio_home"
runuser -u "$audio_user" -- install -D -m 0644 60-telinha-bluetooth.conf \
    "$audio_home/.config/wireplumber/wireplumber.conf.d/60-telinha-bluetooth.conf"
loginctl enable-linger "$audio_user"
systemctl start "user@$audio_uid.service"
audio_runtime="/run/user/$audio_uid"
runuser -u "$audio_user" -- env XDG_RUNTIME_DIR="$audio_runtime" \
    DBUS_SESSION_BUS_ADDRESS="unix:path=$audio_runtime/bus" \
    systemctl --user enable --now pipewire.socket wireplumber.service
runuser -u "$audio_user" -- env XDG_RUNTIME_DIR="$audio_runtime" \
    DBUS_SESSION_BUS_ADDRESS="unix:path=$audio_runtime/bus" \
    systemctl --user restart wireplumber.service
sh enable-volume.sh "$audio_user"
