#!/bin/sh
# Run after PipeWire has been enabled for the user who owns the speakers.
set -eu
cd "$(dirname "$0")"
audio_user=${1:-${SUDO_USER:-}}
if [ "$(id -u)" -ne 0 ] || [ -z "$audio_user" ]; then
    printf '%s\n' "Run sudo sh deploy/enable-volume.sh as the Pi audio user." >&2
    exit 1
fi
audio_uid=$(id -u "$audio_user")
test "$audio_uid" -ne 0
test -S "/run/user/$audio_uid/pipewire-0"
getent group telinha >/dev/null
install -D -m 0644 speaker_volume.py /opt/telinha-cog/deploy/speaker_volume.py
install -m 0644 telinha-cog-volume.socket telinha-cog-volume@.service /etc/systemd/system/
install -d /etc/systemd/system/telinha-cog-volume@.service.d
printf '[Service]\nUser=%s\nEnvironment=XDG_RUNTIME_DIR=/run/user/%s\n' "$audio_uid" "$audio_uid" \
    > /etc/systemd/system/telinha-cog-volume@.service.d/50-audio-user.conf
systemctl daemon-reload
systemctl enable --now telinha-cog-volume.socket
