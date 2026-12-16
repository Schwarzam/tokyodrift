#!/bin/sh
# Run locally so loss of SSH doesn't interrupt the capture.
set -u
while :; do
    output=$(cat /sys/class/drm/card*-HDMI-A-2/status 2>/dev/null)
    temp=$(cat /sys/class/thermal/thermal_zone0/temp)
    power=$(vcgencmd get_throttled 2>/dev/null || echo unavailable)
    link=$(iw dev wlan0 link | awk '/Not connected/{print "offline"} /freq:|signal:/{printf "%s%s ",$1,$2}')
    gateway=$(ip -4 route show default dev wlan0 | awk '/via/{print $3; exit}')
    result=no_route
    if [ -n "$gateway" ]; then
        if ping -n -I wlan0 -c 1 -W 1 "$gateway" >/dev/null 2>&1; then
            result=ok
        else
            result=lost
        fi
    fi
    printf 'HDMI2=%s router=%s %s temp_mC=%s %s\n' "$output" "$result" "$link" "$temp" "$power"
    sleep 2
done
