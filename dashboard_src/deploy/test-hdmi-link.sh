#!/bin/sh
# Run as the kiosk user in a transient service so a dropped SSH link is harmless.
set -eu
export XDG_RUNTIME_DIR=/run/telinha-cog
for socket in "$XDG_RUNTIME_DIR"/sway-ipc.*.sock; do
    if [ -S "$socket" ]; then export SWAYSOCK="$socket"; break; fi
done
: "${SWAYSOCK:?No kiosk socket found}"
gateway=$(ip -4 route show default dev wlan0 | awk '/via/{print $3; exit}')
: "${gateway:?No Wi-Fi gateway}"
output=HDMI-A-2
active() {
    swaymsg -r -t get_outputs | python3 -c '
import json,sys
sys.exit(not any(o["name"] == sys.argv[1] and o["active"] for o in json.load(sys.stdin)))' "$output"
}
measure() {
    echo "Phase $1"
    # A stalled Wi-Fi driver can delay a multi-packet ping for over a minute.
    # Bound each attempt independently and keep the display schedule separate.
    for attempt in $(seq 1 "$2"); do
        (
            result=lost
            if timeout -k 0.2 0.9 ping -n -I wlan0 -c 1 -W 1 "$gateway" >/dev/null 2>&1; then
                result=ok
            fi
            echo "phase=$1 probe=$attempt router=$result"
        ) &
        sleep 1
    done
}
restore() {
    swaymsg "output $output power on" || { sleep 1; swaymsg "output $output power on"; }
}
echo "Waiting up to 5 minutes for HDMI 2"
for attempt in $(seq 1 150); do
    if active; then break; fi
    sleep 2
done
active || exit 1
sleep 6
measure on 10
active || exit 1
trap restore EXIT
trap 'exit 1' INT TERM HUP
swaymsg "output $output power off"
sleep 3
measure blanked 30
restore
trap - EXIT INT TERM HUP
sleep 3
measure restored 10
wait
echo "Test finished"
