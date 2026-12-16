"""Run one kiosk window per output inside the dedicated Sway session."""
import json
import os
from pathlib import Path
import subprocess
import time
import sys


def sway(*args):
    return json.loads(subprocess.check_output(["swaymsg", "-r", *args]))


def windows(node):
    if node.get("pid"):
        yield node["pid"]
    for child in node["nodes"] + node["floating_nodes"]:
        yield from windows(child)


def start(role, output):
    profile = "dashboard" if role == "dashboard" else "center"
    env = os.environ.copy()
    for key in ("XDG_DATA_HOME", "XDG_CACHE_HOME"):
        env[key] = str(Path(env[key]) / profile)
    previous = set(windows(sway("-t", "get_tree")))
    if role == "dashboard":
        env["QT_QPA_PLATFORM"] = "wayland"
        command = [sys.executable, str(Path(__file__).with_name("dashboard.py"))]
    else:
        url = os.getenv("TELINHA_UI_URL", "http://127.0.0.1:8765/")
        command = ["dbus-run-session", "--", "cog", "-P", "wl",
                   "--webprocess-failure=exit", url + "?display=" + role]
    proc = subprocess.Popen(command, env=env)
    for _ in range(200):
        if proc.poll() is not None:
            raise RuntimeError(f"{role} exited during startup")
        new = set(windows(sway("-t", "get_tree"))) - previous
        if new:
            target = f"[pid={new.pop()}]"
            sway(f"{target} move container to output {output}")
            sway(f"{target} fullscreen enable")
            return proc
        time.sleep(.15)
    raise TimeoutError(role)


def active_outputs():
    return sorted(o["name"] for o in sway("-t", "get_outputs") if o["active"])


def main():
    outputs = active_outputs()
    dash = os.getenv("TELINHA_DASH_OUTPUT", "HDMI-A-1")
    center = os.getenv("TELINHA_CENTER_OUTPUT", "HDMI-A-2")
    if len(outputs) == 1:
        sway(f"input type:touch map_to_output {outputs[0]}")
        clients = [start("dashboard" if outputs[0] == dash else "single", outputs[0])]
    elif dash != center and {dash, center} <= set(outputs):
        sway(f"input type:touch map_to_output {center}")
        clients = [start("dashboard", dash), start("center", center)]
    else:
        raise RuntimeError(f"Check display assignments for {outputs}")
    while all(client.poll() is None for client in clients):
        time.sleep(3)
        if active_outputs() != outputs:
            time.sleep(2)
            if active_outputs() != outputs:
                return


if __name__ == "__main__":
    try:
        main()
    finally:
        # systemd restarts the whole session if a browser fails.
        subprocess.run(["swaymsg", "exit"], check=False)
