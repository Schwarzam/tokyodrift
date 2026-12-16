"""Run one kiosk window per output inside the dedicated Sway session."""
import json
import os
from pathlib import Path
import signal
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


def javascript_dashboard():
    # Both units share StateDirectory. Native layouts keep the lightweight Qt client.
    state = Path(os.getenv("STATE_DIRECTORY", "/var/lib/telinha-cog"))
    key = read_status(state / "runs/dashboard.txt")
    web = Path(__file__).resolve().parents[1] / "web"
    return (web / f"dash-{key}.js").is_file() and (web / f"dash-{key}.json").is_file()


def start(role, output, javascript=False):
    profile = "dashboard" if role == "dashboard" else "center"
    env = os.environ.copy()
    for key in ("XDG_DATA_HOME", "XDG_CACHE_HOME"):
        env[key] = str(Path(env[key]) / profile)
    previous = set(windows(sway("-t", "get_tree")))
    if role == "dashboard" and not javascript:
        env["QT_QPA_PLATFORM"] = "wayland"
        command = [sys.executable, str(Path(__file__).with_name("dashboard.py"))]
    else:
        url = os.getenv("TELINHA_UI_URL", "http://127.0.0.1:8765/")
        page = "driver.html" if role == "dashboard" else "?display=center"
        command = ["nice", "-n", "5", "dbus-run-session", "--", "cog", "-P", "wl",
                   "--webprocess-failure=exit", url.rstrip("/") + "/" + page]
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    try:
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
    except Exception:
        stop(proc)
        raise


def stop(proc):
    # Cog starts a private D-Bus session and several WebKit processes.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        proc.poll()


def active_outputs():
    return sorted(o["name"] for o in sway("-t", "get_outputs") if o["active"])


def read_status(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return "unknown"


def main():
    dash = os.getenv("TELINHA_DASH_OUTPUT", "HDMI-A-1")
    center = os.getenv("TELINHA_CENTER_OUTPUT", "HDMI-A-2")
    if dash == center:
        raise ValueError("Dashboard and center must use different outputs")
    clients = {}
    javascript = False
    retry = {}
    previous = None
    wifi = None
    next_report = 0
    try:
        while True:
            outputs = active_outputs()
            link = read_status("/sys/class/net/wlan0/operstate")
            if outputs != previous or link != wifi or time.monotonic() >= next_report:
                temp = read_status("/sys/class/thermal/thermal_zone0/temp")
                print(f"outputs={outputs} wlan0={link} cpu_millidegrees={temp}", flush=True)
                wifi = link
                next_report = time.monotonic() + 60
            if outputs != previous:
                previous = outputs
                time.sleep(1)
                continue
            requested = javascript_dashboard()
            if requested != javascript:
                if dash in clients:
                    stop(clients.pop(dash))
                javascript = requested
            for output, proc in list(clients.items()):
                if output not in outputs or proc.poll() is not None:
                    stop(proc)
                    del clients[output]
                    # Sway can move the unplugged screen's empty workspace onto the dash.
                    if output == center and dash in clients and dash in outputs:
                        sway(f"[pid={clients[dash].pid}] focus")
                    retry[output] = time.monotonic() + 2
            for output in (dash, center):
                if output not in outputs or output in clients or time.monotonic() < retry.get(output, 0):
                    continue
                role = "dashboard" if output == dash else "center"
                if output == center:
                    sway(f"input type:touch map_to_output {center}")
                try:
                    clients[output] = start(role, output, javascript)
                except (RuntimeError, TimeoutError, subprocess.CalledProcessError) as error:
                    print(f"{role} launch failed: {error}", file=sys.stderr)
                    retry[output] = time.monotonic() + 10
            time.sleep(2)
    finally:
        for proc in clients.values():
            stop(proc)


if __name__ == "__main__":
    try:
        main()
    finally:
        # systemd restarts the whole session if the supervisor fails.
        subprocess.run(["swaymsg", "exit"], check=False)
