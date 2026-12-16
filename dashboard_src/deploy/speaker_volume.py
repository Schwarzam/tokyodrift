"""Read or adjust the default sink in the PipeWire user's session."""
import json
import subprocess
import sys


def wpctl(*args):
    return subprocess.run(
        ["/usr/bin/wpctl", *args], capture_output=True, text=True, check=True, timeout=3
    ).stdout


def handle(request):
    sink = "@DEFAULT_AUDIO_SINK@"
    if request:
        if set(request) == {"level"} and type(request["level"]) is int and 0 <= request["level"] <= 100:
            command = ["set-volume", sink, f"{request['level']}%"]
        elif set(request) == {"muted"} and type(request["muted"]) is bool:
            command = ["set-mute", sink, str(int(request["muted"]))]
        else:
            raise ValueError("Invalid volume request")
        wpctl(*command)
    _, level, *flags = wpctl("get-volume", sink).split()
    return {"level": round(float(level) * 100), "muted": "[MUTED]" in flags}


if __name__ == "__main__":
    try:
        request = json.loads(sys.stdin.buffer.readline(128))
        if not isinstance(request, dict):
            raise ValueError("Invalid volume request")
        print(json.dumps(handle(request)))
    except (OSError, subprocess.SubprocessError, ValueError):
        print('{"error": "Speaker volume is unavailable."}')
