from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

deadline = monotonic() + 15
while monotonic() < deadline:
    try:
        with urlopen("http://127.0.0.1:8765/api/health", timeout=2) as response:
            if response.status == 200:
                raise SystemExit(0)
    except (URLError, TimeoutError):
        sleep(0.35)
raise SystemExit("Telinha Cog API did not start")
