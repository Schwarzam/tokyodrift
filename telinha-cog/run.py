"""Start a local, hardware-free dual-display development server."""
import argparse
import os
from pathlib import Path
import webbrowser

import uvicorn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", action="store_true", required=True)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not any((root / name / "preact").is_dir() for name in ("vendor", "node_modules")):
        parser.error("Install browser libraries with npm ci --ignore-scripts or use the developer ZIP.")
    os.environ["TELINHA_COG_DEMO"] = "1"
    os.environ.pop("TELINHA_DASH_JSON", None)
    os.environ["STATE_DIRECTORY"] = str(root / ".simulation")
    url = f"http://127.0.0.1:{args.port}/simulation.html"

    class Simulator(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                print(f"Both displays: {url}", flush=True)
                if not args.no_browser:
                    import asyncio
                    asyncio.get_running_loop().run_in_executor(None, webbrowser.open, url)

    Simulator(uvicorn.Config("backend.app:app", host="127.0.0.1", port=args.port,
                             ws="wsproto", access_log=False)).run()


if __name__ == "__main__":
    main()
