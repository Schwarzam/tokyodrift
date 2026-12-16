"""Driver display selection and local run capture, independent of browser lifetime."""
import asyncio
import json
import re
from time import monotonic, time

from fastapi import APIRouter, HTTPException

FIELDS = ("speed", "rpm", "analog_temp", "digital_temp", "throttle", "fuel")
MAX_SECONDS = 3600


def layouts(folder):
    result = {}
    for path in sorted(folder.glob("dash-*.json")):
        try:
            if not re.fullmatch(r"[a-z0-9_-]+", path.stem[5:]):
                continue
            spec = json.loads(path.read_text())
            if not isinstance(spec["name"], str) or not spec["name"].strip():
                continue
            if path.with_suffix(".js").is_file():
                if re.fullmatch("#[0-9a-fA-F]{6}", spec["accent"]):
                    result[path.stem[5:]] = dict(spec, module="/" + path.with_suffix(".js").name)
                continue
            if not all(re.fullmatch("#[0-9a-fA-F]{6}", spec[k]) for k in ("accent", "digits", "background")):
                continue
            if sorted(spec["gauges"]) != sorted(FIELDS[2:]):
                continue
            limits = dict(tachRise=160, speedX=860, rpmX=1000, lampsX=992, lampsY=244)
            if any(type(spec[k]) is not int or not 0 <= spec[k] <= limit for k, limit in limits.items()):
                continue
            result[path.stem[5:]] = dict(spec, module="/instruments.js")
        except (KeyError, TypeError, ValueError, OSError):
            continue
    return result


class Cluster:
    def __init__(self, source, web, directory):
        self.source = source
        self.directory = directory
        self.selection = directory / "dashboard.txt"
        self.layouts = layouts(web)
        try:
            selected = self.selection.read_text().strip()
        except OSError:
            selected = ""
        default = "s2000" if "s2000" in self.layouts else next(iter(self.layouts), None)
        self.current = selected if selected in self.layouts else default
        self.task = None
        self.lock = asyncio.Lock()
        self.stop_event = asyncio.Event()
        self.error = None
        self.router = APIRouter()

    def frame(self):
        return dict(self.source.snapshot(), layout=self.layouts.get(self.current), recording=self.active)

    @property
    def active(self):
        return self.task is not None and not self.task.done()

    def select(self, key):
        if key not in self.layouts:
            raise HTTPException(404, "Unknown dashboard.")
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.selection.with_suffix(".tmp")
        tmp.write_text(key)
        tmp.replace(self.selection)
        self.current = key

    def history(self):
        runs = []
        for path in sorted(self.directory.glob("*.jsonl"), reverse=True):
            if not path.stem.isnumeric() or (self.active and path == self.path):
                continue
            with path.open() as stream:
                try:
                    runs.append(json.loads(stream.readline()))
                except ValueError:
                    continue
        return runs

    def state(self):
        return dict(current=self.current, layouts=self.layouts, simulation=self.source.simulation,
                    recording=self.active, error=self.error, runs=self.history())

    async def start(self):
        if self.active:
            raise HTTPException(409, "Already recording.")
        self.error = None
        self.directory.mkdir(parents=True, exist_ok=True)
        started = int(time() * 1000)
        self.path = self.directory / f"{started}.jsonl"
        with self.path.open("x") as stream:
            stream.write(json.dumps(dict(id=started, simulation=self.source.simulation)) + "\n")
        self.stop_event.clear()
        self.task = asyncio.create_task(self.capture())

    async def stop(self):
        self.stop_event.set()
        if self.task:
            await self.task

    async def capture(self):
        start = monotonic()
        next_flush = start + 1
        try:
            with self.path.open("a") as stream:
                while True:
                    tick = monotonic()
                    frame = await asyncio.to_thread(self.source.snapshot)
                    stream.write(json.dumps([round(tick-start, 3), frame["reading"]]) + "\n")
                    if tick >= next_flush:
                        stream.flush()
                        next_flush = tick + 1
                    if tick-start >= MAX_SECONDS or self.stop_event.is_set():
                        break
                    try:
                        await asyncio.wait_for(self.stop_event.wait(), max(.001, tick + .1 - monotonic()))
                    except asyncio.TimeoutError:
                        pass
        except OSError:
            self.error = "Recording interrupted. Check available storage."

    def plot(self, run: int):
        path = self.directory / f"{run}.jsonl"
        if not path.exists() or (self.active and self.path == path):
            raise HTTPException(404, "Run unavailable.")
        rows = []
        with path.open() as stream:
            next(stream, None)
            for line in stream:
                try:
                    t, reading = json.loads(line)
                except ValueError:
                    break  # An interrupted recording may end in a partial line.
                rows.append([t, *((reading or {}).get(k) for k in FIELDS)])
        # Retain extrema and gaps for each channel without sending a full hour to Cog.
        if len(rows) > 4800:
            stride = (len(rows) + 299) // 300
            keep = {0, len(rows)-1}
            for offset in range(0, len(rows), stride):
                group = range(offset, min(offset+stride, len(rows)))
                for col in range(1, len(FIELDS)+1):
                    valid = [i for i in group if rows[i][col] is not None]
                    if valid:
                        keep.add(min(valid, key=lambda i: rows[i][col]))
                        keep.add(max(valid, key=lambda i: rows[i][col]))
                    if len(valid) < len(group):
                        keep.add(next(i for i in group if rows[i][col] is None))
            rows = [rows[i] for i in sorted(keep)]
        return dict(fields=FIELDS, rows=rows)

    def routes(self, write):
        @self.router.get("/api/cluster")
        def status():
            return self.state()

        @self.router.post("/api/cluster/layout/{key}", dependencies=write)
        async def choose(key: str):
            async with self.lock:
                await asyncio.to_thread(self.select, key)
                return await asyncio.to_thread(self.state)

        @self.router.post("/api/cluster/record/{action}", dependencies=write)
        async def record(action: str):
            async with self.lock:
                if action == "start":
                    await self.start()
                elif action == "stop":
                    await self.stop()
                else:
                    raise HTTPException(404)
                return await asyncio.to_thread(self.state)

        self.router.add_api_route("/api/cluster/runs/{run}", self.plot)
        return self.router
