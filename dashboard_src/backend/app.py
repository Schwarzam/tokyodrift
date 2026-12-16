import asyncio
import json
import os
import sqlite3
from contextlib import asynccontextmanager, closing, suppress
from pathlib import Path
from time import monotonic
from typing import Literal
from urllib.error import HTTPError

from anyio import CapacityLimiter, to_thread
from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import maps
from .cluster import Cluster
from .dash_input import DashInput
from .telemetry_stream import TelemetryStream
from .network_status import wireless_status
from .hardware import Bluetooth, Gps, HardwareError, Wifi, ROOT, command

from .simulation import SimulatedSpeeduino

demo = os.environ.get("TELINHA_COG_DEMO") == "1"
dash_file = os.environ.get("TELINHA_DASH_JSON")
source = DashInput(dash_file) if dash_file else SimulatedSpeeduino()
dash = TelemetryStream(source, simulation=dash_file is None)
state_dir = Path(os.environ.get("STATE_DIRECTORY", Path.home() / ".local/state/telinha-cog"))
cluster = Cluster(dash, ROOT / "web", state_dir / "runs")
gps = Gps()
bluetooth = Bluetooth()
wifi = Wifi()
lookups = {"search": -100, "route": -100}
demo_volume = {"level": 40, "muted": False}
volume_lock = asyncio.Lock()
# Base and traffic tiles share a budget independent of telemetry and controls.
tile_workers = CapacityLimiter(4)


@asynccontextmanager
async def lifespan(_app):
    gps_task = asyncio.create_task(gps.run()) if not demo else None
    try:
        yield
    finally:
        await cluster.stop()
        if gps_task:
            gps_task.cancel()
            with suppress(asyncio.CancelledError):
                await gps_task
        if bluetooth.task and not bluetooth.task.done():
            await bluetooth.answer("cancel")
            try:
                await asyncio.wait_for(asyncio.shield(bluetooth.task), timeout=5)
            except TimeoutError:
                bluetooth.task.cancel()
                with suppress(asyncio.CancelledError):
                    await bluetooth.task


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]"])


@app.middleware("http")
async def local_dashboard(request: Request, call_next):
    result = await call_next(request)
    result.headers["X-Content-Type-Options"] = "nosniff"
    port = request.url.port or (443 if request.url.scheme == "https" else 80)
    socket_scheme = "wss" if request.url.scheme == "https" else "ws"
    ancestors = "'self'" if demo else "'none'"
    result.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        f"connect-src 'self' {socket_scheme}://127.0.0.1:{port} {socket_scheme}://localhost:{port}; "
        + f"frame-ancestors {ancestors}; object-src 'none'; base-uri 'none'"
    )
    if not request.url.path.startswith("/tiles/"):
        result.headers["Cache-Control"] = "no-store"
    return result


@app.exception_handler(HardwareError)
async def hardware_error(_request: Request, error: HardwareError):
    return JSONResponse({"detail": str(error)}, status_code=503)


@app.exception_handler(TimeoutError)
async def timed_out(_request: Request, _error: TimeoutError):
    return JSONResponse({"detail": "The operation timed out."}, status_code=504)


def local_action(x_telinha_request: str | None = Header(default=None)):
    if x_telinha_request != "1":
        raise HTTPException(403, "Use the local Telinha controls.")


write = [Depends(local_action)]
app.include_router(cluster.routes(write))


class WifiJoin(BaseModel):
    id: str = Field(max_length=128)
    password: str = Field(max_length=128)


class BluetoothAddress(BaseModel):
    address: str = Field(max_length=17)


class PairAnswer(BaseModel):
    answer: Literal["yes", "no", "cancel"]


class MediaAction(BaseModel):
    action: Literal["Play", "Pause", "Next", "Previous"]


class SpeakerVolume(BaseModel):
    level: int = Field(ge=0, le=100, strict=True)


class SpeakerMute(BaseModel):
    muted: bool = Field(strict=True)


async def speaker_volume(change=None):
    async with volume_lock:
        if demo:
            if change:
                demo_volume.update(change)
            return demo_volume.copy()
        try:
            async with asyncio.timeout(8):
                reader, writer = await asyncio.open_unix_connection("/run/telinha-cog-volume.sock")
                try:
                    writer.write(json.dumps(change or {}).encode() + b"\n")
                    await writer.drain()
                    state = json.loads(await reader.readline())
                finally:
                    writer.close()
        except (OSError, TimeoutError, ValueError) as exc:
            raise HardwareError("Speaker volume is unavailable.") from exc
        if "error" in state:
            raise HardwareError(state["error"])
        return state


@app.get("/api/speaker-volume")
async def get_speaker_volume():
    return await speaker_volume()


@app.post("/api/speaker-volume", dependencies=write)
async def set_speaker_volume(form: SpeakerVolume):
    return await speaker_volume({"level": form.level})


@app.post("/api/speaker-volume/mute", dependencies=write)
async def set_speaker_mute(form: SpeakerMute):
    return await speaker_volume({"muted": form.muted})


class AddressSearch(BaseModel):
    query: str = Field(min_length=3, max_length=160)


class SavedPlace(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=500)
    point: tuple[float, float]


class RouteRequest(BaseModel):
    origin: tuple[float, float]
    destination: tuple[float, float]


@app.get("/api/health")
def health():
    return {"status": "ok", "demo": demo, "offlineMap": bool(maps.PACK),
            "mapStart": maps.start_position(),
            "hereTraffic": bool(maps.HERE_KEY)}


@app.get("/api/telemetry")
def telemetry():
    return cluster.frame()


@app.websocket("/ws/telemetry")
async def telemetry_socket(socket: WebSocket):
    await dash.stream(socket)


@app.get("/api/gps")
def position():
    return {"position": None, "status": "No GPS in demo mode"} if demo else gps.snapshot()


async def _wireless_link_status():
    try:
        from dbus import DBusException
    except ImportError:
        return None
    try:
        return await asyncio.to_thread(wireless_status)
    except DBusException:
        return None


@app.get("/api/network")
async def network():
    if demo:
        return {"wifi": [{"interface": "wlan0", "ssid": "Demo Wi-Fi", "connected": True,
                          "connecting": False}], "ipv4": [{"interface": "wlan0",
                          "address": "192.0.2.42", "wifi": True}], "status": "Wi-Fi connected"}

    (_, output), wireless = await asyncio.gather(
        command("ip", "-j", "-4", "address", "show", "up", timeout=4),
        _wireless_link_status(),
    )
    radios = wireless["interfaces"] if wireless else {}
    ipv4 = [{"interface": interface["ifname"], "address": address["local"],
             "wifi": interface["ifname"] in radios}
            for interface in json.loads(output or "[]")
            if interface["ifname"] != "lo" for address in interface.get("addr_info", [])
            if address.get("local")]
    ipv4.sort(key=lambda record: (not record["wifi"], record["interface"], record["address"]))
    if wireless is None:
        status = "Wi-Fi status unavailable"
    elif not wireless["powered"]:
        status = "Wi-Fi is off"
    elif not radios:
        status = "No Wi-Fi adapter found"
    elif any(link["connected"] for link in radios.values()):
        status = "Wi-Fi connected"
    elif any(link["connecting"] for link in radios.values()):
        status = "Connecting to Wi-Fi"
    else:
        status = "Wi-Fi disconnected"
    return {"wifi": [{"interface": name, **link} for name, link in radios.items()],
            "ipv4": ipv4, "status": status}


@app.post("/api/wifi/scan", dependencies=write)
async def wifi_scan():
    if demo:
        return [{"id": "demo", "ssid": "Example Hotspot", "strength": 90,
                 "mode": "wpa-psk", "active": False}]
    return await wifi.scan()


@app.post("/api/wifi/join", dependencies=write)
async def wifi_join(form: WifiJoin):
    if not demo:
        await wifi.join(form.id, form.password)
    return {"status": "Demo connection" if demo else "Connected"}


@app.get("/api/bluetooth")
async def bluetooth_state():
    if demo:
        return {**bluetooth.state(), "powered": True, "audioSink": True,
                "connection": {"name": "Demo phone", "title": "Spotify", "artist": "",
                               "playback": "paused", "audioConnected": True,
                               "streaming": False, "mediaControls": True,
                               "positionMs": 62000, "durationMs": 208000}}
    return await bluetooth.live_state()


@app.get("/api/bluetooth/devices")
async def bluetooth_devices():
    return [{"name": "Demo phone", "address": "02:00:00:00:00:01",
             "connected": True, "audioConnected": True}] if demo else await bluetooth.devices()


@app.post("/api/bluetooth/pair", dependencies=write)
async def bluetooth_pair():
    if demo:
        return {"status": "Pairing needs a Linux Bluetooth adapter."}
    await bluetooth.start()
    return bluetooth.state()


@app.post("/api/bluetooth/answer", dependencies=write)
async def bluetooth_answer(form: PairAnswer):
    await bluetooth.answer(form.answer)
    return bluetooth.state()


@app.post("/api/bluetooth/connect", dependencies=write)
async def bluetooth_connect(form: BluetoothAddress):
    return {"status": "Demo connection" if demo else await bluetooth.reconnect(form.address)}


@app.post("/api/bluetooth/media", dependencies=write)
async def bluetooth_media(form: MediaAction):
    return {"status": "Demo control" if demo else await bluetooth.media(form.action)}


def throttle(name):
    now = monotonic()
    if now - lookups[name] < 1:
        raise HTTPException(429, "Try again in a second.")
    lookups[name] = now


async def online(function, *args):
    try:
        return await asyncio.to_thread(function, *args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        detail = "No driving route found." if isinstance(error, HTTPError) and error.code == 400 else (
            "Map service unavailable. Check your internet connection and try again.")
        raise HTTPException(502, detail) from error


@app.post("/api/map/search", dependencies=write)
async def search(form: AddressSearch):
    query = form.query.strip()
    if len(query) < 3:
        raise HTTPException(422, "Enter at least three characters.")
    throttle("search")
    return await online(maps.search, query)


@app.post("/api/map/route", dependencies=write)
async def route(form: RouteRequest):
    for lat, lon in (form.origin, form.destination):
        if not (-85 <= lat <= 85 and -180 <= lon <= 180):
            raise HTTPException(422, "Invalid location.")
    throttle("route")
    return await online(maps.route, form.origin, form.destination)


def places_db():
    directory = Path(os.environ.get("STATE_DIRECTORY", Path.home() / ".local/state/telinha-cog"))
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "places.sqlite3")
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS places (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, label TEXT NOT NULL,
            lat REAL NOT NULL, lon REAL NOT NULL)""")
    except sqlite3.Error:
        db.close()
        raise
    return db


@app.get("/api/map/places")
def saved_places():
    with closing(places_db()) as db:
        return [{"name": name, "label": label, "point": [lat, lon]}
                for name, label, lat, lon in db.execute(
                    "SELECT name, label, lat, lon FROM places ORDER BY id != 'home', id")]


@app.post("/api/map/places", dependencies=write)
def save_place(place: SavedPlace):
    name, label = place.name.strip(), place.label.strip()
    lat, lon = place.point
    if not name or not label or not (-85 <= lat <= 85 and -180 <= lon <= 180):
        raise HTTPException(422, "Enter a place name and valid location.")
    if name.casefold() == "home":
        name = "Home"
    with closing(places_db()) as db, db:
        db.execute("""INSERT INTO places VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET name=excluded.name, label=excluded.label,
            lat=excluded.lat, lon=excluded.lon""", (name.casefold(), name, label, lat, lon))
    return {"name": name, "label": label, "point": [lat, lon]}


@app.get("/tiles/{z}/{x}/{y}.png")
async def tile(z: int, x: int, y: int, request: Request):
    if not 0 <= z <= 19 or not (0 <= x < 1 << z and 0 <= y < 1 << z):
        raise HTTPException(404)
    validators = {key: request.headers[key] for key in ("If-None-Match", "If-Modified-Since")
                  if key in request.headers}
    try:
        status, body, headers = await to_thread.run_sync(
            maps.tile, z, x, y, validators, limiter=tile_workers)
    except (OSError, ValueError):
        return Response(status_code=502)
    return Response(content=body, status_code=status, headers=headers)


@app.get("/traffic/{z}/{x}/{y}.png")
async def traffic_tile(z: int, x: int, y: int):
    headers = {"Cache-Control": "no-store"}
    if not maps.HERE_KEY or not 8 <= z <= 19 or not (0 <= x < 1 << z and 0 <= y < 1 << z):
        return Response(status_code=404, headers=headers)
    try:
        image = await to_thread.run_sync(maps.traffic_tile, z, x, y, limiter=tile_workers)
    except OSError as error:
        if isinstance(error, HTTPError):
            error.close()
        return Response(status_code=502, headers=headers)
    except ValueError:
        return Response(status_code=502, headers=headers)
    return Response(content=image, media_type="image/png", headers=headers)


for library, local_subdir in {
    "animejs": "dist/bundles",
    "leaflet": "dist", "simple-keyboard": "build", "preact": "dist", "htm": "dist",
}.items():
    directory = ROOT / "vendor" / library
    if not directory.is_dir():
        directory = ROOT / "node_modules" / library / local_subdir
    app.mount("/vendor/" + library, StaticFiles(directory=directory), name=library)

app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="dashboard")
