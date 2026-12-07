import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager, suppress
from time import monotonic
from typing import Literal
from urllib.error import HTTPError
from urllib.parse import urlencode

from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import maps
from .telemetry_stream import TelemetryStream
from .network_status import wireless_status
from .hardware import Bluetooth, Gps, HardwareError, Wifi, ROOT, HELPERS, command

# The same hardware helpers serve the Qt and Cog frontends.
sys.path.insert(0, str(HELPERS))
from telemetry_sources import SharedDashTelemetry, SimulatedSpeeduino

demo = os.environ.get("TELINHA_COG_DEMO") == "1"
google_embed_key = os.environ.get("TELINHA_GOOGLE_EMBED_KEY", "").strip()
dash_file = os.environ.get("TELINHA_DASH_JSON")
source = SharedDashTelemetry(dash_file) if dash_file else SimulatedSpeeduino()
dash = TelemetryStream(source, simulation=dash_file is None)
gps = Gps()
bluetooth = Bluetooth()
wifi = Wifi()
lookups = {"search": -100, "route": -100}
demo_volume = {"level": 40, "muted": False}
volume_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_app):
    gps_task = asyncio.create_task(gps.run()) if not demo else None
    try:
        yield
    finally:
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
    result.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        f"connect-src 'self' {socket_scheme}://127.0.0.1:{port} {socket_scheme}://localhost:{port}; "
        + ("frame-src https://www.google.com; " if google_embed_key else "")
        + "frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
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


class RouteRequest(BaseModel):
    origin: tuple[float, float]
    destination: tuple[float, float]


class GoogleEmbedRequest(BaseModel):
    mode: Literal["view", "place", "directions"]
    query: str = Field(default="", max_length=160)
    origin: tuple[float, float] | None = None
    destination: tuple[float, float] | None = None


def map_point(point):
    if point is None or not (-85 <= point[0] <= 85 and -180 <= point[1] <= 180):
        raise HTTPException(422, "Choose a valid map point.")
    return f"{point[0]:.6f},{point[1]:.6f}"


@app.post("/api/map/google", dependencies=write)
def google_embed(form: GoogleEmbedRequest):
    if not google_embed_key:
        raise HTTPException(404, "Google Maps Embed is not configured.")
    params = {"key": google_embed_key}
    if form.mode == "place":
        query = form.query.strip()
        if not query:
            raise HTTPException(422, "Enter a place or address.")
        params["q"] = query
    elif form.mode == "directions":
        params.update(mode="driving", origin=map_point(form.origin),
                      destination=map_point(form.destination))
    else:
        lat, lon, zoom = maps.start_position()
        params.update(center=map_point((lat, lon)), zoom=zoom, maptype="roadmap")
    return {"url": f"https://www.google.com/maps/embed/v1/{form.mode}?{urlencode(params)}"}


@app.get("/api/health")
def health():
    return {"status": "ok", "demo": demo, "offlineMap": bool(maps.PACK),
            "mapStart": maps.start_position(), "googleEmbed": bool(google_embed_key)}


@app.get("/api/telemetry")
def telemetry():
    return dash.snapshot()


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


@app.get("/tiles/{z}/{x}/{y}.png")
def tile(z: int, x: int, y: int, request: Request):
    if not 0 <= z <= 19 or not (0 <= x < 1 << z and 0 <= y < 1 << z):
        raise HTTPException(404)
    validators = {key: request.headers[key] for key in ("If-None-Match", "If-Modified-Since")
                  if key in request.headers}
    try:
        status, body, headers = maps.tile(z, x, y, validators)
    except (OSError, ValueError):
        return Response(status_code=502)
    return Response(content=body, status_code=status, headers=headers)


for library, local_subdir in {
    "leaflet": "dist", "simple-keyboard": "build", "preact": "dist", "htm": "dist",
}.items():
    directory = ROOT / "vendor" / library
    if not directory.is_dir():
        directory = ROOT / "node_modules" / library / local_subdir
    app.mount("/vendor/" + library, StaticFiles(directory=directory), name=library)

app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="dashboard")
