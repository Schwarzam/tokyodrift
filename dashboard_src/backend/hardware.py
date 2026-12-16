import asyncio
import json
import os
import re
import sys
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
HELPERS = Path(os.environ.get("TELINHA_HELPERS", ROOT / "shared"))
if not HELPERS.is_dir():
    HELPERS = ROOT.parent / "telinha" / "src" / "telinha"
ADDRESS = re.compile(r"(?:[\dA-F]{2}:){5}[\dA-F]{2}", re.IGNORECASE)


class HardwareError(Exception):
    pass


async def command(*args, payload=None, timeout=40):
    try:
        process = await asyncio.create_subprocess_exec(
            *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError as exc:
        raise HardwareError("The required system tool is unavailable.") from exc
    try:
        output, _ = await asyncio.wait_for(process.communicate(payload), timeout)
    except (TimeoutError, asyncio.CancelledError):
        if process.returncode is None:
            process.kill()
            await process.wait()
        raise
    return process.returncode, output.decode(errors="replace")


class Wifi:
    def __init__(self):
        self.networks = []
        self.lock = asyncio.Lock()

    async def _call(self, action, payload=None):
        async with self.lock:
            code, raw = await command(sys.executable, str(HELPERS / "wifi_backend.py"), action,
                                      payload=json.dumps(payload).encode() if payload else None,
                                      timeout=55)
            try:
                result = json.loads(raw) if code == 0 else {}
            except ValueError:
                result = {}
            if result.get("error") or not result:
                raise HardwareError(result.get("error") or "Check NetworkManager and python3-dbus.")
            return result

    async def scan(self):
        result = await self._call("scan")
        self.networks = result["networks"]
        return [{"id": network["path"], "ssid": network["ssid"], "mode": network["mode"],
                 "active": network["active"], "strength": network["strength"]}
                for network in self.networks]

    async def join(self, network_id, password):
        selected = next((network for network in self.networks if network["path"] == network_id), None)
        if selected is None:
            raise HardwareError("Scan again and choose a visible network.")
        await self._call("connect", {"path": selected["path"], "radio": selected["radio"],
                                     "password": password})


class Bluetooth:
    def __init__(self):
        self.process = None
        self.task = None
        self.status = "Ready to pair"
        self.confirmation = None
        self.visible = False
        self.lock = asyncio.Lock()
        self._preferred = None
        self._snapshot = None
        self._snapshot_at = 0

    async def _read_bluez(self, refresh=False):
        if not refresh and self._snapshot is not None and monotonic() - self._snapshot_at < 1:
            return self._snapshot
        try:
            from .bluetooth_bus import inventory
            from dbus import DBusException
        except ImportError as exc:
            raise HardwareError("Bluetooth requires python3-dbus on the Pi.") from exc
        try:
            self._snapshot = await asyncio.to_thread(inventory)
        except DBusException as exc:
            raise HardwareError("BlueZ is unavailable. Check the Bluetooth service.") from exc
        self._snapshot_at = monotonic()
        return self._snapshot

    def _connected(self, inventory):
        connected = [device for device in inventory["devices"] if device["connected"]]
        return (next((device for device in connected if device["streaming"]), None)
                or next((device for device in connected if device["audioConnected"]), None)
                or next((device for device in connected if device["address"] == self._preferred), None)
                or next((device for device in connected if device["player"] or device["controller"]), None)
                or next((device for device in connected if device["mediaCandidate"]), None))

    async def live_state(self):
        inventory = await self._read_bluez()
        device = self._connected(inventory)
        link = ({key: device[key] for key in ("name", "title", "artist", "playback", "audioConnected",
                                             "streaming", "positionMs", "durationMs")}
                if device else None)
        if link:
            link["mediaControls"] = bool(device["player"] or device["controller"])
        return {**self.state(), "powered": inventory["powered"], "audioSink": inventory["audioSink"],
                "connection": link}

    async def devices(self):
        inventory = await self._read_bluez()
        return [{key: device[key] for key in ("address", "name", "connected", "audioConnected")}
                for device in inventory["devices"]]

    async def start(self):
        async with self.lock:
            if self.process is not None:
                return
            try:
                self.process = await asyncio.create_subprocess_exec(
                    sys.executable, str(HELPERS / "bluetooth_agent.py"), "discoverable",
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL)
            except OSError as exc:
                raise HardwareError("Could not start the Bluetooth pairing agent.") from exc
            self.status = "Turning on discovery…"
            self.task = asyncio.create_task(self._monitor(self.process))

    async def _monitor(self, process):
        try:
            async with asyncio.timeout(105):
                while line := await process.stdout.readline():
                    event = json.loads(line)
                    kind, value = event["kind"], event["value"]
                    if kind == "visible":
                        self.visible = True
                        self.status = f"Select {value} on your phone (90 seconds)."
                    elif kind == "confirm":
                        self.confirmation = value
                        self.status = "Confirm the pairing request on both screens."
                    elif kind == "dismiss":
                        self.confirmation = None
                    else:
                        self.status = value
                if await process.wait() and self.status == "Turning on discovery…":
                    self.status = "Pairing helper failed. Check BlueZ and python3-dbus."
        except (TimeoutError, ValueError):
            self.status = "Pairing stopped."
        finally:
            if process.returncode is None:
                process.terminate()
                await process.wait()
            self.process = None
            self.visible = False
            self.confirmation = None

    async def answer(self, answer):
        if self.process and self.process.returncode is None:
            if answer != "cancel" and not self.confirmation:
                return
            try:
                self.process.stdin.write((answer + "\n").encode())
                await self.process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.confirmation = None

    async def reconnect(self, address):
        if not ADDRESS.fullmatch(address):
            raise HardwareError("Select a previously paired device.")
        inventory = await self._read_bluez(refresh=True)
        device = next((item for item in inventory["devices"]
                       if item["address"].upper() == address.upper()), None)
        if not device or device["blocked"]:
            raise HardwareError("Select a previously paired device.")
        from dbus import Boolean, DBusException
        from .bluetooth_bus import AUDIO_SOURCE, DEVICE, PROPERTIES, invoke

        try:
            if device["mediaCandidate"]:
                if not inventory["audioSink"]:
                    raise HardwareError("The Pi is not advertising Bluetooth audio.")
                if not device["trusted"]:
                    await asyncio.to_thread(invoke, device["path"], PROPERTIES, "Set",
                                            DEVICE, "Trusted", Boolean(True, variant_level=1))
                if not device["audioConnected"]:
                    await asyncio.to_thread(invoke, device["path"], DEVICE, "ConnectProfile", AUDIO_SOURCE)
            elif not device["connected"]:
                await asyncio.to_thread(invoke, device["path"], DEVICE, "Connect")
        except DBusException as exc:
            snapshot = await self._read_bluez(refresh=True)
            flag = "audioConnected" if device["mediaCandidate"] else "connected"
            if not any(item["address"] == device["address"] and item[flag] for item in snapshot["devices"]):
                if device["mediaCandidate"]:
                    raise HardwareError("Music audio did not connect. Open Bluetooth settings on your phone and try again.") from exc
                raise HardwareError("The device did not accept the Bluetooth connection.") from exc
        self._preferred = device["address"]
        self._snapshot = None
        if device["mediaCandidate"]:
            return "Select the Pi as the audio output on your phone."
        return "Bluetooth link connected."

    async def media(self, action):
        device = self._connected(await self._read_bluez(refresh=True))
        if not device:
            raise HardwareError("Connect your phone first.")
        from dbus import DBusException
        from .bluetooth_bus import CONTROL, PLAYER, invoke

        if not device["player"] and not device["controller"]:
            raise HardwareError("Open Spotify on the phone and select the Pi as the media output.")
        path = device["player"] or device["path"]
        interface = PLAYER if device["player"] else CONTROL
        try:
            await asyncio.to_thread(invoke, path, interface, action)
        except DBusException as exc:
            if interface == PLAYER and device["controller"]:
                try:
                    await asyncio.to_thread(invoke, device["path"], CONTROL, action)
                except DBusException:
                    raise HardwareError("The phone did not accept the playback command.") from exc
            else:
                raise HardwareError("The phone did not accept the playback command.") from exc
        self._snapshot = None
        return f"{action} sent to {device['name']}"

    def state(self):
        return {"busy": self.process is not None, "visible": self.visible,
                "status": self.status, "confirmation": self.confirmation}


class Gps:
    def __init__(self):
        self.position = None
        self.last_fix = 0
        self.status = "GPS service unavailable"

    def snapshot(self):
        if self.position and monotonic() - self.last_fix <= 8:
            return {"position": self.position, "status": "GPS fix"}
        return {"position": None, "status": self.status}

    async def run(self):
        while True:
            writer = None
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection("127.0.0.1", 2947), timeout=3)
                writer.write(b'?WATCH={"enable":true,"json":true};\n')
                await writer.drain()
                self.status = "Checking GPS receiver"
                while line := await asyncio.wait_for(reader.readline(), timeout=15):
                    try:
                        report = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(report, dict):
                        continue
                    if report.get("class") == "DEVICES":
                        self.status = ("Waiting for GPS fix" if report.get("devices")
                                       else "No GPS receiver detected")
                    if report.get("class") == "TPV":
                        self.status = "Waiting for GPS fix"
                        lon, lat = report.get("lon"), report.get("lat")
                        if (report.get("mode", 0) >= 2 and isinstance(lon, (int, float))
                                and isinstance(lat, (int, float))
                                and -180 <= lon <= 180 and -90 <= lat <= 90):
                            self.position = [lat, lon]
                            self.last_fix = monotonic()
            except (OSError, TimeoutError):
                pass
            finally:
                if writer:
                    writer.close()
                self.status = "GPS service unavailable"
                self.position = None
            await asyncio.sleep(4)
