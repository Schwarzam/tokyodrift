"""Read BlueZ link, media, and transport state independently of the selected page."""
import dbus

BLUEZ = "org.bluez"
DEVICE = BLUEZ + ".Device1"
PLAYER = BLUEZ + ".MediaPlayer1"
CONTROL = BLUEZ + ".MediaControl1"
TRANSPORT = BLUEZ + ".MediaTransport1"
ADAPTER = BLUEZ + ".Adapter1"
PROPERTIES = "org.freedesktop.DBus.Properties"
AUDIO_SINK = "0000110b-0000-1000-8000-00805f9b34fb"
AUDIO_SOURCE = "0000110a-0000-1000-8000-00805f9b34fb"


def media_milliseconds(value):
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 0xFFFFFFFF:
        return int(value)
    return None


def inventory():
    bus = dbus.SystemBus(private=True)
    try:
        root = bus.get_object(BLUEZ, "/")
        objects = dbus.Interface(root, "org.freedesktop.DBus.ObjectManager").GetManagedObjects(timeout=4)
        devices = []
        for path, interfaces in objects.items():
            device = interfaces.get(DEVICE)
            if not device or not (device.get("Paired") or device.get("Bonded")):
                continue
            player_path = next((str(key) for key, value in objects.items()
                                if str(key).startswith(str(path) + "/") and PLAYER in value), None)
            player = objects[player_path][PLAYER] if player_path else {}
            track = player.get("Track", {})
            link = bool(device.get("Connected"))
            media_candidate = (
                int(device.get("Class", 0)) & 0x1F00 == 0x0200
                or AUDIO_SOURCE in device.get("UUIDs", [])
            )
            controller = link and bool(interfaces.get(CONTROL, {}).get("Connected"))
            incoming_audio = [
                transport for value in objects.values()
                if (transport := value.get(TRANSPORT))
                and transport.get("Device") == path
                and str(transport.get("UUID", "")).lower() == AUDIO_SINK
            ] if link else []
            devices.append({
                "address": str(device["Address"]), "name": str(device.get("Alias", device["Address"])),
                "path": str(path), "connected": link, "player": player_path if link else None,
                "controller": controller, "audioConnected": bool(incoming_audio),
                "streaming": any(transport.get("State") == "active" for transport in incoming_audio),
                "mediaCandidate": media_candidate, "trusted": bool(device.get("Trusted")),
                "blocked": bool(device.get("Blocked")),
                "title": str(track.get("Title", "")), "artist": str(track.get("Artist", "")),
                "playback": str(player.get("Status", "")),
                "positionMs": media_milliseconds(player.get("Position")),
                "durationMs": media_milliseconds(track.get("Duration")),
            })
        return {
            "audioSink": any(AUDIO_SINK in [str(uuid).lower() for uuid in data.get(ADAPTER, {}).get("UUIDs", [])]
                             for data in objects.values()),
            "powered": any(bool(data.get(ADAPTER, {}).get("Powered")) for data in objects.values()),
            "devices": devices,
        }
    finally:
        bus.close()


def invoke(path, interface, method, *args):
    bus = dbus.SystemBus(private=True)
    try:
        proxy = dbus.Interface(bus.get_object(BLUEZ, path), interface)
        return proxy.get_dbus_method(method)(*args, timeout=12)
    finally:
        bus.close()
