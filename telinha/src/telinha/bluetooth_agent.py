"""Small BlueZ agent for one user-initiated discovery or pairing operation."""
import json
import signal
import sys

import dbus
import dbus.service
from dbus.mainloop.glib import DBusGMainLoop
from gi.repository import GLib

BLUEZ = "org.bluez"
AGENT = BLUEZ + ".Agent1"
AGENT_PATH = "/org/telinha/PairingAgent"
DEVICE = BLUEZ + ".Device1"
PROPERTIES = "org.freedesktop.DBus.Properties"
AUDIO_SERVICES = {
    "0000110b-0000-1000-8000-00805f9b34fb",
    "0000110c-0000-1000-8000-00805f9b34fb",
    "0000110d-0000-1000-8000-00805f9b34fb",
    "0000110e-0000-1000-8000-00805f9b34fb",
    "0000110f-0000-1000-8000-00805f9b34fb",
}


def report(kind, value):
    print(json.dumps({"kind": kind, "value": value}), flush=True)


class Rejected(dbus.DBusException):
    _dbus_error_name = BLUEZ + ".Error.Rejected"


class PairingAgent(dbus.service.Object):
    pending = None

    stop = None

    def __init__(self, bus, path):
        super().__init__(bus, path)
        self.bus = bus

    @dbus.service.method(AGENT, in_signature="os", out_signature="")
    def AuthorizeService(self, device, uuid):
        properties = dbus.Interface(self.bus.get_object(BLUEZ, device), PROPERTIES)
        if uuid.lower() not in AUDIO_SERVICES or not properties.Get(DEVICE, "Paired"):
            raise Rejected("Only paired Bluetooth audio devices are authorized")

    def confirm(self, value, accept, reject):
        if self.pending:
            reject(Rejected("Another confirmation is pending"))
            return
        self.pending = (accept, reject)
        report("confirm", value)

    @dbus.service.method(AGENT, in_signature="ou", out_signature="",
                         async_callbacks=("accept", "reject"))
    def RequestConfirmation(self, device, passkey, accept, reject):
        self.confirm(f"{passkey:06d}", accept, reject)

    @dbus.service.method(AGENT, in_signature="o", out_signature="",
                         async_callbacks=("accept", "reject"))
    def RequestAuthorization(self, device, accept, reject):
        self.confirm("pairing", accept, reject)

    @dbus.service.method(AGENT, in_signature="oun", out_signature="")
    def DisplayPasskey(self, device, passkey, entered):
        report("display", f"{passkey:06d}")

    @dbus.service.method(AGENT, in_signature="", out_signature="")
    def Cancel(self):
        if self.pending:
            self.pending[1](Rejected("Pairing canceled"))
            self.pending = None
            report("dismiss", "")

    @dbus.service.method(AGENT, in_signature="", out_signature="")
    def Release(self):
        self.Cancel()

    def answer(self, channel, condition):
        answer = channel.readline().strip() if condition & GLib.IO_IN else ""
        if not answer or answer == "cancel":
            self.Cancel()
            if self.stop:
                self.stop()
            return False
        if self.pending:
            accept, reject = self.pending
            self.pending = None
            if answer == "yes":
                accept()
            else:
                reject(Rejected("Passkey rejected"))
        return True


def discoverable(bus, objects):
    adapter_path, properties = next(
        (path, record[BLUEZ + ".Adapter1"])
        for path, record in objects.GetManagedObjects().items()
        if BLUEZ + ".Adapter1" in record
    )
    if not properties["Powered"]:
        raise RuntimeError("Bluetooth is off. Turn on the Pi's adapter first.")

    manager = dbus.Interface(bus.get_object(BLUEZ, "/org/bluez"), BLUEZ + ".AgentManager1")
    adapter = dbus.Interface(bus.get_object(BLUEZ, adapter_path), "org.freedesktop.DBus.Properties")
    loop = GLib.MainLoop()
    agent = PairingAgent(bus, AGENT_PATH)
    agent.stop = loop.quit
    paired = False

    def device_changed(interface, changed, _invalidated, path):
        nonlocal paired
        if interface == DEVICE and changed.get("Paired") and path.startswith(adapter_path + "/"):
            try:
                peer = dbus.Interface(bus.get_object(BLUEZ, path), PROPERTIES)
                peer.Set(DEVICE, "Trusted", dbus.Boolean(True, variant_level=1))
            except dbus.DBusException:
                pass  # Selecting the paired phone in Telinha retries authorization.
            paired = True
            loop.quit()

    manager.RegisterAgent(AGENT_PATH, "DisplayYesNo")
    saved = []
    try:
        manager.RequestDefaultAgent(AGENT_PATH)
        bus.add_signal_receiver(device_changed, signal_name="PropertiesChanged",
                                dbus_interface="org.freedesktop.DBus.Properties",
                                bus_name=BLUEZ, path_keyword="path")
        for key, value in (("DiscoverableTimeout", dbus.UInt32(90)),
                           ("PairableTimeout", dbus.UInt32(90)),
                           ("Pairable", dbus.Boolean(True)),
                           ("Discoverable", dbus.Boolean(True))):
            adapter.Set(BLUEZ + ".Adapter1", key, value)
            saved.append((key, properties[key]))
        GLib.io_add_watch(sys.stdin, GLib.PRIORITY_DEFAULT, GLib.IO_IN | GLib.IO_HUP, agent.answer)
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, loop.quit)
        GLib.timeout_add_seconds(90, loop.quit)
        report("visible", str(properties["Alias"]))
        loop.run()
        report("success", "Phone paired. Tap Refresh to connect." if paired else "Phone pairing closed")
    finally:
        agent.Cancel()
        for key, previous in reversed(saved):
            try:
                adapter.Set(BLUEZ + ".Adapter1", key, previous)
            except dbus.DBusException:
                pass
        manager.UnregisterAgent(AGENT_PATH)


def main():
    DBusGMainLoop(set_as_default=True)
    bus = dbus.SystemBus()
    objects = dbus.Interface(bus.get_object(BLUEZ, "/"), "org.freedesktop.DBus.ObjectManager")
    action = sys.argv[1]

    if action == "discoverable":
        discoverable(bus, objects)
        return

    managed = objects.GetManagedObjects()

    if action == "list":
        devices = []
        for found in managed.values():
            device = found.get(BLUEZ + ".Device1")
            if device and device.get("Paired"):
                devices.append({"address": str(device["Address"]),
                                "name": str(device.get("Alias") or device.get("Name") or device["Address"]),
                                "connected": bool(device.get("Connected"))})
        report("paired_devices", sorted(devices, key=lambda item: item["name"].lower()))
        return

    if action == "connect":
        address = sys.argv[2].upper()
        device_path = next(path for path, found in managed.items()
                           if str(found.get(BLUEZ + ".Device1", {}).get("Address", "")).upper() == address
                           and found[BLUEZ + ".Device1"].get("Paired"))
        device = dbus.Interface(bus.get_object(BLUEZ, device_path), BLUEZ + ".Device1")
        device.Connect()
        report("success", "Bluetooth connected")
        return

    if action == "scan":
        adapter_path = next(path for path, found in objects.GetManagedObjects().items()
                            if BLUEZ + ".Adapter1" in found)
        adapter = dbus.Interface(bus.get_object(BLUEZ, adapter_path), BLUEZ + ".Adapter1")
        loop = GLib.MainLoop()
        adapter.StartDiscovery()
        try:
            GLib.timeout_add_seconds(7, loop.quit)
            loop.run()
            devices = []
            for found in objects.GetManagedObjects().values():
                device = found.get(BLUEZ + ".Device1")
                if device and device.get("Adapter") == adapter_path and device.get("Name") and not device.get("Paired"):
                    devices.append({"address": str(device["Address"]), "name": str(device["Name"])})
            report("devices", devices)
        finally:
            adapter.StopDiscovery()
        return

    if action in {"Play", "Pause", "Next", "Previous", "media-info"}:
        players = [(path, found[BLUEZ + ".MediaPlayer1"])
                   for path, found in managed.items() if BLUEZ + ".MediaPlayer1" in found]
        if len(players) != 1:
            if action == "media-info":
                report("media_info", {"title": "", "artist": "", "status": "unavailable"})
                return
            raise RuntimeError("Connect one phone with Bluetooth media controls first.")
        path, properties = players[0]
        if action != "media-info":
            player = dbus.Interface(bus.get_object(BLUEZ, path), BLUEZ + ".MediaPlayer1")
            getattr(player, action)()
            properties = dbus.Interface(bus.get_object(BLUEZ, path),
                                        "org.freedesktop.DBus.Properties").GetAll(BLUEZ + ".MediaPlayer1")
        track = properties.get("Track", {})
        report("media_info", {"title": str(track.get("Title", "")),
                              "artist": str(track.get("Artist", "")),
                              "status": str(properties.get("Status", "unavailable"))})
        return

    address = sys.argv[2]
    device_path = next(path for path, found in objects.GetManagedObjects().items()
                       if found.get(BLUEZ + ".Device1", {}).get("Address") == address)
    device = dbus.Interface(bus.get_object(BLUEZ, device_path), BLUEZ + ".Device1")
    manager = dbus.Interface(bus.get_object(BLUEZ, "/org/bluez"), BLUEZ + ".AgentManager1")
    agent = PairingAgent(bus, AGENT_PATH)
    manager.RegisterAgent(AGENT_PATH, "DisplayYesNo")
    loop = GLib.MainLoop()
    result = []

    def complete(*error):
        result.extend(error)
        loop.quit()

    def timeout():
        result.append(RuntimeError("Pairing timed out"))
        device.CancelPairing(reply_handler=lambda: None, error_handler=lambda error: None)
        loop.quit()
        return False

    try:
        GLib.io_add_watch(sys.stdin, GLib.PRIORITY_DEFAULT, GLib.IO_IN | GLib.IO_HUP, agent.answer)
        GLib.timeout_add_seconds(60, timeout)
        device.Pair(reply_handler=complete, error_handler=complete, timeout=65)
        loop.run()
        if result:
            raise result[0]
        report("success", "Phone paired. Tap Refresh to connect.")
    finally:
        manager.UnregisterAgent(AGENT_PATH)


if __name__ == "__main__":
    try:
        main()
    except (dbus.DBusException, RuntimeError, StopIteration) as error:
        report("error", str(error) or "Bluetooth adapter or device unavailable")
        sys.exit(1)
