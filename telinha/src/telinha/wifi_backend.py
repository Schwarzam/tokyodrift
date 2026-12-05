"""NetworkManager operations run outside the GUI event loop."""
import json
import sys
from time import monotonic, sleep

import dbus

NM = "org.freedesktop.NetworkManager"
ROOT = "/org/freedesktop/NetworkManager"
DEVICE = NM + ".Device"
WIRELESS = DEVICE + ".Wireless"
ACCESS_POINT = NM + ".AccessPoint"
PROPERTIES = "org.freedesktop.DBus.Properties"
PSK = 0x100
SAE = 0x400
ENTERPRISE = 0x200
PRIVACY = 0x1


class WifiError(Exception):
    pass


def security_mode(flags, wpa, rsn):
    keys = wpa | rsn
    if keys & PSK:
        return "wpa-psk"
    if keys & SAE:
        return "sae"
    if not (flags & PRIVACY or keys & ENTERPRISE or keys):
        return "open"
    return "unsupported"


class NetworkManager:
    def __init__(self):
        self.bus = dbus.SystemBus()
        self.manager = self.interface(ROOT, NM)

    def interface(self, path, name):
        return dbus.Interface(self.bus.get_object(NM, path), name)

    def get(self, path, interface, key):
        return self.interface(path, PROPERTIES).Get(interface, key, timeout=5)

    def radios(self):
        return [path for path in self.manager.GetDevices(timeout=5)
                if self.get(path, DEVICE, "DeviceType") == 2
                and self.get(path, DEVICE, "Managed")]

    def scan(self):
        radios = self.radios()
        if not radios:
            raise WifiError("No Wi-Fi adapter managed by NetworkManager.")
        if not self.get(ROOT, NM, "WirelessEnabled"):
            raise WifiError("Wi-Fi radio is off. Enable it with nmcli radio wifi on.")
        pending = {}
        for radio in radios:
            last_scan = self.get(radio, WIRELESS, "LastScan")
            try:
                self.interface(radio, WIRELESS).RequestScan({}, timeout=5)
            except dbus.DBusException as error:
                if error.get_dbus_name() != NM + ".Device.NotAllowed" or last_scan < 0:
                    raise
            else:
                pending[radio] = last_scan

        deadline = monotonic() + 8
        while pending and monotonic() < deadline:
            pending = {radio: last for radio, last in pending.items()
                       if self.get(radio, WIRELESS, "LastScan") == last}
            if pending:
                sleep(0.35)

        networks = {}
        for radio in radios:
            active = self.get(radio, WIRELESS, "ActiveAccessPoint")
            for path in self.interface(radio, WIRELESS).GetAccessPoints(timeout=5):
                try:
                    props = self.interface(path, PROPERTIES).GetAll(ACCESS_POINT, timeout=5)
                except dbus.DBusException as error:
                    if error.get_dbus_name() == "org.freedesktop.DBus.Error.UnknownObject":
                        continue
                    raise
                ssid = bytes(props["Ssid"]).decode(errors="replace")
                if not ssid:
                    continue
                mode = security_mode(props["Flags"], props["WpaFlags"], props["RsnFlags"])
                record = {"ssid": ssid, "mode": mode, "strength": int(props["Strength"]),
                          "radio": str(radio), "path": str(path), "active": path == active}
                previous = networks.get((ssid, mode))
                if previous is None or (record["active"], record["strength"]) > (
                        previous["active"], previous["strength"]):
                    networks[ssid, mode] = record
        return sorted(networks.values(), key=lambda item: (not item["active"], -item["strength"]))

    def connect(self, radio, path, password):
        if radio not in self.radios() or path not in self.interface(radio, WIRELESS).GetAccessPoints(timeout=5):
            raise WifiError("This network is no longer visible. Scan again.")
        props = self.interface(path, PROPERTIES).GetAll(ACCESS_POINT, timeout=5)
        mode = security_mode(props["Flags"], props["WpaFlags"], props["RsnFlags"])
        settings = {
            "connection": {"autoconnect": dbus.Boolean(True)},
            "802-11-wireless": {"ssid": dbus.ByteArray(bytes(props["Ssid"]))},
        }
        if mode == "unsupported":
            raise WifiError("This setup supports open, WPA2 and WPA3 Personal networks.")
        if mode != "open":
            if not password:
                raise WifiError("Enter the Wi-Fi password.")
            settings["802-11-wireless-security"] = {"key-mgmt": mode, "psk": password}

        profile, active, _ = self.manager.AddAndActivateConnection2(
            settings, dbus.ObjectPath(radio), dbus.ObjectPath(path),
            {"persist": "volatile"}, timeout=10)
        saved = False
        try:
            deadline = monotonic() + 30
            while monotonic() < deadline:
                state = self.get(active, NM + ".Connection.Active", "State")
                if state == 2:
                    self.interface(profile, NM + ".Settings.Connection").Save(timeout=5)
                    saved = True
                    return
                if state >= 3:
                    break
                sleep(0.5)
            raise WifiError("Could not join the network. Check the password and signal.")
        finally:
            if not saved:
                try:
                    self.interface(profile, NM + ".Settings.Connection").Delete(timeout=5)
                except dbus.DBusException:
                    pass


def main():
    try:
        manager = NetworkManager()
        if sys.argv[1] == "scan":
            result = {"networks": manager.scan()}
        else:
            record = json.load(sys.stdin)
            manager.connect(record["radio"], record["path"], record["password"])
            result = {"connected": True}
    except WifiError as error:
        result = {"error": str(error)}
    except dbus.DBusException as error:
        name = error.get_dbus_name() or ""
        if any(word in name for word in ("PermissionDenied", "AccessDenied", "NotAuthorized")):
            result = {"error": "Wi-Fi access denied. Install the Telinha NetworkManager permissions."}
        elif "ServiceUnknown" in name:
            result = {"error": "NetworkManager is not running."}
        elif sys.argv[1] == "scan":
            result = {"error": "Could not scan for Wi-Fi. Check the adapter and radio."}
        else:
            result = {"error": "Could not join the network. Check the password and signal."}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
