"""Current links from NetworkManager, without requesting a Wi-Fi scan."""
NM = "org.freedesktop.NetworkManager"
ROOT = "/org/freedesktop/NetworkManager"
DEVICE = NM + ".Device"
WIRELESS = DEVICE + ".Wireless"
AP = NM + ".AccessPoint"
PROPERTIES = "org.freedesktop.DBus.Properties"


def wireless_status():
    import dbus

    bus = dbus.SystemBus(private=True)

    def get(path, interface, key):
        proxy = bus.get_object(NM, path)
        return dbus.Interface(proxy, PROPERTIES).Get(interface, key, timeout=2)

    try:
        manager = dbus.Interface(bus.get_object(NM, ROOT), NM)
        powered = bool(get(ROOT, NM, "WirelessEnabled"))
        wireless = {}
        for path in manager.GetDevices(timeout=2):
            if get(path, DEVICE, "DeviceType") != 2:
                continue
            name = str(get(path, DEVICE, "Interface"))
            state = int(get(path, DEVICE, "State"))
            access_point = get(path, WIRELESS, "ActiveAccessPoint")
            ssid = ""
            if access_point != "/":
                try:
                    ssid = bytes(get(access_point, AP, "Ssid")).decode(errors="replace")
                except dbus.DBusException as error:
                    if error.get_dbus_name() != "org.freedesktop.DBus.Error.UnknownObject":
                        raise
            wireless[name] = {"ssid": ssid, "connected": state == 100,
                              "connecting": 40 <= state < 100}
        return {"powered": powered, "interfaces": wireless}
    finally:
        bus.close()
