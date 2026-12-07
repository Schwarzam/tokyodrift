#!/bin/sh
# Configure the primary GPIO UART for a NEO-6M connected to pins 8/10.
set -eu

if [ "$(id -u)" -ne 0 ]; then
    printf '%s\n' "Run this script with sudo from the Raspberry Pi terminal." >&2
    exit 1
fi

cp --update=none /boot/firmware/config.txt /boot/firmware/config.txt.pre-telinha-gps
cp --update=none /boot/firmware/cmdline.txt /boot/firmware/cmdline.txt.pre-telinha-gps
cp --update=none /etc/default/gpsd /etc/default/gpsd.pre-telinha-gps

raspi-config nonint do_serial_cons 1
raspi-config nonint do_serial_hw 0
sed -i -e 's|^DEVICES=.*|DEVICES="/dev/serial0"|' \
    -e 's|^GPSD_OPTIONS=.*|GPSD_OPTIONS="-b -s 9600"|' /etc/default/gpsd
systemctl enable gpsd.socket

printf '%s\n' "GPIO UART and gpsd configured. Reboot the Pi to apply the settings."
