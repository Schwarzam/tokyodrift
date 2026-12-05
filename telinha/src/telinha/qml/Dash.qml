import QtQuick

Rectangle {
    id: dash
    width: 1200
    height: 400
    color: colors.background
    AppColors { id: colors }

    Rectangle {
        anchors.fill: parent
        anchors.margins: 10
        radius: 24
        color: colors.surface
        border.color: colors.outline
    }
    Rectangle { x: 30; y: 35; width: 5; height: 20; radius: 3; color: colors.accent }
    Text {
        x: 47; y: 33; text: "TELINHA"; color: colors.ink
        font.pixelSize: 18; font.bold: true; font.letterSpacing: 3
    }
    Text {
        x: 30; y: 68
        text: telemetry.simulated ? (telemetry.paused ? "SIMULATION PAUSED" : "SIMULATED DRIVE")
                                  : (telemetry.available ? "LIVE VEHICLE DATA" : "VEHICLE DATA UNAVAILABLE")
        color: colors.muted; font.pixelSize: 13; font.letterSpacing: 2
    }

    TurnIndicator {
        objectName: "leftIndicator"
        x: 528; y: 33; width: 49; height: 35
        active: telemetry.leftTurn
        pointsLeft: true
    }
    TurnIndicator {
        objectName: "rightIndicator"
        x: 623; y: 33; width: 49; height: 35
        active: telemetry.rightTurn
        pointsLeft: false
    }

    Text {
        x: 975; y: 35; text: "THROTTLE"; color: colors.muted
        font.pixelSize: 13; font.bold: true; font.letterSpacing: 1
    }
    Rectangle {
        x: 975; y: 58; width: 130; height: 7; radius: 4; color: colors.track
        Rectangle {
            width: parent.width * Math.min(telemetry.throttle / 100, 1)
            height: parent.height; radius: 4; color: colors.accent
            Behavior on width { NumberAnimation { duration: 300; easing.type: Easing.OutCubic } }
        }
    }
    Text {
        objectName: "dashThrottleValue"
        x: 1116; y: 31; width: 48
        text: telemetry.available ? telemetry.throttle + "%" : "—"
        color: colors.ink; font.pixelSize: 21; font.bold: true
        horizontalAlignment: Text.AlignRight
    }

    NeedleGauge {
        objectName: "speedGauge"
        x: 26; y: 94; width: 300; height: 276
        label: "SPEED"; unit: "km/h"
        valueObjectName: "dashSpeedValue"
        minimum: 0; maximum: 220
        highLabel: "220"
        value: telemetry.speed; available: telemetry.available
    }
    Rectangle { x: 333; y: 111; width: 1; height: 234; color: colors.outline }
    NeedleGauge {
        objectName: "rpmGauge"
        x: 345; y: 94; width: 300; height: 276
        label: "ENGINE SPEED"; unit: "rpm"
        valueObjectName: "dashRpmValue"
        minimum: 0; maximum: 7000
        highLabel: "7K"
        value: telemetry.rpm; available: telemetry.available
        accent: telemetry.rpm >= 5800 ? colors.warning : colors.accent
    }
    Rectangle { x: 653; y: 111; width: 1; height: 234; color: colors.outline }
    NeedleGauge {
        objectName: "coolantGauge"
        x: 673; y: 104; width: 224; height: 260
        label: "COOLANT"; unit: "°C"
        valueObjectName: "dashCoolantValue"
        minimum: 40; maximum: 120
        lowLabel: "C"; highLabel: "H"
        value: telemetry.coolant; available: telemetry.available
        accent: telemetry.coolant >= 105 ? colors.warning : colors.accent
    }
    Rectangle { x: 913; y: 111; width: 1; height: 234; color: colors.outline }
    NeedleGauge {
        objectName: "fuelGauge"
        x: 929; y: 104; width: 224; height: 260
        label: "FUEL"; unit: "%"
        valueObjectName: "dashFuelValue"
        minimum: 0; maximum: 100
        lowLabel: "E"; highLabel: "F"
        value: telemetry.fuel; available: telemetry.fuelAvailable
        accent: telemetry.fuelAvailable && telemetry.fuel <= 15 ? colors.warning : colors.accent
    }
}
