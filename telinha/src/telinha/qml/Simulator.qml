import QtQuick

Rectangle {
    id: simulator
    width: 1500
    height: 900
    color: theme.background
    AppColors { id: theme }

    readonly property real previewScale: Math.max(0.1, Math.min((width - 80) / 1200,
                                                                 (height - 128) / 1024))
    readonly property real dashWidth: 1200 * previewScale
    readonly property real dashHeight: 400 * previewScale
    readonly property real centerWidth: 1024 * previewScale
    readonly property real centerHeight: 600 * previewScale

    Text {
        x: 40; y: 20
        text: "TELINHA   /   DRIVE SIMULATOR"
        color: theme.muted
        font.pixelSize: 18; font.bold: true; font.letterSpacing: 2
    }
    Text {
        x: simulator.width - 235; y: 23; width: 195
        text: "SHARED TELEMETRY"
        horizontalAlignment: Text.AlignRight
        color: theme.accent; font.pixelSize: 14; font.letterSpacing: 1
    }

    Item {
        x: (simulator.width - width) / 2; y: 64
        width: simulator.dashWidth; height: simulator.dashHeight
        Dash {
            objectName: "dashScreen"
            scale: simulator.previewScale
            transformOrigin: Item.TopLeft
        }
    }
    Text {
        x: (simulator.width - simulator.dashWidth) / 2
        y: 65 + simulator.dashHeight
        text: "DASH   1200 × 400"
        color: theme.muted; font.pixelSize: 13; font.letterSpacing: 1
    }

    Item {
        id: centerPreview
        x: (simulator.width - width) / 2
        y: 98 + simulator.dashHeight
        width: simulator.centerWidth; height: simulator.centerHeight
        Center {
            objectName: "centerScreen"
            scale: simulator.previewScale
            transformOrigin: Item.TopLeft
        }
    }
    Rectangle {
        x: centerPreview.x + centerPreview.width + 20
        y: centerPreview.y + 18
        width: 230; height: 350; radius: 17
        visible: x + width + 20 <= simulator.width
        color: theme.surface; border.color: theme.outline
        Text {
            x: 17; y: 17; text: "SIMULATION INPUTS"
            color: theme.muted; font.pixelSize: 14; font.bold: true; font.letterSpacing: 1
        }
        UiButton {
            objectName: "simLeft"
            x: 16; y: 54; width: 94; height: 48
            caption: "◀ Left"; captionSize: 16
            selected: telemetry.leftTurn && !telemetry.rightTurn
            onClicked: telemetry.setIndicator("left")
        }
        UiButton {
            objectName: "simRight"
            x: 120; y: 54; width: 94; height: 48
            caption: "Right ▶"; captionSize: 16
            selected: telemetry.rightTurn && !telemetry.leftTurn
            onClicked: telemetry.setIndicator("right")
        }
        UiButton {
            objectName: "simHazard"
            x: 16; y: 112; width: 198; height: 48
            caption: "Hazard lights"; captionSize: 16
            selected: telemetry.leftTurn && telemetry.rightTurn
            onClicked: telemetry.setIndicator("hazard")
        }
        Rectangle { x: 16; y: 178; width: 198; height: 1; color: theme.outline }
        Text {
            x: 17; y: 195; text: "FUEL LEVEL"
            color: theme.muted; font.pixelSize: 14; font.bold: true; font.letterSpacing: 1
        }
        Text {
            x: 17; y: 220; text: telemetry.fuel + "%"
            color: theme.ink; font.pixelSize: 30; font.bold: true
        }
        UiButton {
            objectName: "simFuelMinus"
            x: 16; y: 273; width: 94; height: 50
            caption: "− 10"; captionSize: 19
            onClicked: telemetry.adjustFuel(-10)
        }
        UiButton {
            objectName: "simFuelPlus"
            x: 120; y: 273; width: 94; height: 50
            caption: "+ 10"; captionSize: 19
            onClicked: telemetry.adjustFuel(10)
        }
    }
    Text {
        x: (simulator.width - simulator.centerWidth) / 2
        y: 100 + simulator.dashHeight + simulator.centerHeight
        text: "CENTER   1024 × 600"
        color: theme.muted; font.pixelSize: 13; font.letterSpacing: 1
    }
}
