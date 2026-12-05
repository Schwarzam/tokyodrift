import QtQuick

Rectangle {
    id: dashboard
    width: 1024
    height: 480
    color: theme.background
    AppColors { id: theme }
    readonly property real scaleUnit: Math.min(width / 1024, height / 480)

    Item {
        id: content
        anchors.centerIn: parent
        width: 1024; height: 480
        scale: dashboard.scaleUnit

        Text {
            x: 0; y: 6
            text: "VEHICLE OVERVIEW"
            color: theme.ink
            font.pixelSize: 29; font.bold: true; font.letterSpacing: 1
        }
        Text {
            x: 0; y: 47
            text: telemetry.simulated ? (telemetry.paused ? "Simulation paused" : "Live simulation")
                                      : (telemetry.available ? "Live vehicle data" : "Waiting for vehicle data")
            color: theme.muted; font.pixelSize: 17
        }
        UiButton {
            objectName: "simulationButton"
            visible: telemetry.simulated
            x: 794; y: 5; width: 230; height: 52
            caption: telemetry.paused ? "Resume simulation" : "Pause simulation"
            captionSize: 17
            onClicked: telemetry.togglePaused()
        }

        Rectangle {
            x: 0; y: 98; width: 420; height: 263; radius: 19
            color: theme.surface; border.color: theme.outline
            Text {
                x: 28; y: 24; text: "SPEED"; color: theme.muted
                font.pixelSize: 17; font.bold: true; font.letterSpacing: 2
            }
            Text {
                objectName: "speedValue"
                x: 26; y: 46; width: 350; height: 154
                text: telemetry.available ? telemetry.speed : "—"
                color: theme.ink; font.pixelSize: 132; font.bold: true
                verticalAlignment: Text.AlignVCenter
                fontSizeMode: Text.Fit; minimumPixelSize: 70
            }
            Text { x: 31; y: 210; text: "km/h"; color: theme.accent; font.pixelSize: 24 }
        }
        Rectangle {
            x: 434; y: 98; width: 590; height: 263; radius: 19
            color: theme.surface; border.color: theme.outline
            Text {
                x: 27; y: 24; text: "ENGINE SPEED"; color: theme.muted
                font.pixelSize: 17; font.bold: true; font.letterSpacing: 2
            }
            Text {
                objectName: "rpmValue"
                x: 24; y: 53; width: 320
                text: telemetry.available ? telemetry.rpm : "—"
                color: theme.ink; font.pixelSize: 85; font.bold: true
            }
            Text { x: 333; y: 108; text: "rpm"; color: theme.muted; font.pixelSize: 21 }
            Rectangle {
                x: 28; y: 194; width: 532; height: 14; radius: 7; color: theme.track
                Rectangle {
                    width: parent.width * Math.min(telemetry.rpm / 7000, 1)
                    height: parent.height; radius: 7
                    color: telemetry.rpm > 5800 ? theme.warning : theme.accent
                    Behavior on width { NumberAnimation { duration: 280; easing.type: Easing.OutCubic } }
                }
            }
            Text { x: 28; y: 218; text: "0"; color: theme.muted; font.pixelSize: 15 }
            Text { x: 495; y: 218; text: "7000"; color: theme.muted; font.pixelSize: 15 }
        }

        Rectangle {
            x: 0; y: 375; width: 505; height: 105; radius: 16
            color: theme.raised; border.color: theme.outline
            Text { x: 22; y: 17; text: "COOLANT"; color: theme.muted; font.pixelSize: 16; font.bold: true }
            Text {
                objectName: "coolantValue"
                x: 24; y: 42; text: telemetry.available ? telemetry.coolant : "—"
                color: theme.ink; font.pixelSize: 43; font.bold: true
            }
            Text { x: 118; y: 55; text: "°C"; color: theme.accent; font.pixelSize: 24 }
        }
        Rectangle {
            x: 519; y: 375; width: 505; height: 105; radius: 16
            color: theme.raised; border.color: theme.outline
            Text { x: 22; y: 17; text: "THROTTLE"; color: theme.muted; font.pixelSize: 16; font.bold: true }
            Text {
                objectName: "throttleValue"
                x: 24; y: 42; text: telemetry.available ? telemetry.throttle : "—"
                color: theme.ink; font.pixelSize: 43; font.bold: true
            }
            Text { x: 118; y: 55; text: "%"; color: theme.accent; font.pixelSize: 24 }
        }
    }
}
