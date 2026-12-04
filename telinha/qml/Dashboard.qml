import QtQuick

Rectangle {
    id: dashboard
    width: 1280
    height: 400
    color: "#10151c"

    readonly property real scaleUnit: Math.min(width / 1280, height / 400)
    readonly property color ink: "#eef5fc"
    readonly property color muted: "#a5b7c8"
    readonly property color accent: "#59ded0"

    Item {
        id: content
        anchors.centerIn: parent
        width: 1280
        height: dashboard.height / Math.max(dashboard.scaleUnit, 0.01)
        scale: dashboard.scaleUnit

        Text {
            x: 40
            y: 29
            text: telemetry.simulated
                  ? (telemetry.paused ? "SPEEDUINO SIMULATION · PAUSED" : "SPEEDUINO SIMULATION")
                  : (telemetry.available ? "LIVE DASH DATA" : "DASH DATA UNAVAILABLE")
            color: dashboard.accent
            font.pixelSize: 18
            font.bold: true
            font.letterSpacing: 2
        }

        Rectangle {
            id: simulationButton
            objectName: "simulationButton"
            visible: telemetry.simulated
            x: 1030
            y: 18
            width: 210
            height: 52
            radius: 8
            color: simulationTap.pressed ? "#30515a" : "#1c303a"
            border.color: "#50737c"
            Accessible.role: Accessible.Button
            Accessible.name: buttonLabel.text
            Accessible.onPressAction: telemetry.togglePaused()

            Text {
                id: buttonLabel
                anchors.centerIn: parent
                text: telemetry.paused ? "Resume simulation" : "Pause simulation"
                color: dashboard.ink
                font.pixelSize: 18
            }

            TapHandler {
                id: simulationTap
                onTapped: telemetry.togglePaused()
            }
        }

        Row {
            x: 40
            y: 92
            spacing: 16

            Repeater {
                model: [
                    { label: "SPEED", key: "speed", unit: "km/h", featured: true },
                    { label: "ENGINE SPEED", key: "rpm", unit: "rpm", featured: true },
                    { label: "COOLANT", key: "coolant", unit: "°C", featured: false },
                    { label: "THROTTLE", key: "throttle", unit: "%", featured: false }
                ]

                delegate: Rectangle {
                    required property var modelData
                    width: modelData.featured ? 350 : 226
                    height: content.height - 182
                    radius: 12
                    color: "#19222c"
                    border.color: "#2e3c4d"

                    Column {
                        anchors.left: parent.left
                        anchors.leftMargin: 22
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 5

                        Text {
                            text: modelData.label
                            color: dashboard.muted
                            font.pixelSize: 18
                            font.letterSpacing: 2
                        }

                        Text {
                            objectName: modelData.key + "Value"
                            text: telemetry.available ? telemetry[modelData.key] : "—"
                            color: dashboard.ink
                            font.pixelSize: modelData.featured ? 84 : 62
                            font.bold: true
                        }

                        Text {
                            text: modelData.unit
                            color: dashboard.muted
                            font.pixelSize: 20
                        }
                    }
                }
            }
        }

        Rectangle {
            x: 40
            y: content.height - 64
            width: 1200
            height: 10
            radius: 5
            color: "#2b3949"

            Rectangle {
                width: parent.width * Math.min(telemetry.rpm / 7000, 1)
                height: parent.height
                radius: 5
                color: dashboard.accent
            }
        }
        Text {
            x: 40
            y: content.height - 42
            text: "0"
            color: dashboard.muted
            font.pixelSize: 16
        }
        Text {
            x: 1240 - width
            y: content.height - 42
            text: "7000 rpm"
            color: dashboard.muted
            font.pixelSize: 16
        }
    }
}
