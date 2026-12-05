import QtQuick

Rectangle {
    id: center
    width: 1024
    height: 600
    color: theme.background
    property int page: 0
    readonly property real scaleUnit: Math.min(width / 1024, height / 600)
    AppColors { id: theme }

    Shortcut {
        sequence: "Escape"
        context: Qt.ApplicationShortcut
        onActivated: Qt.quit()
    }

    component Label: Text {
        color: theme.ink
        font.pixelSize: 20
        textFormat: Text.PlainText
    }

    component TouchButton: UiButton {}

    Item {
        id: layout
        anchors.centerIn: parent
        width: 1024
        height: center.height / Math.max(center.scaleUnit, 0.01)
        scale: center.scaleUnit

        Rectangle {
            id: rail
            x: 8; y: 8
            width: 66
            height: parent.height - 16
            radius: 16
            color: theme.surface
            border.color: theme.outline

            Repeater {
                model: [
                    {name: "Dashboard", icon: "dash"},
                    {name: "Spotify", icon: "music"},
                    {name: "Phone", icon: "phone"},
                    {name: "Maps", icon: "map"},
                    {name: "Wi-Fi", icon: "wifi"}
                ]
                delegate: TouchButton {
                    required property int index
                    required property var modelData
                    objectName: "tab" + index
                    x: 3
                    y: 18 + index * 83
                    width: 60
                    height: 64
                    caption: ""
                    selected: center.page === index
                    Accessible.name: modelData.name
                    NavIcon {
                        anchors.centerIn: parent
                        kind: modelData.icon
                        strokeColor: theme.ink
                    }
                    onClicked: {
                        center.page = index
                        if (index === 1)
                            phone.refreshMedia()
                        if (index === 2)
                            phone.refresh()
                        if (index === 4)
                            wifi.scan()
                    }
                }
            }

            TouchButton {
                objectName: "themeToggle"
                x: 3
                y: parent.height - 82
                width: 60
                height: 64
                caption: ""
                selected: appearance.bright
                Accessible.name: appearance.bright ? "Dark mode" : "Light mode"
                NavIcon {
                    anchors.centerIn: parent
                    kind: appearance.bright ? "moon" : "sun"
                    strokeColor: theme.ink
                }
                onClicked: appearance.toggle()
            }
        }

        Loader {
            id: pane
            objectName: "pageLoader"
            x: 82
            y: 0
            width: layout.width - x
            height: layout.height
            sourceComponent: [dashPage, spotifyPage, phonePage, mapsPage, wifiPage][center.page]
        }
    }

    Component {
        id: dashPage
        Dashboard {
            x: 12; y: 24
            width: parent.width - 24
            height: parent.height - 48
        }
    }

    Component {
        id: spotifyPage
        Column {
            x: 24; y: 24
            spacing: 18
            Label { text: "Spotify"; font.pixelSize: 46; font.bold: true }
            Label {
                text: phone.simulated
                      ? "Simulation · pair and connect Demo phone in the Phone tab to try playback."
                      : "Open Spotify on your phone and select the car’s Bluetooth audio output."
            }
            Label {
                text: phone.trackTitle || "Nothing playing"
                font.pixelSize: 30
                font.bold: true
                width: 860
                elide: Text.ElideRight
            }
            Label {
                text: phone.trackArtist || "Start playback on your phone"
                width: 860
                elide: Text.ElideRight
            }
            Label { text: "Playback: " + phone.playbackStatus }
            Row {
                spacing: 10
                Repeater {
                    model: ["Previous", "Play", "Pause", "Next"]
                    delegate: TouchButton {
                        required property string modelData
                        width: 140
                        caption: modelData
                        enabled: !phone.busy
                        onClicked: phone.media(modelData)
                    }
                }
            }
            Label { text: phone.status; width: 860; elide: Text.ElideRight }
            Timer {
                interval: 3000
                repeat: true
                running: center.page === 1
                onTriggered: phone.refreshMedia()
            }
            TouchButton {
                width: 230
                caption: "Bluetooth devices"
                onClicked: { center.page = 2; phone.refresh() }
            }
        }
    }

    Component {
        id: phonePage
        Item {
            x: 24; y: 24
            width: parent.width - 48
            height: parent.height - 48
            Row {
                id: phoneActions
                anchors.right: parent.right
                spacing: 10
                TouchButton {
                    width: 145
                    caption: phone.discoverable ? "Stop pairing" : "Pair phone"
                    enabled: !phone.busy || phone.discoverable
                    onClicked: phone.showOnPhone()
                }
                TouchButton {
                    width: 106
                    caption: "Find"
                    enabled: !phone.busy
                    onClicked: phone.scan()
                }
                TouchButton {
                    width: 140
                    caption: "Refresh"
                    enabled: !phone.busy
                    onClicked: phone.refresh()
                }
            }

            Column {
                id: phoneHeader
                width: parent.width - phoneActions.width - 12
                spacing: 8
                Label {
                    text: phone.simulated ? "Phone Bluetooth · simulation" : "Phone Bluetooth"
                    font.pixelSize: 36
                    font.bold: true
                }
                Label {
                    width: parent.width
                    text: phone.status
                    wrapMode: Text.Wrap
                }
                Row {
                    visible: phone.confirmation !== ""
                    spacing: 10
                    TouchButton {
                        width: 260
                        caption: phone.confirmation === "pairing" ? "Accept pairing" : "Confirm " + phone.confirmation
                        onClicked: phone.confirm(true)
                    }
                    TouchButton {
                        width: 130
                        caption: "Reject"
                        onClicked: phone.confirm(false)
                    }
                }
            }

            ListView {
                anchors.top: phoneHeader.bottom
                anchors.topMargin: 12
                anchors.bottom: parent.bottom
                width: parent.width
                clip: true
                spacing: 8
                model: phone.devices
                delegate: TouchButton {
                    required property var modelData
                    width: ListView.view.width
                    enabled: !phone.busy
                    caption: modelData.name + (modelData.connected ? "  ·  Connected" : "")
                    onClicked: {
                        if (phone.pairing)
                            phone.pairDevice(modelData.address)
                        else
                            phone.connectDevice(modelData.address)
                    }
                }
            }
        }
    }

    Component {
        id: wifiPage
        WifiPage {
            x: 24; y: 24
            width: parent.width - 48
            height: parent.height - 48
        }
    }

    Component {
        id: mapsPage
        MapsPage {}
    }
}
