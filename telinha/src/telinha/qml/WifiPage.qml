import QtQuick

Item {
    id: page
    AppColors { id: theme }
    property int selected: -1
    readonly property var network: selected >= 0 ? wifi.networks[selected] : null
    readonly property bool passphraseRequired: network !== null && network.mode !== "open"
    component Caption: Text {
        color: theme.ink
        font.pixelSize: 20
        textFormat: Text.PlainText
    }

    component Button: Rectangle {
        id: button
        property string caption
        signal clicked
        height: 38
        radius: 6
        opacity: enabled ? 1 : 0.5
        color: tap.pressed ? theme.selected : theme.raised
        border.color: theme.outline
        Accessible.role: Accessible.Button
        Accessible.name: caption
        Accessible.onPressAction: if (enabled) clicked()
        Caption {
            anchors.fill: parent
            anchors.margins: 5
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
            text: button.caption
        }
        TapHandler { id: tap; onTapped: button.clicked() }
    }

    function clearSelection() {
        password.text = ""
        keyboard.reset()
        selected = -1
    }

    Row {
        id: top
        spacing: 14
        Caption {
            width: page.width - 148
            height: 42
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
            text: wifi.addresses ? "Local IP   " + wifi.addresses : "Local IP   No IPv4 address"
        }
        Button {
            width: 130
            height: 42
            caption: page.network ? "Back" : "Scan"
            enabled: !wifi.busy
            onClicked: {
                if (page.network)
                    page.clearSelection()
                else
                    wifi.scan()
            }
        }
    }

    Caption {
        id: status
        y: 47
        width: parent.width
        elide: Text.ElideRight
        color: theme.muted
        text: page.network && !wifi.busy ? "Join " + page.network.ssid : wifi.status
    }

    ListView {
        objectName: "wifiNetworks"
        y: 77
        width: parent.width
        height: parent.height - y
        visible: page.network === null
        clip: true
        spacing: 6
        model: wifi.networks

        delegate: Button {
            required property int index
            required property var modelData
            objectName: "wifiNetwork" + index
            width: ListView.view.width
            height: 48
            enabled: !wifi.busy && !modelData.active && modelData.mode !== "unsupported"
            caption: modelData.ssid + "   ·   " + modelData.strength + "%   ·   "
                     + (modelData.active ? "Connected"
                         : modelData.mode === "unsupported" ? "Unsupported security"
                         : modelData.mode === "open" ? "Open" : "Password")
            onClicked: {
                page.selected = index
                if (page.passphraseRequired)
                    password.forceActiveFocus()
            }
        }
    }

    Column {
        y: 77
        width: parent.width
        spacing: 4
        visible: page.network !== null

        Row {
            spacing: 10
            Rectangle {
                width: 610
                height: 42
                radius: 6
                color: theme.raised
                border.color: theme.outline
                visible: page.passphraseRequired
                TextInput {
                    id: password
                    objectName: "wifiPassword"
                    anchors.fill: parent
                    anchors.margins: 8
                    clip: true
                    verticalAlignment: TextInput.AlignVCenter
                    color: theme.ink
                    font.pixelSize: 22
                    echoMode: TextInput.Password
                    maximumLength: 64
                    inputMethodHints: Qt.ImhHiddenText | Qt.ImhSensitiveData | Qt.ImhNoPredictiveText
                    onAccepted: connectButton.clicked()
                    Accessible.name: "Wi-Fi password"
                }
            }
            Button {
                id: connectButton
                objectName: "wifiConnect"
                width: 155
                height: 42
                caption: "Connect"
                enabled: !wifi.busy && (!page.passphraseRequired || password.length > 0)
                onClicked: {
                    if (!enabled)
                        return
                    wifi.join(page.selected, password.text)
                    page.clearSelection()
                }
            }
        }

        TouchKeyboard {
            id: keyboard
            keyPrefix: "wifiKey"
            inputItem: password
            visible: page.passphraseRequired
        }
    }
}
