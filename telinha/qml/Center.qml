import QtQuick

Rectangle {
    id: center
    width: 1024
    height: 600
    color: "#10151c"
    property int page: 0
    readonly property real scaleUnit: Math.min(width / 1024, height / 400)

    Shortcut {
        sequence: "Escape"
        context: Qt.ApplicationShortcut
        onActivated: Qt.quit()
    }

    component Label: Text {
        color: "#eef5fc"
        font.pixelSize: 20
        textFormat: Text.PlainText
    }

    component TouchButton: Rectangle {
        id: button
        property string caption
        property color captionColor: "#eef5fc"
        property int captionSize: 20
        property bool selected: false
        signal clicked
        height: 58
        radius: 8
        color: selected || tap.pressed ? "#234c50" : "#1b2835"
        border.color: selected ? "#59ded0" : "#35495b"
        opacity: enabled ? 1 : 0.5
        Accessible.role: Accessible.Button
        Accessible.name: caption
        Accessible.onPressAction: if (enabled) clicked()
        Label {
            anchors.fill: parent
            anchors.margins: 12
            text: button.caption
            color: button.captionColor
            font.pixelSize: button.captionSize
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
        }
        TapHandler { id: tap; onTapped: button.clicked() }
    }

    Item {
        id: layout
        anchors.centerIn: parent
        width: 1024
        height: center.height / Math.max(center.scaleUnit, 0.01)
        scale: center.scaleUnit

        Row {
            id: nav
            x: 24
            y: 16
            spacing: 12
            Repeater {
                model: ["Dash data", "Spotify", "Phone", "Maps", "Wi-Fi"]
                delegate: TouchButton {
                    required property int index
                    required property string modelData
                    objectName: "tab" + index
                    width: 185.6
                    caption: modelData
                    selected: center.page === index
                    onClicked: {
                        center.page = index
                        if (index === 2)
                            phone.refresh()
                        if (index === 4)
                            wifi.scan()
                    }
                }
            }
        }

        Loader {
            id: pane
            objectName: "pageLoader"
            x: 24
            y: 88
            width: 976
            height: layout.height - y - 20
            sourceComponent: [dashPage, spotifyPage, phonePage, mapsPage, wifiPage][center.page]
        }
    }

    Component {
        id: dashPage
        Dashboard {}
    }

    Component {
        id: spotifyPage
        Column {
            spacing: 18
            Label { text: "Spotify"; font.pixelSize: 46; font.bold: true }
            Label { text: "Open Spotify on your phone and select the car’s Bluetooth audio output." }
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
            Label { text: phone.status; width: 900; elide: Text.ElideRight }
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
                Label { text: "Phone Bluetooth"; font.pixelSize: 36; font.bold: true }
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
                    caption: modelData.name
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
        WifiPage {}
    }

    Component {
        id: mapsPage
        Item {
            id: maps
            property bool showRoute: false
            property bool locatePending: false
            property bool showGpsStatus: false
            property bool showRouting: false
            property bool showSearch: false
            property string destinationLabel: ""

            component MapButton: TouchButton {
                height: 44
                radius: 10
                color: selected ? "#bedbff" : "#eff5fc"
                border.color: selected ? "#7ba6d6" : "#c9d6e5"
                captionColor: "#162b46"
                captionSize: 17
            }

            function locate() {
                if (street.item && mapTiles.position.length === 2) {
                    street.item.centerOn(mapTiles.position[0], mapTiles.position[1], 15)
                    locatePending = false
                }
            }

            Connections {
                target: mapTiles
                function onPositionChanged() {
                    if (maps.locatePending)
                        Qt.callLater(maps.locate)
                }
            }

            Row {
                y: 2
                spacing: 8
                MapButton {
                    width: 184
                    caption: "Buscar endereço"
                    objectName: "openAddressSearch"
                    selected: maps.showSearch
                    visible: !maps.showRoute
                    onClicked: maps.showSearch = true
                }
                MapButton {
                    width: 96
                    caption: "Rota"
                    objectName: "toggleRouting"
                    visible: !maps.showRoute && !maps.showSearch
                    selected: maps.showRouting
                    onClicked: maps.showRouting = !maps.showRouting
                }
                MapButton {
                    width: 122
                    objectName: "locateMe"
                    caption: "Localizar"
                    visible: !maps.showRoute && !maps.showSearch
                    selected: maps.locatePending
                    onClicked: {
                        maps.showGpsStatus = true
                        maps.locatePending = true
                        maps.locate()
                    }
                }
                MapButton {
                    width: 124
                    objectName: "routeToggle"
                    caption: maps.showRoute ? "Voltar ao mapa" : "Rota GPX"
                    visible: !maps.showSearch
                    onClicked: {
                        maps.showRoute = !maps.showRoute
                        maps.locatePending = false
                        maps.showRouting = false
                    }
                }
                MapButton {
                    width: 110
                    caption: "Recarregar"
                    visible: !maps.showRoute && !maps.showSearch && street.item && !!street.item.hint
                    onClicked: { maps.showGpsStatus = false; street.item.reload() }
                }
                Label {
                    anchors.verticalCenter: parent.verticalCenter
                    width: 280
                    elide: Text.ElideRight
                    font.pixelSize: 16
                    objectName: "mapStatus"
                    visible: !maps.showSearch
                    text: maps.showRoute ? routeLabel
                        : maps.showGpsStatus ? mapTiles.gpsStatus
                        : (street.item ? street.item.hint : "")
                }
            }

            Loader {
                id: street
                y: 56
                width: parent.width - (routePanel.visible ? routePanel.width + 8 : 0)
                height: parent.height - y
                active: !maps.showRoute
                visible: !maps.showSearch
                sourceComponent: StreetMap {
                    picking: routePanel.visible ? routePanel.picking : ""
                    onPointPicked: function(lon, lat) {
                        routing.setPoint(picking, lon, lat)
                        if (picking === "destination")
                            maps.destinationLabel = ""
                        routePanel.picking = ""
                    }
                }
            }

            RoutePanel {
                id: routePanel
                y: 56
                width: 250
                height: parent.height - y
                anchors.right: parent.right
                visible: maps.showRouting && !maps.showRoute && !maps.showSearch
                destinationLabel: maps.destinationLabel
                onVisibleChanged: if (!visible) picking = ""
            }

            Column {
                x: street.width - 54
                y: street.y + 12
                spacing: 6
                visible: !maps.showRoute && !maps.showSearch
                MapButton { width: 42; caption: "+"; onClicked: street.item.setZoom(street.item.zoom + 1) }
                MapButton { width: 42; caption: "−"; onClicked: street.item.setZoom(street.item.zoom - 1) }
            }

            Loader {
                y: 56
                width: parent.width
                height: parent.height - y
                active: maps.showSearch
                sourceComponent: AddressSearch {
                    nearLon: mapTiles.position.length === 2 ? mapTiles.position[0]
                           : street.item && street.item.zoom >= 7 ? street.item.centerX * 360 - 180 : 181
                    nearLat: mapTiles.position.length === 2 ? mapTiles.position[1]
                           : street.item && street.item.zoom >= 7 ? street.item.latitudeAt(street.item.centerY) : 86
                    onClosed: maps.showSearch = false
                    onResultSelected: function(field, lon, lat, label) {
                        routing.setPoint(field, lon, lat)
                        if (field === "destination")
                            maps.destinationLabel = label
                        maps.showSearch = false
                        maps.showRouting = true
                        street.item.centerOn(lon, lat, 15)
                    }
                }
            }

            Canvas {
                objectName: "routeCanvas"
                y: 90
                width: parent.width
                height: parent.height - y
                visible: maps.showRoute && routeSegments.length > 0
                onVisibleChanged: if (visible) requestPaint()
                onWidthChanged: requestPaint()
                onHeightChanged: requestPaint()
                onPaint: {
                    const ctx = getContext("2d")
                    ctx.reset()
                    ctx.fillStyle = "#19222c"
                    ctx.fillRect(0, 0, width, height)
                    let east = 0
                    let south = 0
                    for (const segment of routeSegments) {
                        for (const point of segment) {
                            east = Math.max(east, point[0])
                            south = Math.max(south, point[1])
                        }
                    }
                    const fit = Math.min((width - 48) / Math.max(east, 0.000001),
                                         (height - 48) / Math.max(south, 0.000001))
                    const left = (width - east * fit) / 2
                    const top = (height - south * fit) / 2
                    ctx.strokeStyle = "#59ded0"
                    ctx.lineWidth = 5
                    for (const segment of routeSegments) {
                        ctx.beginPath()
                        ctx.moveTo(left + segment[0][0] * fit, top + segment[0][1] * fit)
                        for (let i = 1; i < segment.length; ++i)
                            ctx.lineTo(left + segment[i][0] * fit, top + segment[i][1] * fit)
                        ctx.stroke()
                    }
                }
            }
        }
    }
}
