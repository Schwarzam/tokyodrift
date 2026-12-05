import QtQuick

Item {
    id: maps
    AppColors { id: theme }
    property bool showRouting: false
    property bool showSearch: false
    property bool showSavedRoute: false
    property bool locatePending: false
    property bool showGpsStatus: false
    property bool pendingNavigation: false
    property string originLabel: ""
    property string destinationLabel: ""

    component MapButton: UiButton {
        height: 44
        radius: 10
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

    Connections {
        target: routing
        function onRouteReady() {
            maps.showRouting = true
            if (maps.pendingNavigation
                    && (mapTiles.position.length === 2 || routing.demoAvailable)
                    && !routing.following)
                routing.follow()
            maps.pendingNavigation = false
        }
    }

    Loader {
        id: street
        anchors.fill: parent
        sourceComponent: StreetMap {
            picking: routePanel.visible ? routePanel.picking : ""
            onPointPicked: function(lon, lat) {
                routing.setPoint(picking, lon, lat)
                if (picking === "destination")
                    maps.destinationLabel = lat.toFixed(4) + ", " + lon.toFixed(4)
                else if (picking === "origin")
                    maps.originLabel = lat.toFixed(4) + ", " + lon.toFixed(4)
                routePanel.picking = ""
            }
        }
    }

    Rectangle {
        x: 10; y: 10
        width: 468; height: 56; radius: 14
        color: theme.surface
        border.color: theme.outline
        Row {
            anchors.centerIn: parent
            spacing: 7
            MapButton {
                objectName: "openAddressSearch"
                width: 250
                caption: "⌕  Buscar destino ou origem"
                onClicked: maps.showSearch = true
            }
            MapButton {
                objectName: "toggleRouting"
                width: 94
                caption: "Rota"
                selected: maps.showRouting
                onClicked: maps.showRouting = !maps.showRouting
            }
            MapButton {
                objectName: "locateMe"
                width: 94
                caption: "GPS"
                selected: maps.locatePending
                onClicked: {
                    maps.showGpsStatus = true
                    maps.locatePending = true
                    maps.locate()
                }
            }
        }
    }

    MapButton {
        objectName: "mapSourceToggle"
        x: parent.width - 208; y: 16
        width: 190
        visible: mapTiles.googleAvailable
        selected: mapTiles.provider === "google"
        caption: "↔ " + mapTiles.sourceName
        onClicked: mapTiles.selectSource(mapTiles.provider === "google" ? "osm" : "google")
    }

    Rectangle {
        x: 14; y: 74
        width: Math.min(560, statusText.implicitWidth + 24)
        height: 38
        radius: 9
        color: theme.surface
        border.color: theme.outline
        visible: statusText.text.length > 0 && !routePanel.visible
        Text {
            id: statusText
            objectName: "mapStatus"
            anchors.fill: parent
            anchors.margins: 10
            color: theme.ink
            font.pixelSize: 15
            elide: Text.ElideRight
            text: maps.showGpsStatus ? mapTiles.gpsStatus : (street.item ? street.item.hint : "")
        }
    }

    RoutePanel {
        id: routePanel
        objectName: "routePanel"
        x: 12; y: 76
        width: 250; height: 298
        visible: maps.showRouting && !maps.showSearch && !maps.showSavedRoute
        destinationLabel: maps.destinationLabel
        onVisibleChanged: if (!visible) picking = ""
    }

    Column {
        x: parent.width - 62
        y: 78
        spacing: 6
        MapButton {
            width: 46
            caption: "+"
            onClicked: street.item.setZoom(street.item.zoom + 1)
        }
        MapButton {
            width: 46
            caption: "−"
            onClicked: street.item.setZoom(street.item.zoom - 1)
        }
        MapButton {
            width: 46
            caption: "⟳"
            visible: street.item && !!street.item.hint
            onClicked: street.item.reload()
        }
    }

    Rectangle {
        id: guidance
        objectName: "guidanceCard"
        x: 12
        y: parent.height - height - 16
        width: Math.min(parent.width - 88, 620)
        height: 108
        radius: 14
        color: theme.surface
        border.color: theme.outline
        visible: routing.points.length > 0 && !maps.showSearch && !maps.showSavedRoute

        Text {
            x: 16; y: 12
            width: parent.width - 32
            text: routing.following
                  ? (routing.demoPosition.length === 2 ? "DEMO GUIDANCE" : "GUIDANCE")
                  : "ROUTE PREVIEW"
            color: theme.accent
            font.pixelSize: 13; font.bold: true; font.letterSpacing: 1
        }
        Text {
            objectName: "nextManeuver"
            x: 16; y: 34
            width: parent.width - 32
            text: routing.instruction
            color: theme.ink
            font.pixelSize: 20; font.bold: true
            elide: Text.ElideRight
        }
        Text {
            x: 16; y: 72
            width: 310
            text: routing.summary + (routing.stepLabel ? "  ·  " + routing.stepLabel : "")
            color: theme.muted
            font.pixelSize: 15
            elide: Text.ElideRight
        }
        Row {
            anchors.right: parent.right
            anchors.rightMargin: 12
            y: 67
            spacing: 6
            MapButton {
                width: 44; height: 34
                caption: "‹"
                onClicked: routing.browse(-1)
            }
            MapButton {
                width: 44; height: 34
                caption: "›"
                onClicked: routing.browse(1)
            }
            MapButton {
                objectName: "guideToggle"
                width: 138; height: 34
                captionSize: 15
                caption: routing.following ? "Stop guide"
                         : mapTiles.position.length === 2 ? "Start guide" : "Demo guide"
                enabled: routing.following || mapTiles.position.length === 2 || routing.demoAvailable
                onClicked: routing.follow()
            }
        }
    }

    MapButton {
        objectName: "routeToggle"
        x: parent.width - 176
        y: parent.height - 66
        width: 158
        caption: "Saved GPX"
        visible: routeSegments.length > 0 && !maps.showSavedRoute
        onClicked: maps.showSavedRoute = true
    }

    Rectangle {
        anchors.fill: parent
        visible: maps.showSavedRoute
        color: theme.surface
        Canvas {
            id: routeCanvas
            objectName: "routeCanvas"
            anchors.fill: parent
            onVisibleChanged: if (visible) requestPaint()
            onWidthChanged: requestPaint()
            onHeightChanged: requestPaint()
            Connections {
                target: appearance
                function onChanged() { routeCanvas.requestPaint() }
            }
            onPaint: {
                const ctx = getContext("2d")
                ctx.reset()
                ctx.fillStyle = theme.surface
                ctx.fillRect(0, 0, width, height)
                let east = 0, south = 0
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
                ctx.strokeStyle = theme.accent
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
        Text {
            x: 20; y: 16
            text: routeLabel
            color: theme.ink
            font.pixelSize: 19
        }
        MapButton {
            x: parent.width - 176; y: 12
            width: 158
            caption: "Back to map"
            onClicked: maps.showSavedRoute = false
        }
    }

    Loader {
        anchors.fill: parent
        active: maps.showSearch
        sourceComponent: AddressSearch {
            originLabel: maps.originLabel || (routing.origin.length === 2
                         ? routing.origin[1].toFixed(4) + ", " + routing.origin[0].toFixed(4) : "")
            destinationLabel: maps.destinationLabel || (routing.destination.length === 2
                              ? routing.destination[1].toFixed(4) + ", "
                                + routing.destination[0].toFixed(4) : "")
            nearLon: mapTiles.position.length === 2 ? mapTiles.position[0]
                   : street.item && street.item.zoom >= 7 ? street.item.centerX * 360 - 180 : 181
            nearLat: mapTiles.position.length === 2 ? mapTiles.position[1]
                   : street.item && street.item.zoom >= 7 ? street.item.latitudeAt(street.item.centerY) : 86
            onClosed: {
                routing.clearSearch()
                maps.showSearch = false
            }
            onResultSelected: function(field, lon, lat, label) {
                routing.setPoint(field, lon, lat)
                if (field === "destination")
                    maps.destinationLabel = label
                else
                    maps.originLabel = label
                maps.showRouting = true
                street.item.centerOn(lon, lat, 15)
            }
            onGpsOriginRequested: {
                maps.originLabel = ""
                routing.useGpsOrigin()
            }
            onLabelsSwapped: function(origin, destination) {
                maps.originLabel = origin
                maps.destinationLabel = destination
            }
            onRouteRequested: function(navigate) {
                routing.clearSearch()
                maps.showSearch = false
                maps.showRouting = true
                if (routing.points.length > 0) {
                    if (navigate && !routing.following)
                        routing.follow()
                } else {
                    maps.pendingNavigation = navigate
                    routing.calculate()
                }
            }
        }
    }
}
