import QtQuick

Rectangle {
    id: map
    objectName: "streetMap"
    color: "#dee7ef"
    clip: true
    property int zoom: 2
    property real centerX: 0.5
    property real centerY: 0.5
    property string hint: ""
    property int reloadCount: 0
    property string picking: ""
    signal pointPicked(real lon, real lat)
    readonly property int tileSize: 256
    readonly property int countAcross: Math.pow(2, zoom)
    readonly property real worldSize: tileSize * countAcross
    readonly property real offsetX: width / 2 - centerX * worldSize
    readonly property real offsetY: height / 2 - centerY * worldSize

    Component.onCompleted: {
        const start = mapTiles.startPosition
        centerOn(start[0], start[1], start[2])
        updateViewport()
        scheduleTiles()
    }

    function lonX(lon) {
        return ((lon + 180) % 360 + 360) % 360 / 360
    }

    function latY(lat) {
        const radians = Math.max(-85, Math.min(85, lat)) * Math.PI / 180
        return (1 - Math.log(Math.tan(radians) + 1 / Math.cos(radians)) / Math.PI) / 2
    }

    function centerOn(lon, lat, level) {
        centerX = lonX(lon)
        centerY = latY(lat)
        setZoom(level)
    }

    function setZoom(value) {
        zoom = Math.max(1, Math.min(19, value))
        hint = ""
    }

    function updateViewport() {
        const halfX = width / (2 * worldSize)
        const halfY = height / (2 * worldSize)
        const west = ((centerX - halfX + 1) % 1) * 360 - 180
        const east = ((centerX + halfX + 1) % 1) * 360 - 180
        const north = latitudeAt(Math.max(0, centerY - halfY))
        const south = latitudeAt(Math.min(1, centerY + halfY))
        mapTiles.updateViewport(zoom, north, south, east, west)
    }

    onCenterXChanged: updateViewport()
    onCenterYChanged: updateViewport()
    onZoomChanged: updateViewport()
    onWidthChanged: updateViewport()
    onHeightChanged: updateViewport()

    function reload() {
        hint = ""
        ++reloadCount
    }

    Timer {
        id: retryAfterNetwork
        interval: 1500
        onTriggered: map.reload()
    }

    Connections {
        target: wifi
        function onAddressesChanged() {
            if (wifi.addresses)
                retryAfterNetwork.restart()
        }
        function onConnected() { retryAfterNetwork.restart() }
    }
    Connections {
        target: mapTiles
        function onSourceReady() { map.reload() }
        function onSourceChanged() {
            tileModel.clear()
            map.updateViewport()
            map.reload()
            map.scheduleTiles()
        }
        function onSourceError(message) { map.hint = message }
    }

    readonly property string tileBounds: {
        const side = Math.pow(2, zoom)
        const left = centerX * side - width / (2 * tileSize)
        const top = centerY * side - height / (2 * tileSize)
        return [zoom, Math.floor(left), Math.ceil(left + width / tileSize),
                Math.max(0, Math.floor(top)), Math.min(side, Math.ceil(top + height / tileSize))].join("/")
    }

    onTileBoundsChanged: scheduleTiles()

    function scheduleTiles() {
        if (!pinch.active)
            tileUpdate.restart()
    }

    Timer {
        id: tileUpdate
        interval: 90
        onTriggered: map.syncTiles()
    }

    Timer {
        id: backdropExpiry
        interval: 2500
        onTriggered: map.removeBackdrop()
    }

    function removeBackdrop() {
        backdropExpiry.stop()
        for (let i = tileModel.count - 1; i >= 0; --i) {
            if (tileModel.get(i).level !== zoom)
                tileModel.remove(i)
        }
    }

    function finishTransition() {
        if (tileUpdate.running || pinch.active)
            return
        for (let i = 0; i < tileRepeater.count; ++i) {
            const tile = tileRepeater.itemAt(i)
            if (tile && tile.level === zoom && !tile.tileReady)
                return
        }
        removeBackdrop()
    }

    function syncTiles() {
        if (pinch.active)
            return
        const [level, firstX, lastX, firstY, lastY] = tileBounds.split("/").map(Number)
        const side = Math.pow(2, level)
        const wanted = {}
        for (let row = firstY; row < lastY; ++row) {
            for (let column = firstX; column < lastX; ++column) {
                const placement = level + "/" + column + "/" + row
                wanted[placement] = { level: level, column: column, row: row, placement: placement,
                                      wrapped: ((column % side) + side) % side }
            }
        }

        let fallbackLevel = -1
        for (let i = 0; i < tileModel.count; ++i) {
            const tile = tileRepeater.itemAt(i)
            if (tile && tile.level !== level && tile.tileReady
                    && (fallbackLevel < 0 || Math.abs(tile.level - level) < Math.abs(fallbackLevel - level)))
                fallbackLevel = tile.level
        }
        for (let i = tileModel.count - 1; i >= 0; --i) {
            const entry = tileModel.get(i)
            const tile = tileRepeater.itemAt(i)
            if (wanted[entry.placement])
                delete wanted[entry.placement]
            else if (entry.level !== fallbackLevel || !tile || !tile.tileReady)
                tileModel.remove(i)
        }
        for (const placement in wanted)
            tileModel.append(wanted[placement])
        if (fallbackLevel >= 0 && !backdropExpiry.running)
            backdropExpiry.start()
        Qt.callLater(map.finishTransition)
    }

    ListModel { id: tileModel }

    Item {
        anchors.fill: parent
        Repeater {
            id: tileRepeater
            model: tileModel
            Image {
                required property int level
                required property int column
                required property int wrapped
                required property int row
                objectName: "streetTile"
                readonly property bool tileReady: status === Image.Ready
                readonly property string key: level + "/" + wrapped + "/" + row
                readonly property real drawnSize: map.tileSize * Math.pow(2, map.zoom - level)
                readonly property real worldShift: level === map.zoom ? 0
                    : Math.round(map.centerX - (column + 0.5) / Math.pow(2, level)) * map.worldSize
                x: column * drawnSize + map.offsetX + worldShift
                y: row * drawnSize + map.offsetY
                width: drawnSize
                height: drawnSize
                z: level === map.zoom ? 1 : 0
                asynchronous: true
                cache: mapTiles.provider !== "google"
                function loadTile() {
                    if (level !== map.zoom || tileReady)
                        return
                    const image = mapTiles.tile(level, wrapped, row)
                    if (image)
                        source = image
                }
                onTileReadyChanged: if (tileReady) Qt.callLater(map.finishTransition)
                Component.onCompleted: loadTile()
                Connections {
                    target: map
                    function onReloadCountChanged() { loadTile() }
                }
                Connections {
                    target: mapTiles
                    function onTileReady(tileKey, image) {
                        if (tileKey === key)
                            source = image
                    }
                    function onTileFailed(tileKey) {
                        if (tileKey === key && level === map.zoom)
                            map.hint = "Some tiles are unavailable. Check the internet connection."
                    }
                }
            }
        }
    }

    function wrapDistance(distance) {
        return distance - Math.round(distance)
    }

    function fitRoute() {
        const points = routing.points
        if (points.length < 2)
            return
        const origin = lonX(points[0][0])
        let minX = 0
        let maxX = 0
        let minY = 1
        let maxY = 0
        for (const point of points) {
            const x = wrapDistance(lonX(point[0]) - origin)
            const y = latY(point[1])
            minX = Math.min(minX, x)
            maxX = Math.max(maxX, x)
            minY = Math.min(minY, y)
            maxY = Math.max(maxY, y)
        }
        centerX = ((origin + (minX + maxX) / 2) % 1 + 1) % 1
        centerY = (minY + maxY) / 2
        const fit = Math.min((width - 56) / Math.max(0.000001, maxX - minX),
                             (height - 56) / Math.max(0.000001, maxY - minY))
        setZoom(Math.min(17, Math.floor(Math.log2(fit / tileSize))))
    }

    Connections {
        target: routing
        function onRouteReady() { map.fitRoute() }
    }

    function followPosition() {
        const position = routing.demoPosition.length === 2 ? routing.demoPosition : mapTiles.position
        if (routing.following && position.length === 2)
            centerOn(position[0], position[1], Math.max(zoom, 15))
    }

    Connections {
        target: mapTiles
        function onPositionChanged() { Qt.callLater(map.followPosition) }
    }
    Connections {
        target: routing
        function onProgressChanged() { Qt.callLater(map.followPosition) }
    }

    Canvas {
        id: routeLine
        objectName: "routeLine"
        anchors.fill: parent
        visible: routing.points.length > 0
        onWidthChanged: requestPaint()
        onHeightChanged: requestPaint()
        onVisibleChanged: requestPaint()
        Connections {
            target: map
            function onOffsetXChanged() { routeLine.requestPaint() }
            function onOffsetYChanged() { routeLine.requestPaint() }
            function onZoomChanged() { routeLine.requestPaint() }
        }
        onPaint: {
            const ctx = getContext("2d")
            ctx.clearRect(0, 0, width, height)
            const points = routing.points
            if (points.length < 2)
                return
            let lastX = map.wrapDistance(map.lonX(points[0][0]) - map.centerX)
            ctx.beginPath()
            for (let i = 0; i < points.length; ++i) {
                const adjustedX = map.lonX(points[i][0]) - map.centerX
                lastX += map.wrapDistance(adjustedX - lastX)
                const x = width / 2 + lastX * map.worldSize
                const y = map.offsetY + map.latY(points[i][1]) * map.worldSize
                if (i === 0)
                    ctx.moveTo(x, y)
                else
                    ctx.lineTo(x, y)
            }
            ctx.lineJoin = "round"
            ctx.lineCap = "round"
            ctx.strokeStyle = "#142d4e"
            ctx.lineWidth = 9
            ctx.stroke()
            ctx.strokeStyle = "#56bdff"
            ctx.lineWidth = 5
            ctx.stroke()
        }
    }

    Repeater {
        model: [routing.origin, routing.destination]
        Rectangle {
            required property var modelData
            required property int index
            visible: modelData.length === 2
            x: visible ? map.width / 2 + map.wrapDistance(map.lonX(modelData[0]) - map.centerX)
                         * map.worldSize - width / 2 : 0
            y: visible ? map.offsetY + map.latY(modelData[1]) * map.worldSize - height / 2 : 0
            width: 24
            height: width
            radius: width / 2
            color: index === 0 ? "#176e63" : "#ab3447"
            border.color: "white"
            Text { anchors.centerIn: parent; text: index === 0 ? "A" : "B"; color: "white" }
        }
    }

    function latitudeAt(y) {
        return Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180 / Math.PI
    }

    TapHandler {
        enabled: map.picking !== ""
        onTapped: function(point) {
            const x = (point.position.x - map.offsetX) / map.worldSize
            const y = Math.max(0, Math.min(1, (point.position.y - map.offsetY) / map.worldSize))
            const lon = ((x % 1 + 1) % 1) * 360 - 180
            const lat = map.latitudeAt(y)
            map.pointPicked(lon, Math.max(-85, Math.min(85, lat)))
        }
    }

    Rectangle {
        readonly property var activePosition: routing.demoPosition.length === 2
                                              ? routing.demoPosition : mapTiles.position
        visible: activePosition.length === 2
        width: 18
        height: width
        radius: width / 2
        color: routing.demoPosition.length === 2 ? "#ffc46b" : "#59ded0"
        border.color: "white"
        border.width: 3
        x: {
            if (!visible)
                return 0
            const distance = map.lonX(activePosition[0]) - map.centerX
            return map.width / 2 + (distance - Math.round(distance)) * map.worldSize - width / 2
        }
        y: visible ? map.offsetY + map.latY(activePosition[1]) * map.worldSize - height / 2 : 0
    }

    function applyPinch(startZoom, scale, anchorX, anchorY, position) {
        setZoom(Math.round(startZoom + Math.log2(Math.max(scale, 0.01))))
        const x = anchorX - (position.x - width / 2) / worldSize
        centerX = ((x % 1) + 1) % 1
        centerY = Math.max(0, Math.min(1, anchorY - (position.y - height / 2) / worldSize))
    }

    PinchHandler {
        id: pinch
        target: null
        minimumPointCount: 2
        maximumPointCount: 2
        rotationAxis.enabled: false
        property int startZoom: 0
        property real anchorX: 0
        property real anchorY: 0

        function updateMap() {
            if (active)
                map.applyPinch(startZoom, activeScale, anchorX, anchorY, centroid.position)
        }

        onActiveChanged: {
            if (active) {
                backdropExpiry.stop()
                startZoom = map.zoom
                anchorX = (centroid.position.x - map.offsetX) / map.worldSize
                anchorY = (centroid.position.y - map.offsetY) / map.worldSize
                if (routing.following)
                    routing.follow()
            } else {
                map.scheduleTiles()
            }
        }
        onScaleChanged: updateMap()
        onTranslationChanged: updateMap()
    }

    DragHandler {
        id: drag
        target: null
        property real startX: 0
        property real startY: 0

        onActiveChanged: {
            if (active) {
                startX = map.centerX
                startY = map.centerY
                if (routing.following)
                    routing.follow()
            }
        }
        onActiveTranslationChanged: {
            if (active && !pinch.active) {
                const x = startX - activeTranslation.x / map.worldSize
                map.centerX = ((x % 1) + 1) % 1
                map.centerY = Math.max(0, Math.min(1, startY - activeTranslation.y / map.worldSize))
            }
        }
    }

    Rectangle {
        anchors.left: parent.left
        anchors.bottom: parent.bottom
        width: credit.implicitWidth + 16
        height: credit.implicitHeight + 10
        color: "#e8f7faff"
        Text {
            id: credit
            anchors.centerIn: parent
            color: "#183451"
            text: mapTiles.attribution
            textFormat: Text.PlainText
        }
    }
    Rectangle {
        visible: routing.points.length > 0
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        width: routeCredit.implicitWidth + 16
        height: routeCredit.implicitHeight + 10
        color: "#e8f7faff"
        Text {
            id: routeCredit
            anchors.centerIn: parent
            color: "#183451"
            text: "Route: Valhalla / © OpenStreetMap contributors"
            textFormat: Text.PlainText
        }
    }
}
