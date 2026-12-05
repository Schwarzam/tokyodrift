import QtQuick

Rectangle {
    id: search
    AppColors { id: theme }
    color: theme.surface
    radius: 12
    property string field: "destination"
    property string originLabel: ""
    property string destinationLabel: ""
    property real nearLon: 0
    property real nearLat: 0
    property bool assigning: false
    readonly property Item currentInput: field === "origin" ? originInput : destinationInput
    readonly property bool readyToRoute: routing.destination.length === 2
                                         && destinationInput.text === destinationLabel
                                         && ((routing.origin.length === 2 && originInput.text === originLabel)
                                             || (originInput.text === "" && mapTiles.position.length === 2))
    signal resultSelected(string field, real lon, real lat, string label)
    signal gpsOriginRequested
    signal labelsSwapped(string origin, string destination)
    signal routeRequested(bool navigate)
    signal closed

    component Button: Rectangle {
        id: button
        property string caption
        signal clicked
        width: 216
        height: 42
        radius: 8
        color: tap.pressed ? theme.selected : theme.raised
        border.color: theme.outline
        opacity: enabled ? 1 : 0.5
        Text {
            anchors.fill: parent
            anchors.margins: 6
            text: button.caption
            color: theme.ink
            font.pixelSize: 17
            verticalAlignment: Text.AlignVCenter
            horizontalAlignment: Text.AlignHCenter
            elide: Text.ElideRight
            textFormat: Text.PlainText
        }
        Accessible.role: Accessible.Button
        Accessible.name: caption
        Accessible.onPressAction: if (enabled) clicked()
        TapHandler { id: tap; onTapped: if (button.enabled) button.clicked() }
    }

    function activate(name) {
        field = name
        routing.clearSearch()
        debounce.stop()
    }

    function changed(name) {
        if (assigning || field !== name)
            return
        routing.clearSearch()
        if (currentInput.text.trim().length >= 3)
            debounce.restart()
        else
            debounce.stop()
    }

    function submit() {
        debounce.stop()
        routing.search(currentInput.text, nearLon, nearLat)
    }

    function choose(result) {
        assigning = true
        if (field === "origin") {
            originLabel = result.label
            originInput.text = result.label
        } else {
            destinationLabel = result.label
            destinationInput.text = result.label
        }
        assigning = false
        resultSelected(field, result.lon, result.lat, result.label)
        routing.clearSearch()
        debounce.stop()
        if (field === "destination" && routing.origin.length === 0 && mapTiles.position.length !== 2) {
            field = "origin"
            originInput.forceActiveFocus()
        } else if (field === "origin" && routing.destination.length === 0) {
            field = "destination"
            destinationInput.forceActiveFocus()
        }
    }

    function swap() {
        if (routing.origin.length !== 2 || routing.destination.length !== 2)
            return
        routing.swapPoints()
        const oldOrigin = originLabel
        assigning = true
        originLabel = destinationLabel
        destinationLabel = oldOrigin
        originInput.text = originLabel
        destinationInput.text = destinationLabel
        assigning = false
        labelsSwapped(originLabel, destinationLabel)
        routing.clearSearch()
    }

    Timer { id: debounce; interval: 650; onTriggered: search.submit() }

    Text {
        x: 14; y: 7
        text: "PLAN YOUR ROUTE"
        color: theme.muted
        font.pixelSize: 15
        font.bold: true
    }

    component PlaceField: Rectangle {
        id: box
        property string label
        property alias input: entry
        signal selected
        width: 670; height: 48; radius: 9
        color: entry.activeFocus ? theme.selected : theme.raised
        border.color: entry.activeFocus ? theme.accent : theme.outline
        Text {
            x: 10; y: 13; width: 78
            text: box.label
            color: theme.muted
            font.pixelSize: 16
            font.bold: true
        }
        TextInput {
            id: entry
            x: 88; y: 7
            width: parent.width - 98; height: 34
            color: theme.ink
            font.pixelSize: 20
            verticalAlignment: TextInput.AlignVCenter
            clip: true
            maximumLength: 160
            onActiveFocusChanged: if (activeFocus) box.selected()
            onAccepted: search.submit()
        }
    }

    PlaceField {
        id: from
        x: 12; y: 35
        label: "FROM"
        input.objectName: "originInput"
        input.text: search.originLabel
        onSelected: search.activate("origin")
        input.onTextChanged: search.changed("origin")
    }
    PlaceField {
        id: to
        x: 12; y: 91
        label: "TO"
        input.objectName: "addressInput"
        input.text: search.destinationLabel
        onSelected: search.activate("destination")
        input.onTextChanged: search.changed("destination")
    }
    readonly property Item originInput: from.input
    readonly property Item destinationInput: to.input

    Text {
        x: 14; y: 149
        width: 668
        text: routing.searchStatus || "Suggestions appear as you type"
        color: theme.muted
        font.pixelSize: 15
        elide: Text.ElideRight
    }
    ListView {
        x: 12; y: 178
        width: 670; height: 105
        clip: true
        spacing: 3
        model: routing.searchResults
        delegate: Button {
            required property var modelData
            required property int index
            objectName: "addressResult" + index
            width: ListView.view.width
            height: 40
            caption: modelData.label
            onClicked: search.choose(modelData)
        }
    }
    TouchKeyboard {
        x: 12; y: 290
        inputItem: search.currentInput
        keyPrefix: "addressKey"
    }

    Column {
        x: 702; y: 14
        width: parent.width - x - 12
        spacing: 10
        Button {
            width: parent.width
            caption: "Use GPS as origin"
            enabled: mapTiles.position.length === 2
            onClicked: {
                search.assigning = true
                search.originLabel = ""
                originInput.text = ""
                search.assigning = false
                search.gpsOriginRequested()
            }
        }
        Button {
            objectName: "swapRoute"
            width: parent.width
            caption: "⇅  Swap places"
            enabled: routing.origin.length === 2 && routing.destination.length === 2
            onClicked: search.swap()
        }
        Button {
            objectName: "searchAddress"
            width: parent.width
            caption: "Search now"
            enabled: search.currentInput.text.trim().length >= 3
            onClicked: search.submit()
        }
        Button {
            objectName: "previewRoute"
            width: parent.width
            caption: "Preview route"
            enabled: search.readyToRoute && !routing.busy
            onClicked: search.routeRequested(false)
        }
        Button {
            objectName: "navigateRoute"
            width: parent.width
            caption: mapTiles.position.length === 2 ? "Go · Navigate" : "Go · Demo nav"
            enabled: search.readyToRoute
                     && (mapTiles.position.length === 2 || routing.demoAvailable) && !routing.busy
            onClicked: search.routeRequested(true)
        }
        Button {
            objectName: "closeAddressSearch"
            width: parent.width
            caption: "Back to map"
            onClicked: search.closed()
        }
        Text {
            width: parent.width
            text: "Suggestions: Photon / OpenStreetMap"
            color: theme.muted
            font.pixelSize: 13
            wrapMode: Text.Wrap
        }
    }

    Component.onCompleted: destinationInput.forceActiveFocus()
}
