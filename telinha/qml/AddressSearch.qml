import QtQuick

Rectangle {
    id: search
    color: "#f0f4f8"
    radius: 12
    property string field: "destination"
    property real nearLon: 0
    property real nearLat: 0
    signal resultSelected(string field, real lon, real lat, string label)
    signal closed

    component Button: Rectangle {
        id: button
        property string caption
        property bool selected: false
        signal clicked
        radius: 8
        height: 40
        color: selected || tap.pressed ? "#cfe4ff" : "#ffffff"
        border.color: "#d3dce7"
        opacity: enabled ? 1 : 0.55
        Text {
            anchors.fill: parent
            anchors.margins: 7
            verticalAlignment: Text.AlignVCenter
            horizontalAlignment: Text.AlignHCenter
            text: button.caption
            color: "#182e48"
            font.pixelSize: 17
            elide: Text.ElideRight
            textFormat: Text.PlainText
        }
        Accessible.role: Accessible.Button
        Accessible.name: caption
        Accessible.onPressAction: if (enabled) clicked()
        TapHandler { id: tap; onTapped: button.clicked() }
    }

    function submit() {
        if (address.text.trim().length >= 3 && !routing.searching)
            routing.search(address.text, nearLon, nearLat)
    }

    Row {
        x: 12
        y: 10
        spacing: 8
        Button {
            width: 92
            caption: "Origem"
            selected: search.field === "origin"
            onClicked: search.field = "origin"
        }
        Button {
            width: 92
            caption: "Destino"
            selected: search.field === "destination"
            onClicked: search.field = "destination"
        }
        Rectangle {
            width: search.width - 448
            height: 40
            radius: 8
            color: "white"
            border.color: "#b6cadf"
            Text {
                anchors.fill: parent
                anchors.margins: 10
                visible: !address.text.length
                text: "Endereço ou nome do lugar"
                color: "#66788e"
                verticalAlignment: Text.AlignVCenter
                font.pixelSize: 18
            }
            TextInput {
                id: address
                objectName: "addressInput"
                anchors.fill: parent
                anchors.margins: 8
                clip: true
                verticalAlignment: TextInput.AlignVCenter
                font.pixelSize: 18
                color: "#13253b"
                maximumLength: 160
                onAccepted: search.submit()
                Accessible.name: "Endereço"
            }
        }
        Button {
            width: 96
            caption: "Buscar"
            objectName: "searchAddress"
            enabled: address.text.trim().length >= 3 && !routing.searching
            onClicked: search.submit()
        }
        Button { width: 104; caption: "Fechar"; onClicked: search.closed() }
    }

    TouchKeyboard {
        id: keys
        x: 12
        y: 64
        inputItem: address
        keyPrefix: "addressKey"
    }

    Column {
        x: 702
        y: 64
        width: parent.width - x - 12
        spacing: 5
        Text {
            width: parent.width
            text: routing.searchStatus || "Resultados"
            wrapMode: Text.Wrap
            color: "#485a70"
            font.pixelSize: 15
        }
        ListView {
            width: parent.width
            height: search.height - 124
            clip: true
            spacing: 5
            model: routing.searchResults
            delegate: Button {
                required property var modelData
                required property int index
                objectName: "addressResult" + index
                width: ListView.view.width
                caption: modelData.label
                onClicked: search.resultSelected(search.field, modelData.lon, modelData.lat, modelData.label)
            }
        }
        Text { text: "Photon · OpenStreetMap"; color: "#485a70"; font.pixelSize: 13 }
    }

    Component.onCompleted: address.forceActiveFocus()
}
