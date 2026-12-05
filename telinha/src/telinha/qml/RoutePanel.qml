import QtQuick

Rectangle {
    id: panel
    AppColors { id: theme }
    property string picking: ""
    property string destinationLabel: ""
    color: theme.surface
    border.color: theme.outline
    radius: 8

    component Line: Text {
        color: theme.ink
        font.pixelSize: 16
        wrapMode: Text.Wrap
        textFormat: Text.PlainText
    }

    component Button: Rectangle {
        id: button
        property string caption
        signal clicked
        height: 36
        radius: 6
        opacity: enabled ? 1 : 0.5
        color: tap.pressed ? theme.selected : theme.raised
        border.color: theme.outline
        Accessible.role: Accessible.Button
        Accessible.name: caption
        Accessible.onPressAction: if (enabled) clicked()
        Line {
            anchors.centerIn: parent
            text: button.caption
        }
        TapHandler { id: tap; onTapped: button.clicked() }
    }

    Column {
        x: 10
        y: 8
        width: parent.width - 20
        spacing: 6

        Row {
            spacing: 6
            Button {
                width: 112
                caption: "Origem"
                objectName: "pickOrigin"
                onClicked: panel.picking = "origin"
            }
            Button {
                width: 112
                caption: "Destino"
                objectName: "pickDestination"
                onClicked: panel.picking = "destination"
            }
        }

        Row {
            spacing: 6
            Button {
                width: 112
                caption: "Usar GPS"
                enabled: mapTiles.position.length === 2
                onClicked: { panel.picking = ""; routing.useGpsOrigin() }
            }
            Button {
                width: 112
                caption: "Calcular"
                objectName: "calculateRoute"
                enabled: routing.canRoute && !routing.busy
                onClicked: { panel.picking = ""; routing.calculate() }
            }
        }

        Line {
            width: parent.width
            maximumLineCount: 2
            elide: Text.ElideRight
            text: panel.picking === "origin" ? "Toque no mapa para marcar a origem."
                : panel.picking === "destination" ? "Toque no mapa para marcar o destino."
                : routing.status || routing.summary
                  || (routing.canRoute ? (routing.destination.length && panel.destinationLabel
                                          ? panel.destinationLabel : "Origem e destino selecionados.")
                      : routing.destination.length ? "Marque a origem ou use o GPS."
                      : "Busque um endereço ou marque o destino no mapa.")
        }

        Line {
            width: parent.width
            visible: routing.points.length > 0
            maximumLineCount: 2
            elide: Text.ElideRight
            text: routing.instruction
        }

        Button {
            width: 160
            caption: "Ver exemplo"
            visible: !routing.points.length && panel.picking === ""
            enabled: !routing.busy
            onClicked: routing.example()
        }

        Row {
            visible: routing.points.length > 0
            spacing: 6
            Button { width: 44; caption: "‹"; onClicked: routing.browse(-1) }
            Button { width: 44; caption: "›"; onClicked: routing.browse(1) }
            Button {
                width: 112
                caption: routing.following ? "Prévia"
                         : mapTiles.position.length === 2 ? "Acompanhar" : "Demo guia"
                enabled: routing.following || mapTiles.position.length === 2 || routing.demoAvailable
                onClicked: routing.follow()
            }
        }
    }
}
