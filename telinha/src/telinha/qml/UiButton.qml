import QtQuick

Rectangle {
    id: button
    property string caption
    property color captionColor: theme.ink
    property int captionSize: 20
    property bool selected: false
    signal clicked
    AppColors { id: theme }
    height: 58
    radius: 12
    color: selected || tap.pressed ? theme.selected : theme.raised
    border.color: selected ? theme.accent : theme.outline
    opacity: enabled ? 1 : 0.45
    scale: tap.pressed ? 0.97 : 1
    Behavior on scale { NumberAnimation { duration: 110; easing.type: Easing.OutCubic } }
    Behavior on color { ColorAnimation { duration: 170 } }
    Accessible.role: Accessible.Button
    Accessible.name: caption
    Accessible.onPressAction: if (enabled) clicked()
    Text {
        anchors.fill: parent; anchors.margins: 10
        text: button.caption; color: button.captionColor
        font.pixelSize: button.captionSize; font.bold: button.selected
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
    TapHandler { id: tap; onTapped: button.clicked() }
}
