import QtQuick

Item {
    id: gauge
    property string label
    property string unit
    property string lowLabel: "0"
    property string highLabel: ""
    property string valueObjectName: "gaugeValue"
    property real value: 0
    property real minimum: 0
    property real maximum: 100
    property bool available: true
    property color accent: colors.accent
    property real displayedValue: available ? Math.max(minimum, Math.min(maximum, value)) : minimum
    readonly property real progress: (displayedValue - minimum) / Math.max(1, maximum - minimum)
    readonly property real centerX: width / 2
    readonly property real centerY: height * 0.65
    readonly property real dialRadius: Math.min(width * 0.40, height * 0.48)
    AppColors { id: colors }

    Behavior on displayedValue {
        NumberAnimation { duration: 360; easing.type: Easing.OutCubic }
    }

    Text {
        anchors.horizontalCenter: parent.horizontalCenter
        y: 2
        text: gauge.label
        color: colors.muted
        font.pixelSize: gauge.width > 250 ? 17 : 15
        font.bold: true
        font.letterSpacing: 2
    }

    Canvas {
        id: dial
        anchors.fill: parent
        Connections {
            target: appearance
            function onChanged() { dial.requestPaint() }
        }
        onWidthChanged: requestPaint()
        onHeightChanged: requestPaint()
        onPaint: {
            const ctx = getContext("2d")
            ctx.reset()
            const start = Math.PI * 5 / 6
            const sweep = Math.PI * 4 / 3
            ctx.lineCap = "round"
            ctx.lineWidth = gauge.width > 250 ? 11 : 9
            ctx.beginPath()
            ctx.strokeStyle = colors.track
            ctx.arc(gauge.centerX, gauge.centerY, gauge.dialRadius, start, start + sweep)
            ctx.stroke()
            for (let i = 0; i <= 10; i++) {
                const angle = start + sweep * i / 10
                const inner = gauge.dialRadius - (i % 5 === 0 ? 22 : 16)
                const outer = gauge.dialRadius - 6
                ctx.beginPath()
                ctx.moveTo(gauge.centerX + Math.cos(angle) * inner,
                           gauge.centerY + Math.sin(angle) * inner)
                ctx.lineTo(gauge.centerX + Math.cos(angle) * outer,
                           gauge.centerY + Math.sin(angle) * outer)
                ctx.lineWidth = i % 5 === 0 ? 3 : 2
                ctx.strokeStyle = i % 5 === 0 ? colors.muted : colors.outline
                ctx.stroke()
            }
        }
    }

    Item {
        objectName: "gaugeNeedle"
        x: gauge.centerX - 3
        y: gauge.centerY - gauge.dialRadius + 31
        width: 6
        height: gauge.dialRadius - 31
        transformOrigin: Item.Bottom
        rotation: -120 + gauge.progress * 240
        Rectangle {
            anchors.fill: parent
            radius: 3
            color: gauge.available ? gauge.accent : colors.muted
        }
    }
    Rectangle {
        x: gauge.centerX - 9; y: gauge.centerY - 9
        width: 18; height: 18; radius: 9
        color: gauge.accent
        border.color: colors.surface; border.width: 3
    }
    Text {
        x: 12; y: gauge.centerY + gauge.dialRadius * 0.37
        text: gauge.lowLabel; color: colors.muted; font.pixelSize: 14
    }
    Text {
        x: gauge.width - width - 12
        y: gauge.centerY + gauge.dialRadius * 0.37
        text: gauge.highLabel; color: colors.muted; font.pixelSize: 14
    }
    Text {
        objectName: gauge.valueObjectName
        anchors.horizontalCenter: parent.horizontalCenter
        y: gauge.height - (gauge.width > 250 ? 68 : 60)
        text: gauge.available ? Math.round(gauge.displayedValue) : "—"
        color: colors.ink
        font.pixelSize: gauge.width > 250 ? 49 : 38
        font.bold: true
    }
    Text {
        anchors.horizontalCenter: parent.horizontalCenter
        y: gauge.height - 24
        text: gauge.unit
        color: gauge.accent
        font.pixelSize: 17
    }
}
