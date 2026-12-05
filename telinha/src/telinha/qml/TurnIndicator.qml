import QtQuick

Item {
    id: indicator
    property bool active: false
    property bool pointsLeft: true
    property bool lit: false
    AppColors { id: colors }

    onActiveChanged: lit = active
    Timer {
        interval: 480
        running: indicator.active
        repeat: true
        onTriggered: indicator.lit = !indicator.lit
    }
    opacity: active && lit ? 1 : 0.18
    Behavior on opacity { NumberAnimation { duration: 90 } }

    Canvas {
        id: arrow
        anchors.fill: parent
        Connections {
            target: appearance
            function onChanged() { arrow.requestPaint() }
        }
        onPaint: {
            const ctx = getContext("2d")
            ctx.reset()
            ctx.fillStyle = colors.accent
            ctx.beginPath()
            if (indicator.pointsLeft) {
                ctx.moveTo(4, height / 2)
                ctx.lineTo(width * 0.48, 3)
                ctx.lineTo(width * 0.48, height * 0.31)
                ctx.lineTo(width - 3, height * 0.31)
                ctx.lineTo(width - 3, height * 0.69)
                ctx.lineTo(width * 0.48, height * 0.69)
                ctx.lineTo(width * 0.48, height - 3)
            } else {
                ctx.moveTo(width - 4, height / 2)
                ctx.lineTo(width * 0.52, 3)
                ctx.lineTo(width * 0.52, height * 0.31)
                ctx.lineTo(3, height * 0.31)
                ctx.lineTo(3, height * 0.69)
                ctx.lineTo(width * 0.52, height * 0.69)
                ctx.lineTo(width * 0.52, height - 3)
            }
            ctx.closePath()
            ctx.fill()
        }
    }
}
