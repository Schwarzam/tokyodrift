import QtQuick

Canvas {
    id: icon
    property string kind: "dash"
    property color strokeColor: "white"
    width: 30
    height: 30
    onKindChanged: requestPaint()
    onStrokeColorChanged: requestPaint()

    onPaint: {
        const ctx = getContext("2d")
        ctx.reset()
        ctx.strokeStyle = strokeColor
        ctx.fillStyle = strokeColor
        ctx.lineWidth = 2.3
        ctx.lineCap = "round"
        ctx.lineJoin = "round"
        if (kind === "dash") {
            ctx.beginPath(); ctx.arc(15, 17, 11, Math.PI, 2 * Math.PI); ctx.stroke()
            ctx.beginPath(); ctx.moveTo(15, 17); ctx.lineTo(21, 11); ctx.stroke()
            ctx.beginPath(); ctx.moveTo(6, 22); ctx.lineTo(24, 22); ctx.stroke()
        } else if (kind === "music") {
            ctx.beginPath(); ctx.moveTo(13, 20); ctx.lineTo(13, 6)
            ctx.lineTo(24, 4); ctx.lineTo(24, 18); ctx.stroke()
            ctx.beginPath(); ctx.arc(9, 23, 3.5, 0, 2 * Math.PI)
            ctx.arc(20, 21, 3.5, 0, 2 * Math.PI); ctx.fill()
        } else if (kind === "phone") {
            ctx.beginPath(); ctx.rect(8, 2, 14, 26); ctx.stroke()
            ctx.beginPath(); ctx.moveTo(12, 6); ctx.lineTo(18, 6)
            ctx.moveTo(14, 24); ctx.lineTo(16, 24); ctx.stroke()
        } else if (kind === "map") {
            ctx.beginPath(); ctx.moveTo(5, 7); ctx.lineTo(12, 4)
            ctx.lineTo(19, 7); ctx.lineTo(26, 4); ctx.lineTo(26, 23)
            ctx.lineTo(19, 26); ctx.lineTo(12, 23); ctx.lineTo(5, 26); ctx.closePath()
            ctx.moveTo(12, 4); ctx.lineTo(12, 23)
            ctx.moveTo(19, 7); ctx.lineTo(19, 26); ctx.stroke()
        } else if (kind === "wifi") {
            for (let radius of [12, 8, 4]) {
                ctx.beginPath(); ctx.arc(15, 22, radius, 1.22 * Math.PI, 1.78 * Math.PI); ctx.stroke()
            }
            ctx.beginPath(); ctx.arc(15, 23, 2, 0, 2 * Math.PI); ctx.fill()
        } else if (kind === "sun") {
            ctx.beginPath(); ctx.arc(15, 15, 5, 0, 2 * Math.PI); ctx.stroke()
            for (let i = 0; i < 8; ++i) {
                const angle = i * Math.PI / 4
                ctx.beginPath()
                ctx.moveTo(15 + Math.cos(angle) * 9, 15 + Math.sin(angle) * 9)
                ctx.lineTo(15 + Math.cos(angle) * 12, 15 + Math.sin(angle) * 12)
                ctx.stroke()
            }
        } else if (kind === "moon") {
            ctx.beginPath(); ctx.arc(15, 15, 11, 0.35 * Math.PI, 1.65 * Math.PI)
            ctx.arc(19, 10, 8, 1.48 * Math.PI, 0.52 * Math.PI, true); ctx.stroke()
        }
    }
}
