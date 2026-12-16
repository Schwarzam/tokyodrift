"""Low-power instrument cluster. One asynchronous request at a time."""
import json
import math
import os
import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QUrl, QRect, QPoint
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygon
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PyQt6.QtWidgets import QApplication, QWidget


RED = QColor("#ff4935")
CENTER = Qt.AlignmentFlag.AlignCenter
# Field, unit, range, dynamic paint area
GAUGES = (
    ("speed", "km/h", 0, 240, QRect(450, 135, 420, 144)),
    ("rpm", "RPM", 0, 8000, QRect(940, 145, 280, 115)),
    ("analog_temp", "°C", 40, 135, QRect(55, 320, 270, 72)),
    ("digital_temp", "°C", 40, 135, QRect(355, 320, 270, 72)),
    ("throttle", "%", 0, 100, QRect(655, 320, 270, 72)),
    ("fuel", "%", 0, 100, QRect(955, 320, 270, 72)),
)


LAMPS = ("left_turn", "low_beam", "high_beam", "battery_warning", "oil_warning", "right_turn")
GREEN = QColor("#53f58b")


def paint_lamp(p, name, active):
    color = {"high_beam": QColor("#50a4ff"), "battery_warning": RED, "oil_warning": RED}.get(name, GREEN)
    if not active:
        color = color.darker(550)
    p.setPen(QPen(color, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    if name.endswith("_turn"):
        if name == "right_turn":
            p.translate(40, 0)
            p.scale(-1, 1)
        p.setBrush(color)
        p.drawPolygon(QPolygon([QPoint(x, y) for x, y in
                               [(2, 16), (17, 3), (17, 10), (37, 10), (37, 22), (17, 22), (17, 29)]]))
    elif name.endswith("_beam"):
        lens = QPainterPath()
        lens.moveTo(18, 4)
        lens.cubicTo(44, 4, 44, 28, 18, 28)
        lens.quadTo(13, 16, 18, 4)
        p.drawPath(lens)
        slope = 6 if name == "low_beam" else 0
        for y in (6, 14, 22):
            p.drawLine(2, y+slope, 11, y)
    elif name == "battery_warning":
        p.drawRect(3, 8, 34, 21)
        for x in (8, 26):
            p.drawLine(x, 4, x+6, 4)
            p.drawLine(x, 18, x+6, 18)
        p.drawLine(29, 15, 29, 21)
    else:
        p.drawPolygon(QPolygon([QPoint(x, y) for x, y in
                               [(3, 10), (20, 10), (23, 14), (34, 9), (23, 25), (11, 25)]]))
        p.drawLine(13, 10, 13, 5)
        p.drawLine(8, 5, 18, 5)
        p.drawEllipse(31, 19, 5, 7)


class Dashboard(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Telinha instruments")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.configure(json.loads((Path(__file__).resolve().parents[1] / "web/dash-s2000.json").read_text()))
        self.draw({}, "Connecting")
        self.network = QNetworkAccessManager(self)
        self.network.finished.connect(self.received)
        base = os.getenv("TELINHA_UI_URL", "http://127.0.0.1:8765/")
        self.request = QNetworkRequest(QUrl(base.rstrip("/") + "/api/telemetry"))
        self.request.setTransferTimeout(1000)
        self.fetch()

    def configure(self, layout):
        self.layout = layout
        self.accent = QColor(layout["accent"])
        self.digits = QColor(layout["digits"])
        fields = {entry[0]: entry[:4] for entry in GAUGES}
        order = ["speed", "rpm", *layout["gauges"]]
        areas = [QRect(entry[4]) for entry in GAUGES]
        areas[0].moveLeft(layout["speedX"])
        areas[1].moveLeft(layout["rpmX"])
        self.gauges = [(*fields[key], area) for key, area in zip(order, areas)]
        self.image = self.make_background()
        self.background = self.image.copy()
        self.last = None
        self.update()

    def fetch(self):
        self.network.get(self.request)

    def received(self, reply):
        frame = {}
        if reply.error() == QNetworkReply.NetworkError.NoError:
            try:
                frame = json.loads(bytes(reply.readAll()))
            except ValueError:
                pass
        reply.deleteLater()
        reading = frame.get("reading") if isinstance(frame, dict) else None
        valid = isinstance(reading, dict) and bool(reading)
        status = ("Simulation" if frame.get("simulation") else "Live dash data") if valid else "Dash data unavailable"
        if isinstance(frame, dict):
            if (frame.get("layout") or {}).get("gauges") and frame["layout"] != self.layout:
                self.configure(frame["layout"])
            if frame.get("recording"):
                status = "REC · " + status
        self.draw(reading if valid else {}, status)
        QTimer.singleShot(125 if valid else 1000, self.fetch)

    @staticmethod
    def font(size, bold=False):
        font = QFont("DejaVu Sans")
        font.setPixelSize(size)
        font.setBold(bold)
        return font

    def make_background(self):
        image = QImage(1280, 400, QImage.Format.Format_RGB32)
        image.fill(QColor(self.layout["background"]))
        p = QPainter(image)
        self.bars = []
        for i in range(81):
            x = 40 + i*15
            y = 58 + round(self.layout["tachRise"]*(1-i/80)**4)
            color = RED if i >= 70 else self.accent
            height = 13 if i % 5 == 0 else 5
            p.fillRect(x, y-height-3, 2, height, color)
            if i % 10 == 0:
                p.setFont(self.font(32, True))
                p.setPen(color)
                p.drawText(QRect(x-20, y-58, 40, 40), CENTER, str(i//10))
            if i < 80:
                bar = QRect(x+1, y, 12, 44)
                self.bars.append((bar, color))
                p.fillRect(bar, color.darker(500))
        p.setPen(self.accent)
        p.setFont(self.font(19, True))
        p.drawText(1060, 134, "×1000 RPM")
        p.drawText(self.layout["speedX"] + 355, 247, "km/h")
        for key, _, _, _, rect in self.gauges[2:]:
            p.drawText(QRect(rect.x(), 290, rect.width(), 30), CENTER, key.replace("_", " ").upper())
        p.fillRect(40, 281, 1200, 2, self.accent.darker(300))
        p.end()
        return image

    @staticmethod
    def gauge_state(value, low, high, width):
        # Ignore sensor jitter that changes neither the label nor the bar.
        if not isinstance(value, (float, int)) or not math.isfinite(value):
            return "—", 0
        fraction = max(0, min(1, (value-low)/(high-low)))
        return str(round(value)), round(width*fraction)

    def draw(self, reading, status):
        values = tuple(self.gauge_state(reading.get(key), low, high, len(self.bars) if key == "rpm" else rect.width())
                       for key, _, low, high, rect in self.gauges)
        lamps = tuple(reading.get(key) is True and
                      (not key.endswith("_turn") or reading.get("turn_lit", True)) for key in LAMPS)
        if (values, status, lamps) == self.last:
            return
        p = QPainter(self.image)
        for index, name in enumerate(LAMPS):
            if self.last and self.last[2][index] == lamps[index]:
                continue
            area = QRect(self.layout["lampsX"] + index*48, self.layout["lampsY"], 44, 36)
            p.drawImage(area, self.background, area)
            p.save()
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.translate(area.x()+2, area.y()+2)
            paint_lamp(p, name, lamps[index])
            p.restore()
            self.update(area)
        if not self.last or status != self.last[1]:
            header = QRect(38, 8, 300, 40) if self.layout["tachRise"] else QRect(882, 230, 340, 40)
            p.drawImage(header, self.background, header)
            p.setFont(self.font(16, True))
            p.setPen(QColor("#edb481"))
            p.drawText(header, Qt.AlignmentFlag.AlignVCenter, status.upper())
            self.update(header)
        for i, (key, unit, _, _, area) in enumerate(self.gauges):
            number, pixels = values[i]
            if self.last and self.last[0][i] == values[i]:
                continue
            p.drawImage(area, self.background, area)
            p.setPen(self.digits)
            if key == "speed":
                p.setFont(self.font(134, True))
                p.drawText(area.adjusted(0, 0, -60, 0), CENTER, number)
            elif key == "rpm":
                previous = self.last[0][i][1] if self.last else 0
                for bar, color in self.bars[min(previous, pixels):max(previous, pixels)]:
                    p.fillRect(bar, color if pixels > previous else color.darker(500))
                    self.update(bar)
                p.setFont(self.font(64, True))
                p.drawText(area.adjusted(0, 0, 0, -25), CENTER, number)
                p.setFont(self.font(20, True))
                p.drawText(area.adjusted(0, 84, 0, 0), CENTER, unit)
            else:
                p.setFont(self.font(37, True))
                p.drawText(area.adjusted(0, 0, 0, -20), CENTER, f"{number} {unit}")
                for offset in range(0, area.width(), 15):
                    color = self.accent if offset < pixels else self.accent.darker(500)
                    p.fillRect(area.x()+offset, 376, 12, 12, color)
            self.update(area)
        p.end()
        self.last = values, status, lamps
        if self.size() != self.image.size():
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(self.rect(), self.image)
        painter.end()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Dashboard()
    window.showFullScreen()
    sys.exit(app.exec())
