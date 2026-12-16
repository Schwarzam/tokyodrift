"""Low-power instrument cluster. One asynchronous request at a time."""
import json
import math
import os
import sys

from PyQt6.QtCore import Qt, QTimer, QUrl, QRect, QRectF
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QLinearGradient, QPainterPath
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PyQt6.QtWidgets import QApplication, QWidget

GAUGES = (
    ("speed", "SPEED", "km/h", 0, 240, "#80e7f3"),
    ("rpm", "ENGINE SPEED", "rpm", 0, 8000, "#ffaf67"),
    ("coolant", "COOLANT", "°C", 40, 135, "#ffc584"),
    ("throttle", "THROTTLE", "%", 0, 100, "#bba7ff"),
    ("fuel", "FUEL", "%", 0, 100, "#77dfbd"),
)


class Dashboard(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Telinha instruments")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.image = self.make_background()
        self.background = self.image.copy()
        self.last = None
        self.draw({}, "Connecting")
        self.network = QNetworkAccessManager(self)
        self.network.finished.connect(self.received)
        base = os.getenv("TELINHA_UI_URL", "http://127.0.0.1:8765/")
        self.request = QNetworkRequest(QUrl(base.rstrip("/") + "/api/telemetry"))
        self.request.setTransferTimeout(1000)
        self.fetch()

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
        self.draw(reading if valid else {}, status)
        QTimer.singleShot(125 if valid else 1000, self.fetch)

    @staticmethod
    def font(size, bold=False):
        font = QFont("DejaVu Sans")
        font.setPixelSize(size)
        font.setBold(bold)
        return font

    cards = (
        QRect(14, 64, 621, 188), QRect(645, 64, 621, 188),
        QRect(14, 260, 411, 130), QRect(435, 260, 410, 130), QRect(855, 260, 411, 130),
    )

    def make_background(self):
        image = QImage(1280, 400, QImage.Format.Format_RGB32)
        image.fill(QColor("#111112"))
        p = QPainter(image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(self.font(42, True))
        p.setPen(QColor("#f3efe8"))
        p.drawText(14, 48, "Dash")
        for i, rect in enumerate(self.cards):
            path = QPainterPath()
            path.addRoundedRect(QRectF(rect).adjusted(.5, .5, -.5, -.5), 8, 8)
            panel = QColor("#1b1b1d")
            if i < 2:
                gradient = QLinearGradient(rect.x(), rect.y(), rect.x()+90, rect.bottom())
                gradient.setColorAt(0, QColor("#1f2c2e" if i == 0 else "#302320"))
                gradient.setColorAt(1, panel)
                p.fillPath(path, gradient)
            else:
                p.fillPath(path, panel)
            p.setPen(QColor("#383634"))
            p.drawPath(path)
            if i < 2:
                p.setClipPath(path)
                p.fillRect(rect.x(), rect.y(), rect.width(), 3,
                           QColor("#f56b5a" if i == 0 else "#383634"))
                p.setClipping(False)
            font = self.font(14)
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1)
            p.setFont(font)
            p.setPen(QColor("#b3aca3"))
            p.drawText(rect.x()+14, rect.y()+(31 if i < 2 else 28), GAUGES[i][1])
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
        values = tuple(self.gauge_state(reading.get(key), low, high, rect.width()-28)
                       for (key, _, _, low, high, _), rect in zip(GAUGES, self.cards))
        if (values, status) == self.last:
            return
        p = QPainter(self.image)
        if not self.last or status != self.last[1]:
            header = QRect(700, 10, 566, 46)
            p.drawImage(header, self.background, header)
            p.setFont(self.font(17))
            p.setPen(QColor("#f56b5a"))
            p.drawText(header, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, status)
            self.update(header)
        for i, (_, _, unit, _, _, accent) in enumerate(GAUGES):
            number, pixels = values[i]
            if self.last and self.last[0][i] == values[i]:
                continue
            lead = i < 2
            rect = self.cards[i]
            area = rect.adjusted(12, 35, -12, -10)
            p.drawImage(area, self.background, area)
            x = rect.x()+14
            baseline = rect.y() + (132 if lead else 83)
            font = self.font(84 if lead else 40, True)
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, -3 if lead else -1)
            p.setFont(font)
            p.setPen(QColor("#f3efe8"))
            p.drawText(x, baseline, number)
            end = x + p.fontMetrics().horizontalAdvance(number)
            p.setFont(self.font(15))
            p.setPen(QColor("#b3aca3"))
            p.drawText(end+10, baseline, unit)
            width = rect.width()-28
            y = rect.bottom() - (28 if lead else 23)
            height = 9 if lead else 6
            fill = QLinearGradient(x, y, x+max(1, pixels), y)
            fill.setColorAt(0, QColor(("#387e9c", "#bc553c", "#ad582a", "#5263a1", "#26856f")[i]))
            fill.setColorAt(1, QColor(accent))
            p.fillRect(x, y, width, height, QColor("#383634"))
            p.fillRect(x, y, pixels, height, fill)
            for tick in range(1, 10):
                p.fillRect(x+round(width*tick/10)-1, y, 2, height, QColor("#1b1b1d"))
            self.update(area)
        p.end()
        self.last = values, status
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
