"""Low-power instrument cluster. One asynchronous request at a time."""
import json
import math
import os
import sys

from PyQt6.QtCore import Qt, QTimer, QUrl
from PyQt6.QtGui import QColor, QFont, QImage, QPainter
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
        self.image = QImage(640, 200, QImage.Format.Format_RGB32)
        self.last = None
        self.draw({}, "CONNECTING")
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
        status = ("SIMULATION" if frame.get("simulation") else "LIVE") if valid else "DATA UNAVAILABLE"
        self.draw(reading if valid else {}, status)
        QTimer.singleShot(125 if valid else 1000, self.fetch)

    def draw(self, reading, status):
        values = tuple(reading.get(g[0]) for g in GAUGES)
        if (values, status) == self.last:
            return
        self.last = values, status
        self.image.fill(QColor("#080e15"))
        p = QPainter(self.image)

        def label(x, y, size, text, color, bold=False):
            font = QFont("DejaVu Sans")
            font.setPixelSize(size)
            font.setBold(bold)
            p.setFont(font)
            p.setPen(QColor(color))
            p.drawText(x, y, text)

        label(9, 15, 11, status, "#ffae66" if status != "LIVE" else "#77dfbd", True)
        for i, (_, title, unit, low, high, accent) in enumerate(GAUGES):
            lead = i < 2
            x, y, w, h = (6 + i * 317, 21, 311, 100) if lead else (6 + (i-2)*211, 126, 205, 69)
            p.fillRect(x, y, w, h, QColor("#131f2c"))
            label(x+10, y+16, 11, title, accent, True)
            value = values[i]
            available = isinstance(value, (float, int)) and math.isfinite(value)
            fraction = max(0, min(1, (value-low)/(high-low))) if available else 0
            label(x+8, y+h-15, 62 if lead else 32, str(round(value)) if available else "—", "#f3f8fc", True)
            label(x+w-54, y+h-16, 14, unit, "#b5c7d6")
            p.fillRect(x+8, y+h-8, w-16, 4, QColor("#344452"))
            p.fillRect(x+8, y+h-8, round((w-16)*fraction), 4, QColor(accent))
        p.end()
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
