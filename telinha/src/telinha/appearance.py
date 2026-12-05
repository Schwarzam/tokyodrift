"""Shared display appearance for the dash and center screen."""

import os

from PyQt6.QtCore import QObject, pyqtProperty, pyqtSignal, pyqtSlot


class AppearanceModel(QObject):
    changed = pyqtSignal()

    def __init__(self, bright=None, parent=None):
        super().__init__(parent)
        self._bright = (os.environ.get("TELINHA_THEME", "").lower() == "bright"
                        if bright is None else bool(bright))

    @pyqtProperty(bool, notify=changed)
    def bright(self):
        return self._bright

    @pyqtSlot()
    def toggle(self):
        self._bright = not self._bright
        self.changed.emit()
