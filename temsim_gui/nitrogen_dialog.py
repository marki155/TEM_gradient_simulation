"""Part V, Section 9.1: the histogram of a nitrogen validation (drawn by :func:`temsim.data.nitrogen.draw`)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6 import QtCore, QtWidgets

from temsim.data import nitrogen as results


def result_from_arrays(arrays: Dict[str, np.ndarray]) -> Optional[Dict[str, Any]]:
    """The three atom sets as the core sends them (``nitrogen.int`` ...), or ``None`` without a result."""

    if "reference.int" not in arrays:
        return None
    return {key: {"positions": arrays.get(f"{key}.pos", np.zeros((0, 2))),
                  "intensity": arrays.get(f"{key}.int", np.zeros(0))}
            for key in ("nitrogen", "reference", "neighbours")}


class HistogramDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Stickstoff-Validierung: Histogramm")
        self.resize(1150, 520)
        self.figure = Figure(figsize=(12, 4.8), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, 1)
        self.path_label = QtWidgets.QLabel("")
        self.path_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.path_label)

    def show_result(self, result: Dict[str, Any], summary: Dict[str, Any], path: str = "") -> None:
        results.draw(self.figure, result, summary, summary.get("exponent", results.DEFAULT_EXPONENT))
        self.canvas.draw_idle()
        self.path_label.setText(f"Dateien: {path}" if path else "")
