r"""Pictures of the reference: the lattice, the simulated images, the reconstruction.

* ``truth/lattice.png`` -- the sheet with its bonds, the dopants by kind, the vacancies
  and the defect-free corner; next to it one defect of every kind enlarged;
* ``truth/images.png`` -- the image without noise, the raw image and the target;
* ``reconstruction.png`` (in the result folder) -- target, image of the fitted model,
  their difference (all standardised as in the loss), and the target with the fitted
  atoms coloured by :math:`I/\langle I\rangle_{\rm C}` and the true dopants ringed.

The first two need numpy and matplotlib only; the third opens the saved run (torch).
"""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, List, Optional

import numpy as np

from .simulate import NAME, TRUTH_DIR
from .structure import KINDS, LABELS

KIND_COLOURS = {"graphitic_N": "#d81b60", "pyridinic_N": "#d81b60", "graphitic_O": "#1e88e5", "pyridinic_O": "#1e88e5"}
KIND_MARKERS = {"graphitic_N": "o", "pyridinic_N": "^", "graphitic_O": "o", "pyridinic_O": "^"}


def _table(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _figure(width: float, height: float):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    figure = Figure(figsize=(width, height), dpi=110)
    FigureCanvasAgg(figure)
    return figure


def _truth(folder: str):
    with open(os.path.join(folder, TRUTH_DIR, "simulation.json"), encoding="utf-8") as f:
        settings = json.load(f)
    atoms = _table(os.path.join(folder, TRUTH_DIR, "atoms.csv"))
    dopants = _table(os.path.join(folder, TRUTH_DIR, "truth.csv"))
    return settings, atoms, dopants


def _draw_lattice(ax, xy: np.ndarray, symbols: List[str], dopants, size: float, big: bool = False) -> None:
    from matplotlib.collections import LineCollection
    from scipy.spatial import cKDTree
    pairs = np.array(sorted(cKDTree(xy).query_pairs(1.7))).reshape(-1, 2)
    ax.add_collection(LineCollection(xy[pairs], colors="#9e9e9e", linewidths=1.6 if big else 0.4, zorder=1))
    carbon = np.array([s == "C" for s in symbols])
    ax.scatter(xy[carbon, 0], xy[carbon, 1], s=90 if big else 3, color="#424242", zorder=2, linewidths=0)
    for d in dopants:
        x, y = float(d["x_A"]), float(d["y_A"])
        ax.scatter([x], [y], s=220 if big else 38, color=KIND_COLOURS[d["kind"]], marker=KIND_MARKERS[d["kind"]],
                   edgecolors="black", linewidths=0.6, zorder=3)
        if big:
            ax.text(x, y, d["element"], color="white", ha="center", va="center", fontsize=9, zorder=4,
                    fontweight="bold")
    ax.set_aspect("equal")
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)                                  # y downwards, as in the image


def lattice(folder: str) -> str:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    settings, atoms, dopants = _truth(folder)
    size = float(settings["size_A"])
    xy = np.array([[float(a["x_A"]), float(a["y_A"])] for a in atoms])
    symbols = [a["element"] for a in atoms]
    figure = _figure(13, 8.2)
    grid = figure.add_gridspec(2, 4, width_ratios=[2.2, 2.2, 1, 1])
    ax = figure.add_subplot(grid[:, :2])
    _draw_lattice(ax, xy, symbols, dopants, size)
    ref = float(settings["reference_A"])
    ax.add_patch(Rectangle((0, 0), ref, ref, fill=False, edgecolor="#43a047", linestyle="--", linewidth=1.5))
    ax.text(ref / 2, ref / 2, "ohne Defekte\n(C-Referenz)", color="#2e7d32", ha="center", va="center", fontsize=9)
    counts = {k: sum(1 for d in dopants if d["kind"] == k) for k in KINDS}
    handles = [Line2D([], [], marker=KIND_MARKERS[k], color="none", markerfacecolor=KIND_COLOURS[k],
                      markeredgecolor="black", markersize=8, label=f"{LABELS[k]} ({counts[k]})")
               for k in KINDS if counts[k]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=9, frameon=False)
    ax.set_title(f"Graphen {size:.1f} × {size:.1f} Å, {len(atoms)} Atome, {len(dopants)} Dotieratome")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    half = 4.2
    for k, kind in enumerate([k for k in KINDS if counts[k]]):
        d = next(d for d in dopants if d["kind"] == kind)
        zoom = figure.add_subplot(grid[k // 2, 2 + k % 2])
        centre = np.array([float(d["x_A"]), float(d["y_A"])])
        _draw_lattice(zoom, xy, symbols, [d], size, big=True)
        zoom.set_xlim(centre[0] - half, centre[0] + half)
        zoom.set_ylim(centre[1] + half, centre[1] - half)
        zoom.set_xticks([])
        zoom.set_yticks([])
        note = "ersetzt ein C, 3 Nachbarn" if kind.startswith("graphitic") else "am Rand einer Leerstelle, 2 Nachbarn"
        zoom.set_title(f"{LABELS[kind]}\n{note}", fontsize=9)
    figure.tight_layout()
    path = os.path.join(folder, TRUTH_DIR, "lattice.png")
    figure.savefig(path)
    return path


def _show(ax, image, title, cmap="gray", limits=None, extent=None):
    low, high = limits if limits is not None else np.percentile(image, [0.5, 99.5])
    art = ax.imshow(image, cmap=cmap, vmin=low, vmax=high if high > low else low + 1, interpolation="nearest",
                    extent=extent)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return art


def images(folder: str) -> str:
    import tifffile
    settings, _, dopants = _truth(folder)
    pixel_A = float(settings["pixel_A"])
    parts = [("ohne Rauschen (abTEM)", os.path.join(folder, TRUTH_DIR, "ideal.tif")),
             (f"Rohbild (i_target), im Mittel {settings['mean_counts']:.2f} Elektronen je Pixel",
              os.path.join(folder, f"{NAME}.tif")),
             (f"Target (Gauß {settings['gauss_px']:g} px)", os.path.join(folder, f"GAUSS_{NAME}.tif"))]
    figure = _figure(15, 9.6)
    axes = figure.subplots(2, 3)
    d = dopants[0]
    half = int(round(7.0 / pixel_A))
    r0 = max(0, int(float(d["row_px"])) - half)
    c0 = max(0, int(float(d["col_px"])) - half)
    for k, (title, path) in enumerate(parts):
        image = tifffile.imread(path).astype(float)
        _show(axes[0, k], image, title)
        for e in dopants:
            axes[0, k].scatter([float(e["col_px"])], [float(e["row_px"])], s=60, facecolors="none",
                               edgecolors=KIND_COLOURS[e["kind"]], marker=KIND_MARKERS[e["kind"]], linewidths=1.0)
        _show(axes[1, k], image[r0:r0 + 2 * half, c0:c0 + 2 * half], f"Ausschnitt 14 Å um ein {LABELS[d['kind']]}")
    figure.suptitle("Kreis: graphitisch, Dreieck: pyridinisch; rot: N, blau: O", fontsize=10)
    figure.tight_layout()
    path = os.path.join(folder, TRUTH_DIR, "images.png")
    figure.savefig(path)
    return path


def reconstruction(folder: str, where: str, device: str = "cpu") -> str:
    """``where``: the result folder of the input (with ``run/`` and ``nitrogen/``)."""

    from matplotlib.patches import Circle, Rectangle

    from temsim.service.session import Session

    settings, _, dopants = _truth(folder)
    pixel_A = float(settings["pixel_A"])
    session = Session(device)
    session.open_run(os.path.join(where, "run"))
    _, arrays = session.frame(standardised=True)
    model, target = arrays["x"], arrays["y"]
    with open(os.path.join(where, "nitrogen", "nitrogen_summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    scale = float(summary["carbon_mean"])
    rect = summary.get("reference_rect")
    radius_px = float((summary.get("settings") or {}).get("radius_A", 5.0)) / pixel_A
    atoms = _table(os.path.join(where, "atoms.csv"))
    pos = np.array([[float(a["row_px"]), float(a["col_px"])] for a in atoms]).reshape(-1, 2)
    ratio = np.array([float(a["intensity"]) for a in atoms]) / scale
    true = np.array([[float(d["row_px"]), float(d["col_px"])] for d in dopants]).reshape(-1, 2)

    figure = _figure(14, 14.6)
    axes = figure.subplots(2, 2)
    limits = tuple(np.percentile(target, [0.5, 99.5]))
    _show(axes[0, 0], target, "Target (standardisiert)", limits=limits)
    _show(axes[0, 1], model, "Rekonstruktion: Bild des gefitteten Modells", limits=limits)
    span = float(np.percentile(np.abs(model - target), 99.5))
    art = _show(axes[1, 0], model - target, "Differenz Modell − Target (der Loss zählt nur in den Kreisen "
                "und der Referenz)", cmap="RdBu_r", limits=(-span, span))
    figure.colorbar(art, ax=axes[1, 0], fraction=0.046, pad=0.02)
    ax = axes[1, 1]
    _show(ax, target, "gefittete Atome, Farbe: I / ⟨I⟩ C-Referenz; Ringe: wahre Dotieratome", limits=limits)
    dots = ax.scatter(pos[:, 1], pos[:, 0], c=ratio, cmap="turbo", vmin=0.6, vmax=2.2, s=14, linewidths=0)
    figure.colorbar(dots, ax=ax, fraction=0.046, pad=0.02)
    for d, (row, col) in zip(dopants, true):
        ax.scatter([col], [row], s=150, facecolors="none", edgecolors="white", linewidths=1.3,
                   marker=KIND_MARKERS[d["kind"]])
        ax.text(col + 9, row - 9, d["element"], color="white", fontsize=9, fontweight="bold")
    for a in (axes[0, 0], axes[1, 0], ax):
        if rect:
            a.add_patch(Rectangle((rect[2], rect[0]), rect[3] - rect[2], rect[1] - rect[0], fill=False,
                                  edgecolor="lime", linestyle="--", linewidth=1.2))
    for row, col in true:
        axes[1, 0].add_patch(Circle((col, row), radius_px, fill=False, edgecolor="magenta", linewidth=0.8))
    figure.suptitle("Kreis: graphitisch, Dreieck: pyridinisch; grün gestrichelt: C-Referenz", fontsize=10)
    figure.tight_layout()
    path = os.path.join(where, "reconstruction.png")
    figure.savefig(path)
    return path
