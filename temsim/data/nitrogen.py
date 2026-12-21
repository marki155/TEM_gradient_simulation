r"""Part III, Section 2.2: the numbers of a nitrogen validation, and their picture.

A nitrogen validation (Part IV, Section 3.5) ends with three sets of fitted atoms:

* the **marked atoms** -- the hand-marked nitrogen sites, whatever the fit made of them;
* the **carbon reference** -- the atoms of a region with carbon only;
* the **carbon neighbours** -- the other atoms close to a marked one.

The intensity :math:`I` of an atom is a continuous atomic number; the simulation
scales the cross-section of carbon by :math:`I / I_{\rm ref}`.  The contrast of the
image is calibrated by the mean intensity of the reference,

.. math::

    r_i = \frac{I_i}{\langle I \rangle_{\rm C\,ref}},

so that carbon gives :math:`r \approx 1`.  For annular dark field the cross-section
grows roughly as :math:`Z^{n}` (:math:`n \approx 1.7`), hence the expected ratios
:math:`(Z/6)^n`: nitrogen 1.30, oxygen 1.63 for :math:`n = 1.7`.

This module computes the ratios and the summary, writes the tables and draws the
histograms on a figure it is given (so that it needs no plotting library itself).
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, Optional

import numpy as np

ELEMENTS = (("C", 6), ("N", 7), ("O", 8))
DEFAULT_EXPONENT = 1.7
FILES = {"nitrogen": "nitrogen.csv", "reference": "carbon_reference.csv", "neighbours": "carbon_neighbours.csv",
         "summary": "nitrogen_summary.json", "histogram": "nitrogen_histogram.png"}
COLOURS = {"nitrogen": "#d81b60", "reference": "#1e88e5", "neighbours": "#43a047"}
LABELS = {"nitrogen": "markiert (N)", "reference": "C-Referenz", "neighbours": "C-Nachbarn der N"}


def expected_ratios(exponent: float = DEFAULT_EXPONENT) -> Dict[str, float]:
    return {name: (z / 6.0) ** float(exponent) for name, z in ELEMENTS}


def summarise(result: Dict[str, Any], exponent: float = DEFAULT_EXPONENT) -> Dict[str, Any]:
    """Calibration and statistics of a result ``{nitrogen|reference|neighbours: {"intensity": ...}, ...}``."""

    reference = np.asarray(result["reference"]["intensity"], dtype=float)
    if len(reference) == 0:
        raise ValueError("the carbon reference holds no atoms")
    scale = float(np.mean(reference))
    out: Dict[str, Any] = {"carbon_mean": scale, "carbon_std": float(np.std(reference)),
                           "carbon_median": float(np.median(reference)), "exponent": float(exponent),
                           "expected": expected_ratios(exponent)}
    for key in ("nitrogen", "reference", "neighbours"):
        values = np.asarray(result[key]["intensity"], dtype=float)
        ratio = values / scale
        out[key] = {"count": int(len(values)),
                    "mean": float(ratio.mean()) if len(values) else None,
                    "median": float(np.median(ratio)) if len(values) else None,
                    "std": float(ratio.std()) if len(values) else None}
    if out["reference"]["std"]:
        out["nitrogen_z"] = None if out["nitrogen"]["mean"] is None else \
            float((out["nitrogen"]["mean"] - 1.0) / out["reference"]["std"])
    out["lost"] = int(result.get("lost", 0))
    return out


def write_tables(folder: str, result: Dict[str, Any], summary: Dict[str, Any]) -> Dict[str, str]:
    os.makedirs(folder, exist_ok=True)
    scale = summary["carbon_mean"]
    paths = {}
    for key in ("nitrogen", "reference", "neighbours"):
        path = os.path.join(folder, FILES[key])
        part = result[key]
        positions = np.asarray(part["positions"], dtype=float).reshape(-1, 2)
        intensity = np.asarray(part["intensity"], dtype=float)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["row_px", "col_px", "intensity", "ratio_to_carbon"]
            if key == "nitrogen":
                header += ["marked_row_px", "marked_col_px", "moved_A"]
            writer.writerow(header)
            for k, ((row, col), value) in enumerate(zip(positions, intensity)):
                line = [f"{row:.3f}", f"{col:.3f}", f"{value:.5g}", f"{value / scale:.5g}"]
                if key == "nitrogen":
                    marked = np.asarray(part["marked"], dtype=float).reshape(-1, 2)[k]
                    line += [f"{marked[0]:.3f}", f"{marked[1]:.3f}", f"{float(part['moved_A'][k]):.3f}"]
                writer.writerow(line)
        paths[key] = path
    path = os.path.join(folder, FILES["summary"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump({**summary, "reference_rect": result.get("reference_rect"), "settings": result.get("settings")},
                  f, indent=1)
    paths["summary"] = path
    return paths


def draw(figure, result: Dict[str, Any], summary: Optional[Dict[str, Any]] = None,
         exponent: float = DEFAULT_EXPONENT, bins: int = 40) -> None:
    """Two histograms on ``figure``: the calibrated ratios (as densities, so that groups of different size
    compare) and the raw intensities (as counts).  Range: 0.5th to 99.5th percentile of all values; values
    outside are counted in the outer bins."""

    summary = summary or summarise(result, exponent)
    figure.clear()
    left, right = figure.subplots(1, 2)
    scale = summary["carbon_mean"]
    values = {k: np.asarray(result[k]["intensity"], dtype=float) for k in ("reference", "neighbours", "nitrogen")}
    every = np.concatenate([v for v in values.values() if len(v)])
    for ax, factor, title, unit in ((left, scale, "kalibriert: I / ⟨I⟩ C-Referenz", "I / ⟨I_C⟩"),
                                    (right, 1.0, "roh", "Intensität I")):
        low, high = np.percentile(every / factor, [0.5, 99.5])     # single outliers go into the outer bins
        pad = 0.05 * (high - low or 1.0)
        edges = np.linspace(low - pad, high + pad, bins + 1)
        for key, v in values.items():
            if len(v) == 0:
                continue
            shown = np.clip(v / factor, edges[0], edges[-1])
            ax.hist(shown, bins=edges, density=factor != 1.0, alpha=0.45 if key != "nitrogen" else 0.75,
                    color=COLOURS[key], label=f"{LABELS[key]} (n={len(v)})",
                    histtype="stepfilled", edgecolor=COLOURS[key])
        if factor != 1.0:
            for name, ratio in summary["expected"].items():
                ax.axvline(ratio, color="black", linestyle="--", linewidth=0.9)
                ax.text(ratio, 0.98, f" {name}", transform=ax.get_xaxis_transform(), va="top", fontsize=9)
        ax.set_title(title)
        ax.set_xlabel(unit)
        ax.set_ylabel("Dichte" if factor != 1.0 else "Anzahl")
    left.legend(fontsize=8, loc="upper left")
    n = summary["nitrogen"]
    text = (f"N: {n['mean']:.3f} ± {n['std']:.3f} (Median {n['median']:.3f})   " if n["mean"] is not None else "")
    text += (f"C-Ref: ⟨I⟩ = {scale:.3g} ± {summary['carbon_std']:.2g}   "
             f"Erwartung (Z/6)^{summary['exponent']:g}: N {summary['expected']['N']:.2f}, O {summary['expected']['O']:.2f}")
    figure.suptitle(text, fontsize=9)
    try:
        figure.tight_layout(rect=(0, 0, 1, 0.94))
    except Exception:                                     # noqa: BLE001 -- layout is cosmetic
        pass


def save_png(path: str, result: Dict[str, Any], summary: Dict[str, Any]) -> str:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    figure = Figure(figsize=(12, 4.8), dpi=100)
    FigureCanvasAgg(figure)
    draw(figure, result, summary, summary.get("exponent", DEFAULT_EXPONENT))
    figure.savefig(path)
    return path
