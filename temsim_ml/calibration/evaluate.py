r"""Reconstruction of the reference image and its comparison with the truth.

:func:`reconstruct` runs the nitrogen validation on the folder exactly as on a
measurement (the batch runner with one step).  :func:`evaluate` then answers

**Test**

* *positions*: distance of every fitted dopant from its true place (and of the mark it
  started from);
* *atoms*: of the true atoms inside the discs around the dopants, how many have a fitted
  atom within ``match_A``; how many fitted atoms there have no true atom (for instance
  an atom put into a vacancy);
* *kinds*: is N told from O -- the best threshold between the ratios and the dopants on
  the wrong side of it.

**Calibration**

For every kind of defect the ratio :math:`r = I / \langle I\rangle_{\rm C\,ref}` that
the fit returns for a true N or O (mean, spread, standard error), next to the ratio
of the cross-sections of the fit's own model, :math:`\sigma_X/\sigma_{\rm C}`
(Eq. 8.4, same detector).  ``calibration.json`` holds the numbers, ``calibration.png``
the histograms.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

from .simulate import TRUTH_DIR
from .structure import KINDS, LABELS

OUTPUT_DIR = "rekonstruktion"
COLOURS = {"graphitic_N": "#d81b60", "pyridinic_N": "#f4a3c0", "graphitic_O": "#1e88e5", "pyridinic_O": "#90caf9"}


def _table(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _settings(folder: str) -> Dict[str, Any]:
    with open(os.path.join(folder, TRUTH_DIR, "simulation.json"), encoding="utf-8") as f:
        return json.load(f)


def _result_dir(folder: str, output: str = "") -> str:
    output = output or os.path.join(folder, OUTPUT_DIR)
    return os.path.join(output, os.path.basename(os.path.abspath(folder)))


def reconstruct(folder: str, output: str = "", device: str = "", model: str = "", max_steps: int = 1500,
                patience: int = 200, radius_A: float = 5.0, reference_nm: float = 2.0, **step) -> Dict[str, Any]:
    """The nitrogen validation on the folder; returns the status of the job (``failed`` > 0: see its log)."""

    from temsim_ml.batch import job as jobs
    from temsim_ml.batch import runner

    folder = os.path.abspath(folder)
    output = os.path.abspath(output or os.path.join(folder, OUTPUT_DIR))
    entry = jobs.folder_input(folder)
    job = {"output": output, "device": device, "template": {}, "inputs": [entry],
           "pipeline": [jobs.make_step("nitrogen", model=model, max_steps=int(max_steps), patience=int(patience),
                                       radius_A=float(radius_A), reference_nm=float(reference_nm), **step)]}
    problems = jobs.check_job(job)
    if problems:
        raise jobs.JobError("; ".join(problems))
    report = os.path.join(_result_dir(folder, output), jobs.REPORT_FILE)
    if os.path.exists(report):
        os.remove(report)                                 # run again, not resume
    jobs.save_job(job)
    runner.run_job(output)
    return jobs.status(output)


def model_ratios(settings: Dict[str, Any]) -> Dict[str, float]:
    """:math:`\\sigma_X / \\sigma_{\\rm C}` of the fit's own model for the detector of the simulation."""

    from temsim.physics.imaging import haadf_cross_section_A2
    args = (*settings["detector_mrad"], settings["voltage_kV"])
    carbon = haadf_cross_section_A2("C", *args, u_rms_A=settings["u_A"])
    return {e: float(haadf_cross_section_A2(e, *args, u_rms_A=settings["u_A"]) / carbon) for e in ("C", "N", "O")}


def _stats(values) -> Dict[str, Any]:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return {"count": 0, "mean": None, "std": None, "median": None, "sem": None}
    std = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return {"count": int(len(v)), "mean": float(v.mean()), "std": std, "median": float(np.median(v)),
            "sem": std / float(np.sqrt(len(v)))}


def _separation(low, high) -> Dict[str, Any]:
    """Best threshold between two groups of ratios (``low`` should lie below) and how many lie on the wrong side."""

    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    if len(low) == 0 or len(high) == 0:
        return {"threshold": None, "wrong": None, "total": int(len(low) + len(high))}
    values = np.sort(np.concatenate([low, high]))
    candidates = np.concatenate([[values[0] - 1e-9], 0.5 * (values[1:] + values[:-1]), [values[-1] + 1e-9]])
    wrong = [int((low > t).sum() + (high <= t).sum()) for t in candidates]
    best = int(np.argmin(wrong))
    spread = np.sqrt(0.5 * (low.var() + high.var()))
    return {"threshold": float(candidates[best]), "wrong": wrong[best], "total": int(len(low) + len(high)),
            "distance_in_sigma": float((high.mean() - low.mean()) / spread) if spread > 0 else None}


def evaluate(folder: str, output: str = "", match_A: float = 0.5, write: bool = True) -> Dict[str, Any]:
    from scipy.spatial import cKDTree

    folder = os.path.abspath(folder)
    where = _result_dir(folder, output)
    settings = _settings(folder)
    pixel_A = float(settings["pixel_A"])
    truth = _table(os.path.join(folder, TRUTH_DIR, "truth.csv"))
    fitted = _table(os.path.join(where, "nitrogen", "nitrogen.csv"))
    with open(os.path.join(where, "nitrogen", "nitrogen_summary.json"), encoding="utf-8") as f:
        summary = json.load(f)

    true_px = np.array([[float(t["row_px"]), float(t["col_px"])] for t in truth]).reshape(-1, 2)
    marked_px = np.array([[float(t["marked_row_px"]), float(t["marked_col_px"])] for t in truth]).reshape(-1, 2)
    fit_px = np.array([[float(r["row_px"]), float(r["col_px"])] for r in fitted]).reshape(-1, 2)
    ratio = np.array([float(r["ratio_to_carbon"]) for r in fitted])
    distance, nearest = cKDTree(fit_px).query(true_px) if len(fit_px) else (np.full(len(truth), np.inf), None)
    found = distance * pixel_A <= 1.5                     # the dopants are several Å apart

    dopants = []
    for k, t in enumerate(truth):
        entry = {"kind": t["kind"], "element": t["element"], "row_px": float(t["row_px"]),
                 "col_px": float(t["col_px"]), "found": bool(found[k]),
                 "mark_error_A": float(np.hypot(*(marked_px[k] - true_px[k])) * pixel_A)}
        if found[k]:
            entry.update(ratio=float(ratio[nearest[k]]), error_A=float(distance[k] * pixel_A),
                         fit_row_px=float(fit_px[nearest[k], 0]), fit_col_px=float(fit_px[nearest[k], 1]))
        dopants.append(entry)

    kinds: Dict[str, Any] = {}
    for kind in KINDS:
        part = [d for d in dopants if d["kind"] == kind and d["found"]]
        total = sum(1 for d in dopants if d["kind"] == kind)
        if total:
            kinds[kind] = {"label": LABELS[kind], "placed": total, "ratio": _stats([d["ratio"] for d in part]),
                           "error_A": _stats([d["error_A"] for d in part])}
    elements = {e: _stats([d["ratio"] for d in dopants if d["element"] == e and d["found"]]) for e in ("N", "O")}

    # all atoms inside the discs around the dopants
    radius_A = float((summary.get("settings") or {}).get("radius_A", 5.0))
    atoms = _table(os.path.join(folder, TRUTH_DIR, "atoms.csv"))
    atoms_px = np.array([[float(a["row_px"]), float(a["col_px"])] for a in atoms]).reshape(-1, 2)
    model_px = np.array([[float(a["row_px"]), float(a["col_px"])]
                         for a in _table(os.path.join(where, "atoms.csv"))]).reshape(-1, 2)
    discs = cKDTree(true_px)
    inner_px = (radius_A - 1.0) / pixel_A                 # the rim of a disc misses its outer neighbours
    true_in = atoms_px[discs.query(atoms_px)[0] <= inner_px]
    model_in = model_px[discs.query(model_px)[0] <= inner_px] if len(model_px) else model_px
    hit = cKDTree(model_px).query(true_in)[0] * pixel_A <= match_A if len(model_px) else np.zeros(len(true_in), bool)
    extra = cKDTree(atoms_px).query(model_in)[0] * pixel_A > match_A if len(model_in) else np.zeros(0, bool)
    errors = cKDTree(model_px).query(true_in)[0][hit] * pixel_A if len(model_px) else np.zeros(0)

    report = {
        "folder": folder, "result": where, "pixel_A": pixel_A,
        "test": {
            "dopants": len(truth), "dopants_found": int(found.sum()),
            "position_error_A": _stats([d["error_A"] for d in dopants if d["found"]]),
            "mark_error_A": _stats([d["mark_error_A"] for d in dopants]),
            "atoms_in_discs": int(len(true_in)), "atoms_found": int(hit.sum()),
            "atoms_position_error_A": _stats(errors), "atoms_extra": int(extra.sum()),
            "N_from_O": _separation([d["ratio"] for d in dopants if d["element"] == "N" and d["found"]],
                                    [d["ratio"] for d in dopants if d["element"] == "O" and d["found"]]),
        },
        "calibration": {"kinds": kinds, "elements": elements, "model_ratio": model_ratios(settings),
                        "carbon_reference": summary["reference"], "carbon_neighbours": summary["neighbours"],
                        "carbon_mean_intensity": summary["carbon_mean"]},
        "training": summary.get("settings"), "simulation": settings, "dopant_list": dopants,
    }
    if write:
        with open(os.path.join(where, "calibration.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        save_png(os.path.join(where, "calibration.png"), report, where)
        with open(os.path.join(where, "calibration.txt"), "w", encoding="utf-8") as f:
            f.write(text(report) + "\n")
    return report


def text(report: Dict[str, Any]) -> str:
    t, c = report["test"], report["calibration"]

    def spread(s, unit="", digits=3) -> str:
        if not s["count"]:
            return "-"
        return f"{s['mean']:.{digits}f} ± {s['std']:.{digits}f}{unit} (n={s['count']})"

    lines = ["TEST",
             f"  Dotieratome gefunden: {t['dopants_found']} von {t['dopants']}",
             f"  Abstand zur wahren Position: {spread(t['position_error_A'], ' Å')}; "
             f"die Marken lagen {spread(t['mark_error_A'], ' Å')} daneben",
             f"  Atome in den Kreisen: {t['atoms_found']} von {t['atoms_in_discs']} gefunden "
             f"(Abstand {spread(t['atoms_position_error_A'], ' Å')}), {t['atoms_extra']} ohne wahres Atom"]
    s = t["N_from_O"]
    if s["threshold"] is not None:
        lines.append(f"  N gegen O: Schwelle {s['threshold']:.3f}, {s['wrong']} von {s['total']} auf der falschen "
                     f"Seite" + (f", Abstand der Mittel {s['distance_in_sigma']:.1f} σ"
                                 if s.get("distance_in_sigma") is not None else ""))
    lines += ["KALIBRIERUNG  I / ⟨I⟩ C-Referenz",
              f"  C-Referenz: {spread(c['carbon_reference'])}   C-Nachbarn: {spread(c['carbon_neighbours'])}"]
    for kind, entry in c["kinds"].items():
        r = entry["ratio"]
        sem = f", Mittel ± {r['sem']:.3f}" if r["count"] else ""
        lines.append(f"  {entry['label']:<16} {spread(r)}{sem}")
    for e in ("N", "O"):
        lines.append(f"  alle {e}: {spread(c['elements'][e])}   Modell σ_{e}/σ_C = {c['model_ratio'][e]:.3f}")
    return "\n".join(lines)


def draw(figure, report: Dict[str, Any], carbon: Optional[Dict[str, np.ndarray]] = None, bins: int = 40) -> None:
    figure.clear()
    ax = figure.subplots(1, 1)
    groups = {k: np.array([d["ratio"] for d in report["dopant_list"] if d["kind"] == k and d["found"]])
              for k in report["calibration"]["kinds"]}
    carbon = carbon or {}
    every = np.concatenate([v for v in list(groups.values()) + list(carbon.values()) if len(v)] or [np.array([1.0])])
    low, high = np.percentile(every, [0.5, 99.5])
    pad = 0.05 * (high - low or 1.0)
    edges = np.linspace(low - pad, high + pad, bins + 1)
    for name, colour in (("C-Referenz", "#9e9e9e"), ("C-Nachbarn", "#c8e6c9")):
        if name in carbon and len(carbon[name]):
            ax.hist(np.clip(carbon[name], edges[0], edges[-1]), bins=edges, color=colour, alpha=0.6,
                    weights=np.full(len(carbon[name]), 1.0 / len(carbon[name])), label=f"{name} (n={len(carbon[name])})")
    for kind, values in groups.items():
        if len(values):
            ax.hist(np.clip(values, edges[0], edges[-1]), bins=edges, color=COLOURS[kind], alpha=0.75,
                    weights=np.full(len(values), 1.0 / len(values)), edgecolor="black", linewidth=0.4,
                    label=f"{LABELS[kind]} (n={len(values)}): {values.mean():.3f} ± {values.std():.3f}")
    for element, value in report["calibration"]["model_ratio"].items():
        ax.axvline(value, color="black", linestyle="--", linewidth=0.9)
        ax.text(value, 0.98, f" σ_{element}/σ_C", transform=ax.get_xaxis_transform(), va="top", fontsize=8)
    ax.set_xlabel("I / ⟨I⟩ C-Referenz")
    ax.set_ylabel("Anteil je Gruppe")
    ax.set_title("abTEM-Referenz: was der Fit für wahre N und O zurückgibt")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    try:
        figure.tight_layout()
    except Exception:                                     # noqa: BLE001 -- layout is cosmetic
        pass


def save_png(path: str, report: Dict[str, Any], where: str) -> str:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    carbon = {}
    for name, file in (("C-Referenz", "carbon_reference.csv"), ("C-Nachbarn", "carbon_neighbours.csv")):
        table = os.path.join(where, "nitrogen", file)
        if os.path.exists(table):
            carbon[name] = np.array([float(r["ratio_to_carbon"]) for r in _table(table)])
    figure = Figure(figsize=(9, 6), dpi=110)
    FigureCanvasAgg(figure)
    draw(figure, report, carbon)
    figure.savefig(path)
    return path
