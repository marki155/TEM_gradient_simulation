r"""Part IV, Section 3.5: nitrogen validation.

The question
============

Graphene with nitrogen: a person has marked the nitrogen sites by hand (an ImageJ
point selection, :mod:`temsim.data.roi`).  The marks are taken as the truth about
*where* something other than ordinary carbon sits.  The reconstruction answers
*what* sits there: the intensity of a marked atom is free like that of every other
atom, so a mark may as well turn out as carbon or oxygen.  The answer is calibrated
against carbon of the same image (:mod:`temsim.data.nitrogen`).

The procedure
=============

1. **Regions.**  Around every mark a disc of radius :math:`R` (default 5 Å, up to the
   third neighbour shell), and a **carbon reference**: a square (default 2 nm) inside
   the mask that keeps at least :math:`R + 1` Å from every mark and avoids bright or
   dark defects.  The square is suggested automatically (:meth:`Nitrogen.suggest_reference`)
   and can be replaced (any rectangle, e.g. the zoom of the interface).  The loss
   counts only in the union of the discs and the square (the *focus* of the
   objective); the statistics of the standardisation remain those of the whole image.
   Atoms outside the focus keep their values: nothing holds them there, and left free
   they drift (through those statistics) and take the scale of the intensities with them.
2. **Marked atoms.**  At every mark an atom is placed (or an existing atom within
   0.7 Å is taken).  Marked atoms are ordinary atoms; they are only remembered.
3. **Carbon.**  The detector (the global model) predicts the atoms in the focus;
   those that the model lacks are inserted.  This step is optional (``insert=False``):
   the validation then works with the atoms that are there, plus the marked ones.
4. **Training.**  Aberrations, positions and intensities (by default) until the step
   limit or until the loss stops improving.
5. **Extraction.**  The marks follow their atoms (nearest atom within 1 Å of the
   last known place, one to one).  Reference atoms are those in the square at least
   ``margin_A`` from its edge (atoms outside the focus are not modelled, so the
   edge is not trustworthy); neighbours are the other atoms within ``neighbour_A``
   of a mark.  Tables, summary and histogram go to the output folder
   (``nitrogen/``).

Implementation
==============
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

from ..data import nitrogen as results
from ..data import roi as rois
from .jobs import ConvergingTraining, Job, release
from .session import Session, SessionError

OCCUPIED = 0.5
OUT_DIR = "nitrogen"


class NitrogenError(SessionError):
    pass


class Nitrogen:
    """The marks, the reference and the result of one reconstruction."""

    def __init__(self, session: Session):
        self.session = session
        self.reset()

    def reset(self) -> None:
        #: the marks as they are now (they follow their atoms), ``(n, 2)`` row, col
        self.points: Optional[np.ndarray] = None
        #: the marks as read
        self.marked: Optional[np.ndarray] = None
        self.source = ""
        self.reference: Optional[Tuple[int, int, int, int]] = None
        self.radius_A = 5.0
        self.result: Optional[Dict[str, Any]] = None
        self.summary: Optional[Dict[str, Any]] = None
        self.lost = 0

    # ------------------------------------------------------------------ basics
    def _model(self):
        return self.session.require_model()

    def pixel_A(self) -> float:
        return self._model().experiment.imaging.pixel_size_nm * 10.0

    def shape(self) -> Tuple[int, int]:
        return tuple(self._model().experiment.imaging.shape)

    def valid(self) -> np.ndarray:
        """Where atoms may be judged: the mask of the active group (the whole image without one)."""

        model = self._model()
        mask = model.settings.mask_for(model.settings.active_group)
        if mask is None and self.session.assembly is not None and self.session.assembly.region is not None:
            mask = self.session.assembly.region
        return np.ones(self.shape(), dtype=bool) if mask is None else np.asarray(mask) > 0

    # ------------------------------------------------------------------ marks
    def find_roi(self) -> str:
        a = self.session.assembly
        folders = []
        if a is not None and a.dataset is not None:
            folders.append(a.dataset.folder)
        if a is not None and a.out_dir:
            folders += [a.out_dir, os.path.dirname(os.path.abspath(a.out_dir))]
        for folder in folders:
            path = rois.find_roi(folder)
            if path:
                return path
        return ""

    def load(self, path: str = "") -> Dict[str, Any]:
        """Read the marks (``path`` empty: the ``.roi`` of the data folder)."""

        path = path or self.find_roi()
        if not path:
            raise NitrogenError("no .roi file given and none in the data folder")
        try:
            points = rois.read_points(path)
        except (OSError, rois.RoiError) as exc:
            raise NitrogenError(f"{path}: {exc}") from None
        self.set_points(points, path)
        return self.state()

    def set_points(self, points, source: str = "") -> None:
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        h, w = self.shape()
        inside = (points[:, 0] >= 0) & (points[:, 0] <= h - 1) & (points[:, 1] >= 0) & (points[:, 1] <= w - 1)
        if not inside.any():
            raise NitrogenError(f"none of the {len(points)} marks lies in the image {h}x{w}")
        self.marked = points[inside].copy()
        self.points = self.marked.copy()
        self.source = source
        self.result = self.summary = None
        self.lost = 0

    def _require_points(self) -> np.ndarray:
        if self.points is None or len(self.points) == 0:
            raise NitrogenError("no marks: load the .roi first")
        return self.points

    # ------------------------------------------------------------------ regions
    def suggest_reference(self, size_nm: float = 2.0, radius_A: Optional[float] = None,
                          clearance_A: float = 1.0) -> Tuple[int, int, int, int]:
        """A square of carbon only: inside the mask, away from the marks, without defects; the flattest of all
        candidates (smaller ones are tried when no square of ``size_nm`` fits)."""

        points = self._require_points()
        radius_A = self.radius_A if radius_A is None else float(radius_A)
        px = self.pixel_A()
        target = np.asarray(self.session.assembly.target, dtype=np.float64)
        smooth = ndimage.gaussian_filter(target, max(1.0, 2.0 / px))
        median = np.median(smooth)
        spread = 1.4826 * np.median(np.abs(smooth - median)) or float(smooth.std()) or 1.0
        valid = self.valid()
        border = max(2, int(math.ceil(2.0 / px)))
        valid[:border] = valid[-border:] = False
        valid[:, :border] = valid[:, -border:] = False
        defect = np.abs(smooth - median) > 3.0 * spread
        defect = ndimage.binary_dilation(defect, iterations=max(1, int(round(1.0 / px))))
        bad = (~valid) | defect
        integral = np.pad(bad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        s1 = np.pad(smooth.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        s2 = np.pad((smooth ** 2).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        h, w = target.shape
        keep_away = (radius_A + clearance_A) / px

        def box(table, r0, c0, n):
            return table[r0 + n, c0 + n] - table[r0, c0 + n] - table[r0 + n, c0] + table[r0, c0]

        size = float(size_nm) * 10.0 / px
        while size * px >= 5.0:                          # down to half a nanometre
            n = int(round(size))
            if n < h and n < w:
                step = max(1, n // 8)
                best, best_score = None, math.inf
                for r0 in range(0, h - n + 1, step):
                    for c0 in range(0, w - n + 1, step):
                        if box(integral, r0, c0, n) > 0:
                            continue
                        dr = np.maximum(np.maximum(r0 - points[:, 0], points[:, 0] - (r0 + n - 1)), 0)
                        dc = np.maximum(np.maximum(c0 - points[:, 1], points[:, 1] - (c0 + n - 1)), 0)
                        if np.hypot(dr, dc).min() < keep_away:
                            continue
                        area = n * n
                        mean = box(s1, r0, c0, n) / area
                        variance = max(box(s2, r0, c0, n) / area - mean ** 2, 0.0)
                        centre = math.hypot(r0 + n / 2 - h / 2, c0 + n / 2 - w / 2) / max(h, w)
                        score = math.sqrt(variance) / spread + abs(mean - median) / spread + 0.2 * centre
                        if score < best_score:
                            best, best_score = (r0, r0 + n, c0, c0 + n), score
                if best is not None:
                    self.reference = best
                    return best
            size *= 0.8
        raise NitrogenError("no carbon reference fits: every square touches a mark, a defect or the mask edge")

    def set_reference(self, rect) -> Tuple[int, int, int, int]:
        h, w = self.shape()
        r0, r1, c0, c1 = (int(round(v)) for v in rect)
        r0, r1, c0, c1 = max(r0, 0), min(r1, h), max(c0, 0), min(c1, w)
        if r1 - r0 < 4 or c1 - c0 < 4:
            raise NitrogenError(f"reference {rect} is too small")
        self.reference = (r0, r1, c0, c1)
        return self.reference

    def focus_mask(self, radius_A: Optional[float] = None) -> np.ndarray:
        """Discs around the marks plus the reference, inside the mask."""

        points = self._require_points()
        radius_px = (self.radius_A if radius_A is None else float(radius_A)) / self.pixel_A()
        h, w = self.shape()
        seeds = np.ones((h, w), dtype=bool)
        idx = np.clip(np.round(points).astype(int), 0, [h - 1, w - 1])
        seeds[idx[:, 0], idx[:, 1]] = False
        focus = ndimage.distance_transform_edt(seeds) <= radius_px
        if self.reference is not None:
            r0, r1, c0, c1 = self.reference
            focus[r0:r1, c0:c1] = True
        return focus & self.valid()

    def apply_focus(self, on: bool = True) -> None:
        model = self._model()
        model.objective.set_focus(self.focus_mask() if on else None)
        self.session.seeder = None
        self.session.revision += 1

    # ------------------------------------------------------------------ atoms
    def _atoms(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.session.detection.fitted_atoms()

    def place(self, snap_A: float = 0.7, layer: Any = None, intensity=None) -> Dict[str, int]:
        """An atom at every mark; an occupied atom within ``snap_A`` counts as the marked one.

        ``intensity``: start value of the new atoms (a number or one per mark; default: the reference of the
        layer, i.e. carbon).  It should not decide the answer: the training has to move it far enough.
        """

        points = self._require_points()
        positions, _ = self._atoms()
        snap_px = snap_A / self.pixel_A()
        missing = np.ones(len(points), dtype=bool)
        if len(positions):
            distance, nearest = cKDTree(positions).query(points)
            missing = distance > snap_px
            self.points = np.where(missing[:, None], points, positions[nearest])
        added = int(missing.sum())
        if added:
            s = self.session
            index = s.layer_index(layer)
            start = None
            if intensity is not None:
                start = np.broadcast_to(np.asarray(intensity, dtype=np.float64), (len(points),))[missing]
            s.model.params.append_atoms(index, points[missing], intensity=start)
            s.revision += 1
            s.settings_changed()
        return {"marks": int(len(points)), "added": added, "taken": int(len(points) - added)}

    def track(self, match_A: float = 1.0) -> int:
        """Let every mark follow its atom (one to one, closest pairs first); returns how many lost their atom."""

        points = self._require_points()
        positions, _ = self._atoms()
        if len(positions) == 0:
            self.lost = len(points)
            return self.lost
        k = min(4, len(positions))
        distance, nearest = cKDTree(positions).query(points, k=k)
        distance, nearest = distance.reshape(len(points), k), nearest.reshape(len(points), k)
        pairs = sorted((d, i, j) for i in range(len(points)) for d, j in zip(distance[i], nearest[i])
                       if d <= match_A / self.pixel_A())
        taken_mark, taken_atom = set(), set()
        new = points.copy()
        for d, i, j in pairs:
            if i in taken_mark or j in taken_atom:
                continue
            taken_mark.add(i)
            taken_atom.add(j)
            new[i] = positions[j]
        self.points = new
        self.lost = len(points) - len(taken_mark)
        return self.lost

    def extract(self, neighbour_A: float = 3.0, margin_A: float = 1.5, match_A: float = 0.5,
                exponent: float = results.DEFAULT_EXPONENT) -> Dict[str, Any]:
        points = self._require_points()
        if self.reference is None:
            raise NitrogenError("no carbon reference")
        positions, intensity = self._atoms()
        px = self.pixel_A()
        tree = cKDTree(positions) if len(positions) else None
        marked_index = np.full(len(points), -1)
        if tree is not None:
            distance, nearest = tree.query(points)
            marked_index = np.where(distance <= match_A / px, nearest, -1)
        found = marked_index >= 0
        is_mark = np.zeros(len(positions), dtype=bool)
        is_mark[marked_index[found]] = True

        r0, r1, c0, c1 = self.reference
        m = margin_A / px
        in_ref = ((positions[:, 0] >= r0 + m) & (positions[:, 0] <= r1 - 1 - m) &
                  (positions[:, 1] >= c0 + m) & (positions[:, 1] <= c1 - 1 - m)) & ~is_mark
        near = np.zeros(len(positions), dtype=bool)
        if len(positions):
            d, _ = cKDTree(points).query(positions)
            near = (d <= neighbour_A / px) & ~is_mark
        moved = np.linalg.norm(points[found] - self.marked[found], axis=1) * px if self.marked is not None \
            else np.zeros(int(found.sum()))
        self.result = {
            "nitrogen": {"positions": positions[marked_index[found]], "intensity": intensity[marked_index[found]],
                         "marked": self.marked[found] if self.marked is not None else points[found],
                         "moved_A": moved},
            "reference": {"positions": positions[in_ref], "intensity": intensity[in_ref]},
            "neighbours": {"positions": positions[near], "intensity": intensity[near]},
            "lost": int(self.lost + (~found).sum()),
            "reference_rect": list(self.reference),
            "settings": {"radius_A": self.radius_A, "neighbour_A": neighbour_A, "margin_A": margin_A,
                         "source": self.source, "pixel_A": px},
        }
        try:
            self.summary = results.summarise(self.result, exponent)
        except ValueError as exc:
            raise NitrogenError(str(exc)) from None
        return self.summary

    def export(self, folder: Optional[str] = None) -> str:
        if self.result is None:
            raise NitrogenError("nothing extracted yet")
        s = self.session
        base = folder or (s.assembly.out_dir if s.assembly is not None and s.assembly.out_dir else None) \
            or s.last_save
        if not base:
            raise NitrogenError("no output folder")
        out = base if folder else os.path.join(base, OUT_DIR)
        results.write_tables(out, self.result, self.summary)
        results.save_png(os.path.join(out, results.FILES["histogram"]), self.result, self.summary)
        return out

    # ------------------------------------------------------------------ for the interface
    def state(self) -> Dict[str, Any]:
        return {"marks": 0 if self.points is None else int(len(self.points)), "source": self.source,
                "reference": None if self.reference is None else list(self.reference), "radius_A": self.radius_A,
                "focus": self.session.model is not None and self.session.model.objective.focus is not None,
                "summary": self.summary, "lost": self.lost}

    def arrays(self) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        if self.points is not None:
            out["marks"] = self.points.astype(np.float32)
        if self.result is not None:
            for key in ("nitrogen", "reference", "neighbours"):
                out[f"{key}.pos"] = np.asarray(self.result[key]["positions"], dtype=np.float32).reshape(-1, 2)
                out[f"{key}.int"] = np.asarray(self.result[key]["intensity"], dtype=np.float32)
        return out


# ---------------------------------------------------------------------------
# the job
# ---------------------------------------------------------------------------

#: intensities must be free enough to leave their start value within a few hundred steps
DEFAULT_LR_INTENSITIES = 1e-2
#: marks set by hand are some tenths of an Angstrom off; with 1e-3 px per step they do not arrive within
#: 1500 steps (abTEM reference: 0.22 Å left, with 1e-2: 0.09 Å, as for the carbon atoms)
DEFAULT_LR_POSITIONS = 1e-2
START_VALUES = ("ml", "carbon")
#: predictions closer than this to a mark are not inserted (the merge distance of the insertion) [Å]
PROTECT_A = 1.0
TRAIN_KEYS = ("aberrations", "positions", "intensities", "occupancies", "normalisation", "lr_aberrations",
              "lr_positions", "lr_intensities", "repulsion", "repulsion_A")


class NitrogenJob(Job):
    """Steps 1-5 of the module docstring.  Regions and marks are set when the job is made; the first unit runs
    the detector (a few seconds for a large image), every further unit one optimiser step, the last one the
    extraction and the files."""

    kind = "nitrogen"

    def __init__(self, session: Session, roi: str = "", radius_A: float = 5.0, reference=None,
                 reference_nm: float = 2.0, model: str = "", threshold: float = 0.3, min_distance_A: float = 0.8,
                 tolerance_A: float = 0.5, check_loss: bool = False, start: str = "ml", max_steps: int = 1500,
                 patience: int = 200, rel_tol: float = 1e-4, neighbour_A: float = 3.0, margin_A: float = 1.5,
                 exponent: float = results.DEFAULT_EXPONENT, export: bool = True, insert: bool = True,
                 **train):
        super().__init__(session)
        unknown = sorted(set(train) - set(TRAIN_KEYS))
        if unknown:
            raise NitrogenError(f"unknown options {unknown}")
        if start not in START_VALUES:
            raise NitrogenError(f"start must be one of {sorted(START_VALUES)}")
        self.insert = bool(insert)
        if self.insert and session.alt_target is None:
            raise NitrogenError("the detector needs the second target (i_target.tif, or the raw image next to "
                                "a GAUSS_ target)")
        n = session.nitrogen
        if roi or n.points is None:
            n.load(roi)
        n.radius_A = float(radius_A)
        if reference is not None:
            n.set_reference(reference)
        elif n.reference is None:
            n.suggest_reference(reference_nm)
        n.apply_focus(True)
        self.detector = {"model": model, "threshold": float(threshold), "min_distance_A": float(min_distance_A),
                         "tolerance_A": float(tolerance_A), "check_loss": bool(check_loss)}
        self.start = start
        self.train = {"aberrations": "all", "lr_intensities": DEFAULT_LR_INTENSITIES,
                      "lr_positions": DEFAULT_LR_POSITIONS, **train}
        self.steps = (int(max_steps), int(patience), float(rel_tol))
        self.options = {"neighbour_A": float(neighbour_A), "margin_A": float(margin_A), "exponent": float(exponent)}
        self.export_files = bool(export)
        self.training: Optional[ConvergingTraining] = None
        self.limit = int(max_steps)
        self.path: Optional[str] = None
        self.report: Dict[str, Any] = {"reference": list(n.reference)}

    def _prepare(self) -> None:
        """Detector, marks (with their start intensity), missing carbon, then the training settings."""

        from ..learning import detection as det
        s, n, o = self.session, self.session.nitrogen, self.detector
        started = time.monotonic()
        d = s.detection
        if not self.insert:                               # only the marks; the carbon atoms are those present
            d.prediction = None
            self.report["marks"] = n.place()
            self.report["protected"] = 0
            n.track()
            self.report["detector"] = {"model": "", "predicted": 0, "inserted": 0}
            release(s, **self.train)
            self.training = ConvergingTraining(s, *self.steps)
            self.report["setup_s"] = round(time.monotonic() - started, 1)
            return
        try:
            path = det.resolve_model(o["model"])
        except FileNotFoundError as exc:
            raise NitrogenError(str(exc)) from None
        d.net, d.meta = det.load_detector(path, s.device)
        d.name = os.path.basename(path.rstrip("/"))
        predicted = d.predict(threshold=o["threshold"], min_distance_A=o["min_distance_A"])["predicted"]
        self.report["marks"] = n.place(intensity=self._start_intensity())
        self.report["protected"] = self._protect_marks()
        report = d.insert(tolerance_A=o["tolerance_A"], check_collisions=True, check_loss=o["check_loss"])
        n.track()
        self.report["detector"] = {"model": d.name, "predicted": predicted, "inserted": report["accepted"]}
        release(s, **self.train)
        self.training = ConvergingTraining(s, *self.steps)
        self.report["setup_s"] = round(time.monotonic() - started, 1)

    def _protect_marks(self) -> int:
        """Drop the predictions within ``PROTECT_A`` of a mark, so that the collision rule of the insertion
        (merge with an atom closer than 1 Å) cannot replace or shift a marked atom; returns how many."""

        d, n = self.session.detection, self.session.nitrogen
        p = d.prediction
        if p is None or len(p.positions) == 0 or n.points is None or len(n.points) == 0:
            return 0
        distance, _ = cKDTree(n.points).query(p.positions)
        keep = distance > PROTECT_A / n.pixel_A()
        d.prediction = dataclasses.replace(p, positions=p.positions[keep], intensity=p.intensity[keep])
        return int((~keep).sum())

    def _start_intensity(self):
        """``carbon``: the reference of the layer; ``ml``: what the detector predicts at the mark (its carbon
        median where it predicts nothing near); a number: that."""

        if self.start == "carbon":
            return None
        p = self.session.detection.prediction
        if p is None or len(p.positions) == 0:
            return None
        median = float(np.median(p.intensity))
        n = self.session.nitrogen
        distance, nearest = cKDTree(p.positions).query(n.points)
        near = distance <= self.detector["tolerance_A"] / n.pixel_A()
        return np.where(near, p.intensity[nearest], median)

    @property
    def count(self) -> int:
        return 0 if self.training is None else self.training.count

    def advance(self, capture: bool = False) -> Dict[str, Any]:
        if self.training is None:
            self._prepare()
            return {"kind": self.kind, "done": False, "count": 0, "limit": self.limit, "phase": "detector",
                    "step": 0, "loss": None}
        out = self.training.advance(capture)
        self.captured, self.training.captured = self.training.captured, None
        if self.training.done:
            n = self.session.nitrogen
            n.track()
            self.report["summary"] = n.extract(**self.options)
            self.report["training"] = {"steps": self.training.count, "stop": self.training.reason,
                                       "loss": self.training.last.get("loss")}
            if self.export_files:
                self.path = n.export()
                self.report["path"] = self.path
            self.done = True
        return {**out, "kind": self.kind, "done": self.done, "count": self.training.count, "limit": self.limit}

    def status(self) -> Dict[str, Any]:
        base = self.training.status() if self.training is not None else {}
        return {**base, "kind": self.kind, "done": self.done, "count": self.count, "limit": self.limit,
                "report": self.report}
