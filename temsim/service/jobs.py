r"""Part IV, Section 3: jobs and their pacing.

Theory
======

Optimisation and seeding are long; a user wants to watch and to intervene.  Both
are therefore cut into *units of work* that are small compared with the time a
person needs to notice a delay:

* a training job advances one optimiser step (Part II, Eq. 5.1) per unit,
* a seeding job advances a *chunk* of trials (Part II, Section 6) per unit,
  followed by a tuning phase of a few optimiser steps every ``tune_every`` trials.

Between two units the server (Section 4) handles all waiting commands.  A command
therefore never sees a half-finished step, and a *pause* is simply "do not
advance".

Drawing a frame costs a full simulation and is much slower than a step.  Two
mechanisms keep that away from the optimisation.

* A training job can *keep* the images of its own forward pass
  (:meth:`TrainingJob.advance` with ``capture``); a frame made from them costs no simulation,
  and turning it into arrays and messages is left to another thread
  (:mod:`temsim.service.sender`).
* Frames that need a simulation of their own (seeding, the optional extras of the
  interface) are paced by the :class:`Clock`: after a frame that took
  :math:`c` seconds the next one is not before :math:`\max(T_{\rm min},\,\kappa c)`
  seconds, so that at most :math:`1/(1+\kappa)` of the time goes into drawing
  (``kappa = 3`` keeps it below 25 %).

The cheap *light* message (step, loss) is sent every unit.

Implementation
==============
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional

from .session import Session, SessionError


class Clock:
    """Due times for frames and autosaves (Eq. above)."""

    def __init__(self, frame_interval: float = 1.5, kappa: float = 3.0, save_interval: float = 120.0,
                 now=time.monotonic):
        self.frame_interval, self.kappa, self.save_interval = frame_interval, kappa, save_interval
        self.now = now
        self.next_frame = 0.0
        #: a frame is wanted at once (the state was changed by hand), whatever kind of job runs
        self.urgent = True
        self.next_save = self.now() + save_interval if save_interval else math.inf

    def frame_due(self) -> bool:
        return self.now() >= self.next_frame

    def frame_done(self, cost: float) -> None:
        self.next_frame = self.now() + max(self.frame_interval, self.kappa * cost)
        self.urgent = False

    def frame_now(self) -> None:
        self.next_frame = 0.0
        self.urgent = True

    def save_due(self) -> bool:
        return self.now() >= self.next_save

    def save_done(self) -> None:
        self.next_save = self.now() + self.save_interval if self.save_interval else math.inf


class Job:
    """One unit of work per :meth:`advance`; ``done`` ends the job."""

    kind = "job"
    #: whether a unit can change the model (else no frames are drawn and nothing is saved for it)
    changes_model = True

    def __init__(self, session: Session):
        self.session = session
        self.done = False
        self.captured = None

    def advance(self, capture: bool = False) -> Dict[str, Any]:
        """One unit.  ``capture``: keep what the unit computed in ``self.captured`` (jobs that can)."""

        raise NotImplementedError

    def status(self) -> Dict[str, Any]:
        return {"kind": self.kind, "done": self.done}


class TrainingJob(Job):
    kind = "training"

    def __init__(self, session: Session, steps: Optional[int] = None):
        super().__init__(session)
        if session.trainer is None:
            raise SessionError("nothing is open")
        self.limit = None if steps is None else int(steps)
        self.count = 0
        self.last: Dict[str, Any] = {}
        #: atoms removed by the last automatic merge
        self.merged = 0

    def advance(self, capture: bool = False) -> Dict[str, Any]:
        every = int(self.session.require_model().settings.regularisation.merge_every)
        if every > 0 and self.count > 0 and self.count % every == 0:
            self.merged = self.session.edit("merge_close").get("merged", 0)
        result = self.session.trainer.step(keep=capture)
        if capture:
            self.captured = self.session.capture(result.kept, result)
        self.count += 1
        if self.limit is not None and self.count >= self.limit:
            self.done = True
        self.last = {"kind": self.kind, "step": result.step, "loss": result.loss, "data": result.data,
                     "prior": result.prior, "done": self.done}
        return self.last

    def status(self) -> Dict[str, Any]:
        return {"kind": self.kind, "done": self.done, "count": self.count, "limit": self.limit, **self.last}


def release(session: Session, aberrations: str = "all", positions: bool = True, intensities: bool = True,
            occupancies: bool = False, normalisation: bool = True, lr_aberrations: float = 1e-2,
            lr_positions: float = 1e-3, lr_intensities: float = 1e-4, repulsion: float = 10.0,
            repulsion_A: float = 1.42, layer=None) -> None:
    """Refinement settings (Section 3) with the chosen quantities released.

    ``aberrations``: ``"all"``, ``"none"`` or a comma separated list such as ``"C10,C30"``.
    """

    session.refine(layer, repulsion=float(repulsion), repulsion_A=float(repulsion_A),
                   train_occupancies=bool(occupancies))
    model = session.require_model()
    st = model.settings
    wanted = (set(st.aberration_flags) if aberrations == "all" else set() if aberrations in ("none", "")
              else {a.strip() for a in str(aberrations).split(",")})
    st.aberration_flags = {key: key in wanted for key in st.aberration_flags}
    st.aberrations.enabled, st.aberrations.lr = bool(wanted), float(lr_aberrations)
    st.normalisation.enabled = bool(normalisation)
    lt = st.layer(model.experiment.layers[session.layer_index(layer)].name)
    lt.free_positions.enabled, lt.free_positions.lr = bool(positions), float(lr_positions)
    lt.intensities.enabled, lt.intensities.lr = bool(intensities), float(lr_intensities)
    lt.occupancies.enabled = bool(occupancies)
    session.settings_changed()


class ConvergingTraining(TrainingJob):
    """Training that also ends when the best loss has not improved by ``rel_tol`` (relative) within
    ``patience`` steps (``patience = 0``: only the step limit)."""

    def __init__(self, session: Session, steps: int, patience: int = 0, rel_tol: float = 0.0):
        super().__init__(session, steps)
        self.patience, self.rel_tol = int(patience), float(rel_tol)
        self.best, self.best_step = math.inf, 0
        self.reason = "max. Schritte"

    def advance(self, capture: bool = False) -> Dict[str, Any]:
        out = super().advance(capture)
        loss = out["loss"]
        if not math.isfinite(loss):
            raise SessionError(f"loss is {loss} after {self.count} steps")
        if loss < self.best - self.rel_tol * abs(self.best if math.isfinite(self.best) else loss):
            self.best, self.best_step = loss, self.count
        if not self.done and self.patience and self.count - self.best_step >= self.patience:
            self.done, self.reason = True, "konvergiert"
            out["done"] = self.last["done"] = True
        return out


class SeedingJob(Job):
    kind = "seeding"
    #: seconds after which a chunk ends early, so that commands (stop, pause) are not kept waiting
    BUDGET = 0.4

    def __init__(self, session: Session, layer=None, trials: Optional[int] = None, chunk: int = 20,
                 tune_every: int = 0, tune_steps: int = 0):
        super().__init__(session)
        self.seeder = session.make_seeder(layer)
        self.limit = None if trials is None else int(trials)
        self.chunk = max(1, int(chunk))
        self.tune_every, self.tune_steps = int(tune_every), int(tune_steps)
        self.count = 0
        self._since_tune = 0

    def advance(self, capture: bool = False) -> Dict[str, Any]:
        seeder = self.seeder
        if self.session.seeder is not seeder:
            raise SessionError("the seeding configuration changed; start seeding again")
        n = self.chunk if self.limit is None else min(self.chunk, self.limit - self.count)
        deadline = time.monotonic() + self.BUDGET
        for _ in range(n):
            if time.monotonic() > deadline:
                break
            seeder.trial()
            self.count += 1
            self._since_tune += 1
            if seeder.stats.full:
                self.done = True
                break
            if self.tune_every and self.tune_steps and self._since_tune >= self.tune_every:
                seeder.tune(self.tune_steps)
                self._since_tune = 0
        if self.limit is not None and self.count >= self.limit:
            self.done = True
        return {**self.session.seeding_status(), "kind": self.kind, "done": self.done, "count": self.count,
                "limit": self.limit}

    def status(self) -> Dict[str, Any]:
        return {**self.session.seeding_status(), "kind": self.kind, "done": self.done, "count": self.count,
                "limit": self.limit}


class PropellerJob(Job):
    """Go through all atoms of a layer once and split each where that lowers the loss
    (:meth:`~temsim.learning.seeding.seeder.Seeder.propeller`); the atoms are visited from the last to the first."""

    kind = "propeller"
    BUDGET = 0.4

    def __init__(self, session: Session, layer=None, distance_A: float = 0.5, angles: int = 12,
                 min_gain: float = 0.0, first: bool = False):
        super().__init__(session)
        self.seeder = session.make_seeder(layer)
        self.distance_px = float(distance_A) / self.seeder.pixel_A
        self.angles, self.min_gain, self.first = int(angles), float(min_gain), bool(first)
        self.total = self.seeder.n_atoms
        self.cursor = self.total - 1
        self.count = 0
        self.split = 0

    def advance(self, capture: bool = False) -> Dict[str, Any]:
        seeder = self.seeder
        if self.session.seeder is not seeder:
            raise SessionError("the seeding configuration changed; start again")
        deadline = time.monotonic() + self.BUDGET
        while self.cursor >= 0 and time.monotonic() < deadline:
            if seeder.propeller(self.cursor, self.distance_px, self.angles, self.min_gain, self.first):
                self.split += 1
            self.cursor -= 1
            self.count += 1
        if self.cursor < 0:
            self.done = True
            self.session.revision += 1
        return self.status()

    def status(self) -> Dict[str, Any]:
        s = self.seeder
        return {"kind": self.kind, "done": self.done, "count": self.count, "limit": self.total, "split": self.split,
                "atoms": s.n_atoms, "loss": s.loss if math.isfinite(s.loss) else None}


class DetectorJob(Job):
    """Train the atom detector (:mod:`temsim.service.detection`) on the fitted atoms of the open run; at the end
    the detector is saved and predicts the atoms of the target."""

    kind = "detector"
    BUDGET = 0.4
    changes_model = False

    def __init__(self, session: Session, name: str = "detector", resume: bool = False, **options):
        super().__init__(session)
        self.trainer = session.detection.start_training(name, resume, **options)
        self.limit = int(self.trainer.config.steps)
        self.path: Optional[str] = None

    def advance(self, capture: bool = False) -> Dict[str, Any]:
        t = self.trainer
        t.run(self.limit - t.steps, self.BUDGET)
        if t.steps >= self.limit:
            self.path = self.session.detection.finish_training()
            self.done = True
        return self.status()

    def status(self) -> Dict[str, Any]:
        t = self.trainer
        out = {"kind": self.kind, "done": self.done, "count": t.steps, "limit": self.limit,
               "train_loss": t.loss if math.isfinite(t.loss) else None, "val_loss": t.val_loss, "val_f1": t.val_f1,
               "model": self.session.detection.name}
        if self.path:
            out["path"] = self.path
            prediction = self.session.detection.prediction
            out["predicted"] = None if prediction is None else int(len(prediction.positions))
        return out
