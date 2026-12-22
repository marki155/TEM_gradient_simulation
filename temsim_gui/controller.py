r"""Part V, Section 10: the controller.

Theory
======

The interface is a *client*: it holds no model and computes nothing.  What a person does
- pressing a button, moving a spin box - becomes a command to the core; what the core
reports - a ``status``, a ``light`` or a ``frame`` event - becomes a change of the
panels and the canvas.  :class:`Controller` is the one place where this translation
happens, so that the panels (Section 9) stay free of the protocol and the connection
(Section 5) stays free of the panels.

**Who changes what.**  The core is the only owner of the state.  The controller never
assumes that a command had an effect: after every edit it asks for a new frame
(``render``) and shows that.  The only state kept here is *view* state - the zoom,
the display threshold of the occupancy, the loss history - and the memory of what was
last done, which decides two conveniences of the old interface:

* after a seeding, the first start of training releases the positions and intensities
  of the seeded atoms (unless the person has chosen the trainable quantities);
* the strain tiles are not shown for now (``tiles.SHOW_STRAIN``); while seeding they would be left
  out anyway, because the displacement field is not trained then.

**Where files live.**  Paths in commands (open, save) are read and written by the *core*.
If the core runs on another machine, a local file dialog would offer the wrong file
system; the controller then asks for the path as text (:attr:`Controller.remote`).

**Candidate sites.**  While the optimiser runs, the core would have to build a seeder
to test the sites, which costs time that belongs to the optimisation.  Candidates are
therefore requested *without* the loss test while a job runs (yellow marks) and with
it when the core is idle or paused (green marks), as in the old interface.

Implementation
==============
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PySide6 import QtCore, QtWidgets

from temsim.data.schema import Experiment, TrainSettings

from . import tiles
from .canvas import PlotCanvas
from .connection import Connection
from .frame_model import FrameModel
from .open_dialog import OpenDialog
from .panels import (INSERT, NITROGEN, TRAINING, ConnectionPanel, ControlPanel, DetectionPanel, InsertPanel,
                     NitrogenPanel, StrainPanel)
from .widgets import set_quietly
from .train_editor import TrainEditor
from .values_editor import ValuesEditor

BASE_EXTRAS = ("optics", "potentials")
VALUES_INTERVAL = 2.0
#: the loss curve is redrawn at most this often (seconds); the history keeps every point
LOSS_INTERVAL = 0.25
#: seconds between checks of the link to the core, and how long a check may wait for an answer
LINK_INTERVAL = 2.0
PING_TIMEOUT = 5.0
#: after drawing a frame the GUI stays idle for this multiple of the drawing time before it asks for the next one
IDLE_FACTOR = 1.5
MINIMA_DELAY_MS = 250


class Controller(QtCore.QObject):
    notified = QtCore.Signal(str)

    def __init__(self, connection: Connection, canvas: PlotCanvas, control: ControlPanel, insert: InsertPanel,
                 strain: StrainPanel, values: ValuesEditor, train: TrainEditor,
                 parent: Optional[QtCore.QObject] = None, detection: Optional[DetectionPanel] = None,
                 nitrogen: Optional[NitrogenPanel] = None):
        super().__init__(parent)
        self.connection, self.canvas, self.control = connection, canvas, control
        self.insert, self.strain = insert, strain
        self.minima, self.seeding = insert.minima, insert.seeding
        self.values, self.train = values, train
        self.detection = detection if detection is not None else DetectionPanel()
        self._detections_pending = False
        self.nitrogen = nitrogen if nitrogen is not None else NitrogenPanel()
        self._histogram = None
        self._nitrogen_result = ({}, {})
        self._processes: set = set()                  # running ML tools (temsim_ml), kept alive here
        self.info: Dict[str, Any] = {}
        self.experiment: Optional[Experiment] = None
        self.state, self.job_kind = "idle", None
        self.seeded = False
        self.remote = False
        #: the core's workspace directory (from ``info``) or ``None``
        self.workspace: Optional[str] = None
        self.errors: List[str] = []
        self._minima_pending = False
        #: a result of the duplicate check is on screen (it is repeated when the atoms change)
        self._duplicates_shown = False
        self._loss_drawn = 0.0
        self._values_asked = 0.0
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(MINIMA_DELAY_MS)
        self._timer.timeout.connect(self.request_minima)
        self.link: Optional[ConnectionPanel] = None
        self._link_state = "verbunden"
        self._ping_pending = False
        self._link_timer = QtCore.QTimer(self)
        self._link_timer.setInterval(int(1000 * LINK_INTERVAL))
        self._link_timer.timeout.connect(self.check_link)
        self._connect()
        self.connection.set_extras(BASE_EXTRAS)

    # ------------------------------------------------------------------ wiring
    def _connect(self) -> None:
        c, p = self.connection, self.control
        c.frame.connect(self.on_frame)
        c.light.connect(self.on_light)
        c.status.connect(self.on_status)
        c.error.connect(self.on_error)
        p.start_btn.clicked.connect(self.start_training)
        p.seed_btn.clicked.connect(self.start_seeding)
        self.insert.propeller_btn.clicked.connect(self.start_propeller)
        p.pause_btn.clicked.connect(lambda: self.connection.submit_now(self.client.pause))
        p.resume_btn.clicked.connect(lambda: self.send(self.client.resume))
        p.stop_btn.clicked.connect(lambda: self.connection.submit_now(self.client.stop))
        p.render_btn.clicked.connect(self.render)
        p.tile_combo.currentIndexChanged.connect(lambda _=None: self.canvas.set_view(p.tile_combo.currentData()))
        p.show_atoms.toggled.connect(self.on_show_atoms)
        p.target_combo.currentIndexChanged.connect(self.on_target_choice)
        p.window_check.toggled.connect(self.on_window_toggled)
        p.window_btn.clicked.connect(lambda: self.on_window_toggled(True))
        p.show_occ_spin.valueChanged.connect(self.on_show_occupancy)
        p.reset_occ_btn.clicked.connect(lambda: self.edit("reset_occupancies"))
        p.reset_int_btn.clicked.connect(lambda: self.edit("reset_intensities"))
        p.reset_free_btn.clicked.connect(lambda: self.edit("reset_free_positions"))
        p.reset_losses_btn.clicked.connect(self.reset_losses)
        p.reset_zoom_btn.clicked.connect(self.canvas.reset_zoom)
        p.remove_btn.clicked.connect(self.remove_low_occupancy)
        p.merge_btn.clicked.connect(self.merge_close)
        for widget in (p.gradients, p.descent, p.relative):
            widget.toggled.connect(self.on_gradient_settings)
        p.length_spin.valueChanged.connect(self.on_gradient_settings)

        d = self.detection
        d.train_btn.clicked.connect(self.open_train_window)
        d.predict_btn.clicked.connect(self.open_predict_window)
        d.collect_btn.clicked.connect(self.add_to_collection)
        d.show_pred.toggled.connect(self.on_show_detections)
        d.show_dev.toggled.connect(self.on_show_detections)
        d.tolerance.valueChanged.connect(lambda _=None: self.request_detections())
        self.insert.insert_detected_btn.clicked.connect(self.insert_detected)
        self.insert.duplicate_btn.clicked.connect(lambda _=False: self.find_duplicates())

        n = self.nitrogen
        n.roi_btn.clicked.connect(self.choose_roi)
        n.load_btn.clicked.connect(self.load_nitrogen)
        n.suggest_btn.clicked.connect(lambda: self.nitrogen_reference(None))
        n.zoom_btn.clicked.connect(self.nitrogen_reference_from_zoom)
        n.start_btn.clicked.connect(self.start_nitrogen)
        n.focus_btn.clicked.connect(lambda: self.send(lambda: self.client.nitrogen_focus(False), self.on_nitrogen))
        n.histogram_btn.clicked.connect(lambda _checked=False: self.show_histogram())
        n.show_marks.toggled.connect(self.on_show_nitrogen)

        m = self.minima
        m.show_check.toggled.connect(self.on_show_minima)
        m.threshold.valueChanged.connect(self._later)
        m.distance.valueChanged.connect(self._later)
        for check in (*m.checks.values(), m.atom_distance):
            check.toggled.connect(self._later)
        for key, spin in m.spins.items():
            spin.valueChanged.connect(lambda value, k=key: self.on_minima_radius(k, value))
        m.insert_btn.clicked.connect(self.insert_minima)

        self.insert.config_changed.connect(self.on_seeding_config)
        self.canvas.picked.connect(self.on_pick)
        self.strain.apply_clicked.connect(self.apply_control_points)
        self.train.active_group_changed.connect(lambda _=None: self.render())
        self.values.save_clicked.connect(lambda: self.save(None))
        self.values.save_as_clicked.connect(self.save_as)
        self.values.load_clicked.connect(self.load)

    @property
    def client(self):
        return self.connection.client

    def send(self, call: Callable, done: Optional[Callable] = None) -> None:
        self.connection.submit(call, done)

    def notify(self, text: str) -> None:
        self.notified.emit(text)

    # ------------------------------------------------------------------ opening
    def refresh_model(self) -> None:
        """Read everything the panels show from the core."""

        def read():
            client = self.client
            info = client.info()["info"]
            if not info.get("open"):
                return info, None, None, client.seeding_config()
            return info, client.get_experiment(), client.get_train(), client.seeding_config()

        self.send(read, self.on_model)

    def on_model(self, result) -> None:
        info, experiment, settings, config = result
        self.info = info
        window = info.get("window")
        set_quietly(self.control.window_check, window is not None)
        self.control.window_btn.setEnabled(window is not None)
        self.canvas.set_work_window(window)
        self.workspace = info.get("workspace")
        self.experiment = experiment
        self.control.set_state(self.state, self.job_kind, open_=bool(info.get("open")))
        self.insert.show_values(config)
        self.detection.set_available(bool(info.get("i_target")), self.state == "idle")
        self.request_collection()
        self.request_nitrogen()
        self.clear_duplicates()                           # another model: the marks of the last one are void
        if experiment is None:
            return
        self.seeding.set_stem(info.get("mode") == "stem_haadf")
        self.strain.build({g.name: list(g.control_points) for g in experiment.groups})
        self.train.load(experiment, settings)
        self.request_values()
        self.render()

    def open_run(self, directory: str, target_path: Optional[str] = None) -> None:
        self.send(lambda: self.client.open_run(directory, target_path), lambda _info: self.refresh_model())

    def open_dataset(self, path: str, **options) -> None:
        self.send(lambda: self.client.open_dataset(path, **options), lambda _info: self.refresh_model())

    # ------------------------------------------------------------------ events
    def on_status(self, data: Dict[str, Any]) -> None:
        previous, previous_kind = self.state, self.job_kind
        job = data.get("job") or {}
        self.state = data.get("state", "idle")
        self.job_kind = job.get("kind") if self.state != "idle" else None
        self.control.set_state(self.state, self.job_kind, open_=bool(data.get("open", True)))
        self.insert.propeller_btn.setEnabled(self.state == "idle" and bool(data.get("open", True)))
        self.detection.set_available(bool(self.info.get("i_target")), self.state == "idle")
        self.nitrogen.start_btn.setEnabled(self.state == "idle" and bool(data.get("open", True)))
        if self.job_kind == "nitrogen":
            self.control.set_mode(NITROGEN)
        elif self.job_kind in ("seeding", "propeller"):
            self.control.set_mode(INSERT)
        elif self.job_kind == "training":
            self.control.set_mode(TRAINING)
        if previous != "idle" and self.state == "idle":
            self.render()
            self.request_values()
            if previous_kind == "nitrogen":
                self.request_nitrogen(show=True)
        if not self.info.get("open") and data.get("open"):
            self.refresh_model()

    def on_light(self, data: Dict[str, Any]) -> None:
        if data.get("kind") == "seeding":
            step, loss = data.get("trials"), data.get("loss")
        elif data.get("kind") == "propeller":
            step, loss = data.get("count"), data.get("loss")
        else:
            step, loss = data.get("step"), data.get("loss")
        self.control.set_progress(step, loss)
        if loss is not None and step is not None:
            self.canvas.history.add(step, loss)
            now = time.monotonic()
            if now - self._loss_drawn >= LOSS_INTERVAL:
                self._loss_drawn = now
                self.canvas.update_loss()

    def on_frame(self, frame: FrameModel) -> None:
        start = time.monotonic()
        try:
            if self.canvas.configure([layer.name for layer in frame.layers], frame.stem):
                self.fill_tiles()
            combo = self.control.target_combo
            if combo.isEnabled() != (frame.i_target is not None):
                combo.setEnabled(frame.i_target is not None)
                if frame.i_target is None:
                    combo.setCurrentIndex(0)
            self.canvas.update_frame(frame)
            self.canvas.draw()
        finally:
            # the core sends the next frame only after this; without the pause a slow drawing would keep the
            # event loop busy for ever and the buttons would not even react to the mouse
            delay = min(IDLE_FACTOR * (time.monotonic() - start), 5.0)
            QtCore.QTimer.singleShot(int(1000 * delay), lambda f=frame: self.connection.acknowledge(f))
        if self.state == "idle":
            self.control.set_progress(frame.step, frame.loss)
        now = time.monotonic()
        if now - self._values_asked > VALUES_INTERVAL:
            self.request_values()
        self.request_minima()
        self.request_detections()

    def on_error(self, message: str, trace: str) -> None:
        self.errors.append(message)
        self.notify(message)
        if trace:
            print(trace)

    # ------------------------------------------------------------------ tiles and view
    def fill_tiles(self) -> None:
        titles = self.canvas.titles()
        entries = [("alle Kacheln", None), (titles[tiles.COMPARE], tiles.COMPARE)]
        entries += [(titles.get(key, key), key) for key in self.canvas.keys()]
        self.control.fill_tiles(entries)

    def set_seeding_view(self, seeding: bool) -> None:
        if self.canvas.set_seeding(seeding):
            self.fill_tiles()

    def on_window_toggled(self, on: bool) -> None:
        """Send the zoom as the working window of the core (or lift it)."""

        window = self.canvas.zoom_window() if on else None
        if on and window is None:
            self.notify("Kein Bild zum Zoomen da")
            set_quietly(self.control.window_check, False)
            return
        self.control.window_btn.setEnabled(bool(on))

        def done(result) -> None:
            shown = result.get("window")
            self.canvas.set_work_window(shown)
            self.notify("Arbeitsbereich: ganzes Bild" if shown is None else
                        f"Arbeitsbereich: Zeilen {shown[0]}-{shown[1]}, Spalten {shown[2]}-{shown[3]}")
            self.render()
        self.send(lambda: self.client.set_window(window), done)

    def on_target_choice(self, _index: int) -> None:
        self.canvas.target_choice = self.control.target_combo.currentData()
        self._redraw()

    def on_show_atoms(self, on: bool) -> None:
        self.canvas.show_atoms = bool(on)
        self._redraw()

    def on_show_occupancy(self, value: float) -> None:
        self.canvas.min_occupancy = float(value)
        self._redraw()

    def _redraw(self) -> None:
        if self.canvas.frame is not None:
            self.canvas.update_frame(self.canvas.frame)

    def on_gradient_settings(self, *_args) -> None:
        p, c = self.control, self.canvas
        want = p.gradients.isChecked()
        c.gradient_descent = p.descent.isChecked()
        c.gradient_length = float(p.length_spin.value())
        c.gradient_relative_to_view = p.relative.isChecked()
        if want != c.show_gradients:
            c.show_gradients = want
            self.connection.set_extras(BASE_EXTRAS + (("gradients",) if want else ()))
            self.render()
        else:
            c.refresh_marks()

    def reset_losses(self) -> None:
        self.canvas.history.reset()
        self.canvas.update_loss()

    # ------------------------------------------------------------------ jobs
    def render(self) -> None:
        extras = self.connection.extras

        def done(result) -> None:
            data, arrays = result
            frame = FrameModel.from_wire(data, arrays)
            self.connection.remember(frame)
            self.on_frame(frame)

        if self.info.get("open"):
            self.send(lambda: self.client.frame(extras=extras), done)

    def start_training(self) -> None:
        if self.seeded and not self.train.touched:
            self.train.enable_after_seeding()
        self.seeded = False
        self.set_seeding_view(False)
        self.send(self.client.start_training)

    def start_seeding(self) -> None:
        self.seeded = True
        self.set_seeding_view(True)
        options = self.seeding.job_options()
        self.send(lambda: self.client.start_seeding(**options))

    def start_propeller(self) -> None:
        self.seeded = True
        self.set_seeding_view(True)
        options = self.insert.propeller_options()
        self.send(lambda: self.client.start_propeller(**options), lambda _status: self.notify("Propeller laeuft"))

    def edit(self, name: str, **args) -> None:
        def done(report) -> None:
            self.notify(f"{name}: {report}")
            self.render()
            self.refresh_duplicates()
        self.send(lambda: self.client.edit(name, **args), done)

    def remove_low_occupancy(self) -> None:
        self.edit("remove_low_occupancy", threshold=float(self.control.remove_spin.value()))

    def on_pick(self, row: float, col: float, button: int) -> None:
        """Manual mode: left click adds an atom at the spot, right click removes the nearest one."""

        if button == 1:
            self.edit("add_atoms", points=[[row, col]])
        else:
            self.edit("remove_near", points=[[row, col]], radius_px=float(self.insert.radius_spin.value()))

    def merge_close(self) -> None:
        self.edit("merge_close", distance_A=float(self.control.merge_spin.value()))

    def apply_control_points(self) -> None:
        if self.experiment is None:
            return
        wanted = self.strain.values()
        for group in self.experiment.groups:
            points = wanted.get(group.name)
            if points is not None and list(points) != list(group.control_points):
                self.edit("resample_control", group=group.name, control_points=points)
                group.control_points = list(points)

    # ------------------------------------------------------------------ values
    def request_values(self) -> None:
        self._values_asked = time.monotonic()
        self.send(self.client.get_values, self.on_values)

    def on_values(self, values: Dict[str, Any]) -> None:
        self.values.show_values(values)
        c10, c30 = values.get("optics.C10"), values.get("optics.C30")
        if c10 is not None and c30 is not None:
            self.canvas.ctf_note = f"C10 = {c10:.1f} nm, C30 = {c30:.2f} um"

    # ------------------------------------------------------------------ candidate sites
    def _later(self, *_args) -> None:
        if self.minima.show_check.isChecked():
            self._timer.start()

    def on_show_minima(self, on: bool) -> None:
        self.canvas.show_minima = bool(on)
        if on:
            self.request_minima()
        else:
            self.canvas.set_minima(None)

    def on_minima_radius(self, key: str, value: float) -> None:
        self.send(lambda: self.client.seeding_config({key: float(value)}))
        self._later()

    def request_minima(self) -> None:
        if not self.minima.show_check.isChecked() or self._minima_pending or not self.info.get("open"):
            return
        verified = self.state != "running"
        options = self.minima.insert_options()
        verify = self.minima.verify() if verified else None
        self._minima_pending = True

        def call():
            return self.client.minima(options["threshold"], options["distance_px"], None,
                                      options["atom_distance"], verify)

        def done(points) -> None:
            self._minima_pending = False
            self.canvas.set_minima(points, verified)

        def failed(exc: BaseException) -> None:
            self._minima_pending = False
            self.on_error(f"{type(exc).__name__}: {exc}", "")

        self.connection.submit(call, done, failed)

    def insert_minima(self) -> None:
        options = self.minima.insert_options()

        def done(report) -> None:
            self.notify(f"{report['accepted']} von {report['candidates']} Minima eingefuegt, "
                        f"{report['atoms']} Atome")
            if self.minima.save_check.isChecked():
                self.save(None)
            self.render()
            self.refresh_duplicates()

        self.send(lambda: self.client.insert_minima(**options), done)

    # ------------------------------------------------------------------ atom detector
    def open_predict_window(self) -> None:
        """Start the predict tool with the images of this run; a confirmed result comes back as a file."""

        frame = self.canvas.frame
        if frame is None or frame.i_target is None:
            self.notify("Vorhersage braucht Target und I-Target dieses Laufs")
            return
        folder = tempfile.mkdtemp(prefix="temsim_ml_")
        target, second = os.path.join(folder, "target.npy"), os.path.join(folder, "i_target.npy")
        handoff = os.path.join(folder, "handoff.npz")
        np.save(target, np.asarray(frame.target, dtype=np.float32))
        np.save(second, np.asarray(frame.i_target, dtype=np.float32))

        def finished() -> None:
            try:
                if os.path.exists(handoff):           # absent: closed without "Übernehmen"
                    with np.load(handoff) as data:
                        self.apply_prediction(data["positions"], data["intensity"])
            finally:
                shutil.rmtree(folder, ignore_errors=True)
        self._start_process("temsim_ml.predict", ["--target", target, "--i-target", second, "--handoff", handoff],
                            finished)

    def apply_prediction(self, positions, intensity) -> None:
        """A prediction confirmed in the predict interface: the core decides what the fit lacks."""

        tolerance = float(self.detection.tolerance.value())

        def done(result) -> None:
            summary, arrays = result
            self.canvas.show_detections = True
            set_quietly(self.detection.show_pred, True)
            self.show_detections(summary, arrays)
            self.notify(f"Übernommen: {summary['predicted']} Atome, {summary['new']} fehlen im Fit "
                        f"(einfügen über 'Atome einfügen → Aus ML-Vorhersage')")
        self.send(lambda: self.client.set_detection(positions, intensity, tolerance), done)

    def request_collection(self) -> None:
        self.send(self.client.collection_info, lambda info: self.detection.set_groups(info.get("groups", [])))

    def add_to_collection(self) -> None:
        """Freeze the open reconstruction (on the core) as an entry of the collection."""

        group = self.detection.group

        def done(entry) -> None:
            where = f" in Gruppe '{group}'" if group else " (ohne Gruppe)"
            self.notify(f"Sammlung: '{entry['name']}' mit {entry['atoms']} Atomen aufgenommen{where}")
            self.request_collection()
        self.send(lambda: self.client.collection_add([group] if group else [], ""), done)

    def open_train_window(self) -> None:
        """Start the training tool for the open run (it opens the run in a local session of its own)."""

        self._start_process("temsim_ml.train", ["--run", self.info.get("out_dir") or ""])

    def _start_process(self, module: str, arguments: List[str], on_finished: Optional[Callable[[], None]] = None) -> None:
        """``python -m module`` as a process of its own: the ML tools import torch, this interface may not."""

        process = QtCore.QProcess(self)
        environment = QtCore.QProcessEnvironment.systemEnvironment()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        environment.insert("PYTHONPATH", os.pathsep.join(p for p in (root, environment.value("PYTHONPATH")) if p))
        process.setProcessEnvironment(environment)
        process.setProcessChannelMode(QtCore.QProcess.ForwardedChannels)

        def finished(*_args) -> None:
            self._processes.discard(process)
            if on_finished is not None:
                on_finished()
        process.finished.connect(finished)
        process.errorOccurred.connect(lambda error: self.notify(f"{module} startet nicht: {error}"))
        self._processes.add(process)
        process.start(sys.executable, ["-m", module, *arguments])

    def show_detections(self, summary, arrays) -> None:
        self.detection.show_result(summary)
        self.canvas.set_detections(arrays.get("pred.pos"), arrays.get("pred.new"), arrays.get("fit.unconfirmed"))

    def on_show_detections(self, *_args) -> None:
        d = self.detection
        self.canvas.show_detections, self.canvas.show_deviations = d.show_pred.isChecked(), d.show_dev.isChecked()
        self.request_detections(force=True)

    def request_detections(self, force: bool = False) -> None:
        """The comparison with the fit changes with every frame; it is asked for only while it is shown."""

        d = self.detection
        wanted = force or d.show_pred.isChecked() or d.show_dev.isChecked()
        if not wanted or self._detections_pending or not self.info.get("open"):
            return
        self._detections_pending = True
        tolerance = float(d.tolerance.value())

        def done(result) -> None:
            self._detections_pending = False
            self.show_detections(*result)

        def failed(_exc) -> None:                     # nothing predicted yet: nothing to show
            self._detections_pending = False
            self.canvas.set_detections(None)
        self.connection.submit(lambda: self.client.detector_result(tolerance), done, failed)

    def insert_detected(self) -> None:
        options = {**self.insert.detector_options(), "tolerance_A": float(self.detection.tolerance.value())}

        def done(report) -> None:
            self.notify(f"{report['accepted']} von {report['candidates']} vorhergesagten Atomen eingefuegt, "
                        f"{report['atoms']} Atome")
            self.render()
            self.refresh_duplicates()
        self.send(lambda: self.client.insert_detected(**options), done)

    # ------------------------------------------------------------------ duplicate atoms
    def find_duplicates(self, quiet: bool = False) -> None:
        """The check of the insertion mode: sites with more than one atom are listed and ringed in the image."""

        distance = float(self.insert.duplicate_spin.value())

        def done(result) -> None:
            report, points = result
            self._duplicates_shown = True
            self.insert.show_duplicates(report)
            self.canvas.set_duplicates(points)
            if not quiet:
                self.notify(f"{report['sites']} Stellen mit doppelten Atomen ({report['atoms']} Atome, "
                            f"d < {distance:.2f} A)" if report["sites"] else
                            f"keine doppelten Atome (d < {distance:.2f} A)")
        self.send(lambda: self.client.duplicates(distance), done)

    def refresh_duplicates(self) -> None:
        """After a change of the atoms: repeat the check if its result is on screen."""

        if self._duplicates_shown:
            self.find_duplicates(quiet=True)

    def clear_duplicates(self) -> None:
        self._duplicates_shown = False
        self.insert.show_duplicates(None)
        self.canvas.set_duplicates(None)

    # ------------------------------------------------------------------ nitrogen validation
    def choose_roi(self) -> None:
        if self.remote:
            text, ok = QtWidgets.QInputDialog.getText(self.canvas, "Marken (.roi)", "Pfad auf dem Core-Rechner:")
            path = text.strip() if ok else ""
        else:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self.canvas, "Marken (.roi)", "",
                                                            "ImageJ-Auswahl (*.roi *.zip)")
        if path:
            self.nitrogen.roi_edit.setText(path)
            self.load_nitrogen()

    def load_nitrogen(self) -> None:
        path = self.nitrogen.roi_edit.text().strip()

        def done(result) -> None:
            self.on_nitrogen(result)
            self.notify(f"{result[0]['marks']} Marken geladen")
        self.send(lambda: self.client.nitrogen_load(path), done)

    def nitrogen_reference(self, rect) -> None:
        n = self.nitrogen
        size, radius = float(n.size.value()), float(n.radius.value())
        self.send(lambda: self.client.nitrogen_reference(rect, size_nm=size, radius_A=radius), self.on_nitrogen)

    def nitrogen_reference_from_zoom(self) -> None:
        window = self.canvas.zoom_window()
        if window is None:
            self.notify("Kein Bild zum Zoomen da")
            return
        self.nitrogen_reference(list(window))

    def start_nitrogen(self) -> None:
        options = {**self.nitrogen.options(), "roi": self.nitrogen.roi_edit.text().strip()}
        if self.canvas.nitrogen_marks is not None and len(self.canvas.nitrogen_marks) and not options["roi"]:
            options.pop("roi")                          # the marks loaded before stay
        self.set_seeding_view(False)
        self.send(lambda: self.client.start_nitrogen(**options),
                  lambda _status: self.notify("Stickstoff-Validierung laeuft (erst ML, dann Training)"))

    def request_nitrogen(self, show: bool = False) -> None:
        if not self.info.get("open"):
            self.canvas.set_nitrogen(None)
            return

        def done(result) -> None:
            self.on_nitrogen(result)
            if show and result[0].get("summary"):
                self.show_histogram(result)
        self.send(self.client.nitrogen_state, done)

    def on_nitrogen(self, result) -> None:
        state, arrays = result
        self._nitrogen_result = result
        pixel_A = float(self.info.get("pixel_size_nm") or 0.0) * 10.0 or None
        self.nitrogen.show_state(state, pixel_A)
        self.canvas.set_nitrogen(arrays.get("marks"), state.get("reference"))

    def on_show_nitrogen(self, on: bool) -> None:
        self.canvas.show_nitrogen = bool(on)
        self.canvas.set_nitrogen(self.canvas.nitrogen_marks, self.canvas.nitrogen_reference)

    def show_histogram(self, result=None) -> None:
        """The histogram of ``result`` (state, arrays); without one, of the last result the core sent."""

        from .nitrogen_dialog import HistogramDialog, result_from_arrays
        state, arrays = result if isinstance(result, tuple) else self._nitrogen_result
        data = result_from_arrays(arrays)
        if data is None or not state.get("summary"):
            self.notify("Noch kein Ergebnis der Stickstoff-Validierung")
            return
        if self._histogram is None:
            self._histogram = HistogramDialog(self.canvas)
        out = self.info.get("out_dir") or ""
        self._histogram.show_result(data, state["summary"], out and f"{out}/nitrogen")
        self._histogram.show()
        self._histogram.raise_()

    def on_seeding_config(self, patch: Dict[str, Any]) -> None:
        self.send(lambda: self.client.seeding_config(patch))

    # ------------------------------------------------------------------ files
    def save(self, directory: Optional[str] = None) -> None:
        self.send(lambda: self.client.save(directory), lambda path: self.notify(f"gespeichert: {path}"))

    def ask_directory(self, title: str) -> str:
        """A directory *on the machine of the core*: browsed locally, typed in if the core is remote."""

        if self.remote:
            text, ok = QtWidgets.QInputDialog.getText(self.canvas, title, "Verzeichnis auf dem Core-Rechner:")
            return text.strip() if ok else ""
        return QtWidgets.QFileDialog.getExistingDirectory(self.canvas, title)

    def save_as(self) -> None:
        """With a workspace only a name is asked (the core writes into the workspace)."""

        if self.workspace:
            name, ok = QtWidgets.QInputDialog.getText(self.canvas, "Speichern unter ...",
                                                      f"Name im Workspace ({self.workspace}):")
            if ok and name.strip():
                self.save_named(name.strip())
            return
        directory = self.ask_directory("Speichern unter ...")
        if directory:
            self.save(directory)

    def save_named(self, name: str) -> None:
        self.send(lambda: self.client.save(name=name), lambda path: self.notify(f"gespeichert: {path}"))

    def load(self) -> None:
        """With a workspace: pick from its list; otherwise ask for a path on the core's machine."""

        if self.workspace:
            self.send(self.client.workspace, self.choose_entry)
            return
        path = self.ask_directory("Laden (Lauf oder Datenordner)")
        if path:
            self.open_dataset(path)

    def choose_entry(self, listing: Dict[str, Any]) -> None:
        dialog = OpenDialog(listing, self.canvas)
        if dialog.exec() and dialog.selected() is not None:
            self.open_entry(dialog.selected(), dialog.resume, **dialog.image_options())

    def open_entry(self, entry: Dict[str, Any], resume: bool = True, **options) -> None:
        self.open_dataset(entry["path"], resume=resume, **(options if entry.get("kind") == "dataset" else {}))

    # ------------------------------------------------------------------ the link to the core
    def attach_link(self, panel: ConnectionPanel, device: str = "") -> None:
        self.link = panel
        panel.endpoint_label.setText(self.connection.endpoint)
        panel.device_label.setText(device or "-")
        panel.shutdown_btn.clicked.connect(self.ask_shutdown)
        self.check_link()
        self._link_timer.start()

    def check_link(self) -> None:
        """Quiet core: ask it something cheap; the panel shows the age of the last message and the round trip."""

        if self.link is None or self._link_state == "gestoppt":
            return
        age = time.monotonic() - self.connection.last_seen
        if age < LINK_INTERVAL:
            self.link.show_state("verbunden", age)
            return
        if self._ping_pending:
            self.link.show_state("keine Antwort" if age > PING_TIMEOUT else "pruefe ...", age)
            return
        self._ping_pending = True

        def done(rtt: float) -> None:
            self._ping_pending = False
            if self._link_state != "gestoppt":
                self._link_state = "verbunden"
                self.link.show_state("verbunden", 0.0, 1000 * rtt)

        def failed(_exc) -> None:
            self._ping_pending = False
            if self._link_state != "gestoppt":
                self._link_state = "keine Antwort"
                self.link.show_state("keine Antwort", time.monotonic() - self.connection.last_seen)
        self.connection.submit_now(lambda: self.connection.ping(PING_TIMEOUT), done, failed)

    def ask_shutdown(self) -> None:
        answer = QtWidgets.QMessageBox.question(
            None, "Core stoppen", "Den Core wirklich beenden?\n\nEin laufender Job endet, der Zustand wird automatisch "
            "gespeichert. Danach muss der Core neu gestartet werden.")
        if answer == QtWidgets.QMessageBox.Yes:
            self.shutdown_core()

    def shutdown_core(self) -> None:
        def done(_result) -> None:
            self._link_state = "gestoppt"
            if self.link is not None:
                self.link.show_state("gestoppt", None)
            self.control.set_state("idle", None, open_=False)
            self.notify("Core gestoppt (autosave geschrieben)")
        self.connection.submit_now(self.client.shutdown, done)

    def finish(self, save: bool, stop_job: bool = True) -> None:
        """Stop the job (unless ``stop_job`` is false: a core that outlives the window keeps working)
        and, if asked, save; the queued commands are completed by ``Connection.close``."""

        if self._link_state == "gestoppt":           # nobody would answer
            return
        if stop_job and self.state != "idle":
            self.connection.submit(self.client.stop)
        if save and self.info.get("open"):
            self.connection.submit(self.client.save)
