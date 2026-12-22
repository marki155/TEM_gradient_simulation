r"""Part V, Section 9: the control panels.

Theory
======

The right-hand column of the window is organised by *what one is doing*.  A panel is
*only* a set of widgets: it knows its defaults, how to show a state and how to hand its
settings out, but nothing about the core; the :class:`~temsim_gui.controller.Controller`
connects panels, canvas and connection.

Two **modes** exist, chosen in :class:`ControlPanel`, and only what the mode needs is shown:

* *Training* - the optimiser runs; the gradient arrows, the editing of the model (resets,
  removal of weak atoms) and the displacement-field grid (:class:`StrainPanel`) belong here.
* *Atome einfuegen* - new atoms are put into the model; :class:`InsertPanel` merges the two ways
  of doing so behind one choice of *method*: random trials that are kept when the correlation
  improves (:class:`SeedingPanel`, a job) or candidate sites from the minima of the difference
  image (:class:`MinimaPanel`, a single action).  What both share - the collision rule
  (``touch_A`` removes neighbours, ``merge_A`` pulls them into the middle) - is entered once.

Inside a panel, an option is shown only if it can matter: the bond lengths only for the
neighbour strategy, the temperature only for the gradient strategy, the relaxation
only for STEM, the margin only if the margin check is on; the buttons Pause / Resume
appear according to the state of the job.

Implementation
==============
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from PySide6 import QtCore, QtWidgets

from .widgets import CollapsibleSection, double_spin, int_spin, row_of, set_quietly

TRAINING, INSERT, NITROGEN = "training", "insert", "nitrogen"


class ConnectionPanel(CollapsibleSection):
    """The link to the core: endpoint, state, last answer, and a button that ends the core."""

    COLOURS = {"verbunden": "#2e7d32", "pruefe ...": "#f9a825", "keine Antwort": "#c62828",
               "gestoppt": "#616161"}

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__("Verbindung zum Core", expanded=False, parent=parent)
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.content_layout.addLayout(form)
        self.endpoint_label = QtWidgets.QLabel("-")
        self.endpoint_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.state_label = QtWidgets.QLabel("-")
        self.seen_label = QtWidgets.QLabel("-")
        self.rtt_label = QtWidgets.QLabel("-")
        self.device_label = QtWidgets.QLabel("-")
        form.addRow("Adresse", self.endpoint_label)
        form.addRow("Status", self.state_label)
        form.addRow("Letzte Nachricht", self.seen_label)
        form.addRow("Antwortzeit", self.rtt_label)
        form.addRow("Rechnet auf", self.device_label)
        self.shutdown_btn = QtWidgets.QPushButton("Core stoppen")
        self.shutdown_btn.setToolTip("Beendet den Core-Prozess (auch in tmux). Ein laufender Job endet, der Zustand\n"
                                     "wird vorher automatisch gespeichert (autosave). Danach muss der Core neu\n"
                                     "gestartet und die GUI neu verbunden werden.")
        self.content_layout.addWidget(self.shutdown_btn)

    def show_state(self, state: str, seen_s: Optional[float] = None, rtt_ms: Optional[float] = None) -> None:
        colour = self.COLOURS.get(state, "#000000")
        self.state_label.setText(f"<b style='color:{colour}'>&#9679; {state}</b>")
        self.seen_label.setText("-" if seen_s is None else f"vor {seen_s:.1f} s")
        if rtt_ms is not None:
            self.rtt_label.setText(f"{rtt_ms:.0f} ms")
        self.shutdown_btn.setEnabled(state != "gestoppt")
        if self.isEnabled() and state != "verbunden":
            self.button.setText(f"Verbindung zum Core ({state})")
        else:
            self.button.setText("Verbindung zum Core")


class ControlPanel(QtWidgets.QWidget):
    """Status, mode, job buttons, view options and (in the training mode) editing of the model."""

    MODES = (("Training", TRAINING), ("Atome einfuegen", INSERT), ("Stickstoff-Validierung", NITROGEN))

    mode_changed = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self._inserting, self._seeding_method = False, True
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._job_box())
        self.view_section = self._view_section()
        self.edit_section = self._edit_section()
        layout.addWidget(self.view_section)
        layout.addWidget(self.edit_section)
        self.save_on_close = QtWidgets.QCheckBox("Beim Schliessen speichern")
        self.save_on_close.setChecked(True)
        self.save_on_close.setToolTip("Speichert beim Schliessen des Fensters den Stand im Ausgabeordner des Kerns.")
        layout.addWidget(self.save_on_close)
        self.set_state("idle")
        self.show_actions(False, True)

    # ------------------------------------------------------------------ building
    def _job_box(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Lauf")
        layout = QtWidgets.QVBoxLayout(box)
        self.state_label = QtWidgets.QLabel("idle")
        self.step_label = QtWidgets.QLabel("step: -")
        self.loss_label = QtWidgets.QLabel("loss: -")
        status = row_of(self.state_label, self.step_label, self.loss_label)
        status.layout().insertStretch(1)
        layout.addWidget(status)
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.mode_combo.setMinimumContentsLength(12)
        for label, key in self.MODES:
            self.mode_combo.addItem(label, key)
        self.mode_combo.setToolTip("Training: Optimierer laufen lassen.\n"
                                   "Atome einfuegen: neue Atome per Seeding oder aus den Diff-Minima setzen.\n"
                                   "Stickstoff-Validierung: von Hand markierte N (.roi) gegen eine C-Referenz auswerten.")
        self.mode_combo.currentIndexChanged.connect(lambda _=None: self.mode_changed.emit(self.mode))
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("Modus", self.mode_combo)
        layout.addLayout(form)
        button = QtWidgets.QPushButton
        self.start_btn, self.seed_btn = button("Training starten"), button("Seeding starten")
        self.pause_btn, self.resume_btn, self.stop_btn = button("Pause"), button("Resume"), button("Stop")
        self.render_btn = button("Render")
        self.seed_btn.setToolTip("Atome zufaellig einfuegen und behalten, wenn die Korrelation besser wird.\n"
                                 "Pause/Resume/Stop gelten auch hierfuer.")
        self.render_btn.setToolTip("Bild vom Kern neu anfordern.")
        buttons = row_of(self.start_btn, self.seed_btn, self.pause_btn, self.resume_btn, self.stop_btn, self.render_btn)
        layout.addWidget(buttons)
        return box

    def _view_section(self) -> CollapsibleSection:
        section = CollapsibleSection("Ansicht", expanded=True)
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        section.content_layout.addLayout(form)
        self.tile_combo = QtWidgets.QComboBox()
        self.tile_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.tile_combo.setMinimumContentsLength(12)
        self.tile_combo.setToolTip("Eine Kachel gross zeigen - Simulation, Diff, Target, CTF, Potential ...\n"
                                   "Zoomen und Verschieben mit der Toolbar unter dem Bild.")
        form.addRow("Kachel", self.tile_combo)
        self.target_combo = QtWidgets.QComboBox()
        self.target_combo.addItem("Target", "target")
        self.target_combo.addItem("I-Target (i_target.tif)", "i_target")
        self.target_combo.setToolTip("Welches Target die Kachel Target und der Zoom-Vergleich zeigen.\n"
                                     "Das I-Target ist nur zur Ansicht da; trainiert wird gegen das Target.\n"
                                     "Es wird geladen, wenn im Daten-Ordner eine i_target.tif liegt.")
        self.target_combo.setEnabled(False)
        form.addRow("Anzeige-Target", self.target_combo)
        self.show_atoms = QtWidgets.QCheckBox("Atompositionen auf dem Target zeigen")
        self.show_atoms.setChecked(True)
        form.addRow(self.show_atoms)
        self.show_occ_spin = double_spin(0.5, 0.0, 1.0, 0.05, 2,
                                         tip="Nur Atome mit sigmoid(Occupancy) ab diesem Wert werden angezeigt "
                                             "(Positionen, Pfeile,\nHistogramm). 0 = alle. Das Modell bleibt unveraendert.")
        form.addRow("Anzeige ab Occ", self.show_occ_spin)
        self.window_check = QtWidgets.QCheckBox("Nur im Zoom-Bereich optimieren / einfuegen")
        self.window_check.setToolTip("Beim Anhaken wird der aktuelle Zoom (am besten im Zoom-Vergleich Sim | Target | Diff)\n"
                                     "zum Arbeitsbereich (oranger Rahmen): der Loss zaehlt nur dort, Atome ausserhalb\n"
                                     "behalten beim Training ihre Werte, Seeding / Propeller / Minima wirken nur dort.\n"
                                     "Globale Parameter (Optik, Gruppen-Verschiebung, Verzerrung) lernen weiter, aber\n"
                                     "nur aus dem Bereich.")
        self.window_btn = QtWidgets.QPushButton("Bereich = aktueller Zoom")
        self.window_btn.setToolTip("Den Arbeitsbereich auf den jetzigen Zoom setzen. Ein laufendes Seeding endet dabei.")
        self.window_btn.setEnabled(False)
        section.content_layout.addWidget(self.window_check)
        section.content_layout.addWidget(self.window_btn)
        self.reset_zoom_btn = QtWidgets.QPushButton("Zoom zuruecksetzen")
        self.reset_losses_btn = QtWidgets.QPushButton("Loss-Verlauf leeren")
        section.content_layout.addWidget(row_of(self.reset_zoom_btn, self.reset_losses_btn))

        self.gradients = QtWidgets.QCheckBox("Gradient-Vektoren je Atom")
        self.gradients.setToolTip("Pfeil je Atom: in welche Richtung der Loss sich beim Verschieben des Atoms\n"
                                  "aendert. Der laengste sichtbare Pfeil hat die eingestellte Laenge, alle anderen\n"
                                  "sind dazu proportional. Mausrad zoomt in die Bilder.")
        self.descent = QtWidgets.QCheckBox("Abstiegsrichtung (-Gradient)")
        self.descent.setChecked(True)
        self.length_spin = double_spin(3.0, 0.2, 200.0, 0.5, 1, suffix=" px",
                                       tip="Das Atom mit dem groessten Gradienten bekommt diese Laenge.")
        self.relative = QtWidgets.QCheckBox("auf Ausschnitt normieren")
        self.relative.setToolTip("Aus: Bezug ist das Maximum aller Atome.\nAn: Bezug ist das Maximum im sichtbaren Ausschnitt.")
        self.gradient_details = row_of(self.descent, self.length_spin, self.relative)
        self.gradient_details.setVisible(False)
        self.gradients.toggled.connect(self.gradient_details.setVisible)
        self.gradient_box = QtWidgets.QWidget()
        box_layout = QtWidgets.QVBoxLayout(self.gradient_box)
        box_layout.setContentsMargins(0, 0, 0, 0)
        box_layout.addWidget(self.gradients)
        box_layout.addWidget(self.gradient_details)
        section.content_layout.addWidget(self.gradient_box)
        return section

    def _edit_section(self) -> CollapsibleSection:
        section = CollapsibleSection("Modell bearbeiten (aktive Gruppe)", expanded=False)
        button = QtWidgets.QPushButton
        self.reset_occ_btn = button("Occupancies zuruecksetzen")
        self.reset_int_btn = button("Intensitaeten zuruecksetzen")
        self.reset_int_btn.setToolTip("Intensitaeten zurueck auf die Startwerte -\n"
                                      "nicht auf 0, die Intensitaet ist die Ordnungszahl.")
        self.reset_free_btn = button("Freie Positionen zuruecksetzen")
        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(self.reset_occ_btn, 0, 0)
        grid.addWidget(self.reset_int_btn, 0, 1)
        grid.addWidget(self.reset_free_btn, 1, 0)
        section.content_layout.addLayout(grid)
        self.remove_btn = button("Atome unter Occ entfernen")
        self.remove_btn.setToolTip("Loescht alle Atome der aktiven Gruppe, deren sigmoid(Occupancy) unter dem Wert\n"
                                   "rechts liegt, endgueltig aus dem Modell (Adam-Zustand wird zurueckgesetzt).")
        self.remove_spin = double_spin(0.5, 0.0, 1.0, 0.05, 2, prefix="Occ < ")
        section.content_layout.addWidget(row_of(self.remove_btn, self.remove_spin))
        self.merge_btn = button("Nahe Atome verschmelzen")
        self.merge_btn.setToolTip("Fuehrt alle besetzten Atome der aktiven Gruppe, die naeher als der Wert rechts\n"
                                  "beieinander liegen, zu einem Atom zusammen (Position und Intensitaet gemittelt).\n"
                                  "Der Optimierer tut das selbst, wenn 'merge_every' der Regularisierung gesetzt ist.")
        self.merge_spin = double_spin(0.7, 0.05, 5.0, 0.05, 2, prefix="d < ", suffix=" A")
        section.content_layout.addWidget(row_of(self.merge_btn, self.merge_spin))
        return section

    def add_mode_panel(self, widget: QtWidgets.QWidget) -> None:
        """Put the panel of a mode directly below the job box."""

        self.layout().insertWidget(1, widget)

    # ------------------------------------------------------------------ mode
    @property
    def mode(self) -> str:
        return self.mode_combo.currentData()

    def set_mode(self, mode: str) -> None:
        index = self.mode_combo.findData(mode)
        if index >= 0 and index != self.mode_combo.currentIndex():
            self.mode_combo.setCurrentIndex(index)

    def show_actions(self, inserting: bool, seeding_method: bool, nitrogen: bool = False) -> None:
        """Mode dependent parts: the start button that fits, the training-only options."""

        self._inserting, self._seeding_method = inserting, seeding_method
        training = not inserting and not nitrogen
        self.start_btn.setVisible(training)
        self.seed_btn.setVisible(inserting and seeding_method)
        self.gradient_box.setVisible(training)
        self.edit_section.setVisible(training)

    # ------------------------------------------------------------------ showing
    def set_state(self, state: str, job: Optional[str] = None, open_: bool = True) -> None:
        """Label, enabled and visible buttons for ``state`` in ``idle | running | paused``."""

        text = state if job is None or state == "idle" else f"{state} ({job})"
        self.state_label.setText(text)
        idle, running, paused = state == "idle", state == "running", state == "paused"
        self.start_btn.setEnabled(idle and open_)
        self.seed_btn.setEnabled(idle and open_)
        self.pause_btn.setEnabled(running)
        self.resume_btn.setEnabled(paused)
        self.stop_btn.setEnabled(running or paused)
        self.pause_btn.setVisible(not idle and not paused)
        self.resume_btn.setVisible(paused)
        self.stop_btn.setVisible(not idle)
        self.mode_combo.setEnabled(idle)

    def set_progress(self, step: Optional[int], loss: Optional[float]) -> None:
        self.step_label.setText("step: -" if step is None else f"step: {step}")
        self.loss_label.setText("loss: -" if loss is None else f"loss: {loss:.6g}")

    def fill_tiles(self, entries: Sequence[Tuple[str, Optional[str]]]) -> None:
        """``(label, key)`` of the tile combo; the chosen tile stays if it still exists."""

        current = self.tile_combo.currentData() if self.tile_combo.count() else None
        self.tile_combo.blockSignals(True)
        self.tile_combo.clear()
        for label, key in entries:
            self.tile_combo.addItem(label, key)
        self.tile_combo.setCurrentIndex(max(self.tile_combo.findData(current), 0))
        self.tile_combo.blockSignals(False)


class MinimaPanel(QtWidgets.QWidget):
    """Candidate atom sites from the minima of the difference image."""

    CHECKS = (("margin", "Rand beachten", True, "Minima naeher am Bildrand als 'Rand [px]' entfallen."),
              ("collisions", "Kollisionsregel", True,
               "Atome naeher als 'Entfernen bis' werden beim Einfuegen entfernt,\n"
               "Atome bis 'Verschieben bis' ziehen das neue Atom in die Mitte."),
              ("loss", "Loss darf nicht schlechter werden", True,
               "Ein Minimum zaehlt nur, wenn das neue Atom den Loss nicht verschlechtert."))

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        form = QtWidgets.QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.show_check = QtWidgets.QCheckBox("Minima im Diff-Bild zeigen")
        self.show_check.setToolTip("Lokale Minima von Sim - Target: dort ist das Target heller, also fehlt ein Atom.")
        self.threshold = double_spin(0.5, 0.0, 1.0, 0.05, 2,
                                     tip="Ein Minimum zaehlt, wenn es tiefer als dieser Bruchteil des tiefsten Minimums liegt.")
        self.distance = double_spin(3.0, 1.0, 50.0, 0.5, 1, suffix=" px", tip="Mindestabstand der Minima untereinander.")
        self.checks: Dict[str, QtWidgets.QCheckBox] = {}
        for key, label, default, tip in self.CHECKS:
            check = QtWidgets.QCheckBox(label)
            check.setChecked(default)
            check.setToolTip(tip)
            self.checks[key] = check
        self.atom_distance = QtWidgets.QCheckBox("Abstand zu Atomen >= Mindestabstand")
        self.atom_distance.setToolTip("Minima naeher als 'Mindestabstand' an einem vorhandenen Atom entfallen.")
        margin = double_spin(0.0, 0.0, 100.0, 0.05, 2, tip="Mindestabstand zum Bildrand.")
        self.spins: Dict[str, QtWidgets.QDoubleSpinBox] = {"margin_px": margin}
        self.save_check = QtWidgets.QCheckBox("Nach dem Einfuegen speichern")
        self.save_check.setChecked(True)
        self.insert_btn = QtWidgets.QPushButton("Minima als Atome einfuegen")
        self.insert_btn.setToolTip("Setzt an jedem gezeigten Minimum ein neues Atom in die aktive Gruppe\n"
                                   "(Occupancy/Intensitaet wie beim Seeding).")
        form.addRow(self.show_check)
        form.addRow("Schwelle (x tiefstes Minimum)", self.threshold)
        form.addRow("Mindestabstand", self.distance)
        form.addRow(self.atom_distance)
        form.addRow(self.checks["margin"])
        form.addRow("Rand [px]", margin)
        form.addRow(self.checks["collisions"])
        form.addRow(self.checks["loss"])
        form.addRow(self.save_check)
        form.addRow(self.insert_btn)
        self._form = form
        self.checks["margin"].toggled.connect(self._show_margin)
        self._show_margin(self.checks["margin"].isChecked())

    def _show_margin(self, on: bool) -> None:
        self._form.setRowVisible(self.spins["margin_px"], bool(on))

    def verify(self) -> Dict[str, bool]:
        """Keys of ``Session.minima(verify=...)``."""

        return {"check_margin": self.checks["margin"].isChecked(),
                "check_collisions": self.checks["collisions"].isChecked(),
                "check_loss": self.checks["loss"].isChecked()}

    def config_patch(self) -> Dict[str, float]:
        return {key: float(spin.value()) for key, spin in self.spins.items()}

    def insert_options(self) -> Dict[str, Any]:
        return {"threshold": float(self.threshold.value()), "distance_px": float(self.distance.value()),
                "atom_distance": self.atom_distance.isChecked(), **self.verify()}


class SeedingPanel(QtWidgets.QWidget):
    """Options of the random seeding; changes go to the core at once, also while it runs."""

    #: (key, label, minimum, maximum, step, decimals, tooltip); keys of SeedConfig or of the job
    MAIN = (
        ("max_atoms", "max. Atome (0 = frei)", 0, 1_000_000, 100, 0, "Seeding endet, sobald so viele Atome gesetzt sind."),
        ("trials", "max. Versuche", 1, 100_000_000, 1000, 0,
         "Seeding endet nach so vielen Versuchen (angenommen oder nicht)."),
    )
    NEIGHBOURS = (
        ("bond_A", "Bindungslaenge [A]", 0.0, 10.0, 0.05, 2, "Wahrscheinlichster Abstand zum Nachbaratom."),
        ("bond_sigma_A", "Bindung sigma [A]", 0.01, 5.0, 0.05, 2, "Breite der Gauss-Verteilung um die Bindungslaenge."),
        ("neighbour_min_A", "Nachbar min. Abstand [A]", 0.0, 10.0, 0.05, 2, "Harter Cutoff nach unten."),
        ("neighbour_max_A", "Nachbar max. Abstand [A]", 0.0, 10.0, 0.05, 2, "Harter Cutoff nach oben."),
    )
    GRADIENT = (
        ("gradient_temperature", "Gradient Temperatur", 0.01, 5.0, 0.05, 2,
         "Klein: fast immer die beste Stelle der Landschaft; gross: breiter gestreut."),
    )
    MOVES = (
        ("move_prob", "P(Atom verschieben)", 0.0, 1.0, 0.05, 2,
         "Anteil der Versuche, ein vorhandenes Atom zu verschieben statt eins einzufuegen."),
        ("remove_prob", "P(Atom entfernen)", 0.0, 1.0, 0.05, 2, "Anteil der Versuche, ein vorhandenes Atom wegzunehmen."),
        ("move_sigma_A", "Verschiebung sigma [A]", 0.0, 10.0, 0.05, 2, "Streuung der Gauss-Verschiebung eines Atoms."),
    )
    RELAX = (
        ("relax_prob", "P(Einfuegen + Ausweichen)", 0.0, 1.0, 0.05, 2,
         "Anteil der Versuche: neues Atom an einer von einem Nachbarn blockierten Stelle, der Nachbar\n"
         "sucht sich den besten neuen Platz. Nur STEM."),
        ("relax_A", "Ausweich-Reichweite [A]", 0.0, 10.0, 0.05, 2, "Nachbaratome in diesem Abstand duerfen ausweichen."),
    )
    TUNING = (
        ("tune_every", "Training alle N Versuche (0 = aus)", 0, 1_000_000, 100, 0,
         "Zwischendurch ein paar Gradientenschritte auf Sonde/Mikroskop-Parametern."),
        ("tune_steps", "Schritte je Training", 1, 1000, 1, 0,
         "So viele Gradientenschritte je Zwischentraining (siehe 'Training alle N Versuche')."),
    )
    FIELDS = MAIN + NEIGHBOURS + GRADIENT + MOVES + RELAX + TUNING
    JOB_KEYS = ("trials", "tune_every", "tune_steps")
    JOB_DEFAULTS = {"trials": 100_000, "tune_every": 0, "tune_steps": 3}

    #: how new positions are chosen: key -> (label, neighbour_seeding, gradient_seeding)
    STRATEGIES = {"uniform": ("gleichverteilt", False, False),
                  "neighbour": ("um vorhandene Atome", True, False),
                  "gradient": ("Loss-Landschaft (STEM)", False, True),
                  "both": ("um Atome + Landschaft (STEM)", True, True)}

    config_changed = QtCore.Signal(dict)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.stem = True
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.form = form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(form)
        self.strategy = QtWidgets.QComboBox()
        self.strategy.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.strategy.setMinimumContentsLength(12)
        self.strategy.setToolTip("Wo neue Atome gesetzt werden:\n"
                                 "gleichverteilt ueber das Bild; der Reihe nach im Bindungsabstand um vorhandene Atome;\n"
                                 "gezogen aus der Loss-Landschaft (angenommen wird weiterhin nur nach der exakten lokalen Loss).")
        self._fill_strategies()
        self.strategy.currentIndexChanged.connect(self._on_strategy)
        form.addRow("Positionen", self.strategy)
        self.weights = QtWidgets.QLineEdit("1")
        self.weights.setToolTip("Gewichte fuer neue Atome, getrennt durch Leerzeichen (z.B. 1 0.7 0.5 0.3).\n"
                                "Je Einfuegen gewinnt das Gewicht mit dem besten Loss.")
        self.weights.editingFinished.connect(self._on_weights)
        form.addRow("Gewichte", self.weights)
        self.spins: Dict[str, QtWidgets.QAbstractSpinBox] = {}
        self._add_fields(form, self.NEIGHBOURS + self.GRADIENT + self.MAIN)
        self.moves = CollapsibleSection("Verschieben / Entfernen / Ausweichen", expanded=False)
        moves_form = QtWidgets.QFormLayout()
        moves_form.setContentsMargins(0, 0, 0, 0)
        self.moves.content_layout.addLayout(moves_form)
        self._add_fields(moves_form, self.MOVES + self.RELAX)
        self.moves_form = moves_form
        outer.addWidget(self.moves)
        self.tuning = CollapsibleSection("Training zwischendurch", expanded=False)
        tuning_form = QtWidgets.QFormLayout()
        tuning_form.setContentsMargins(0, 0, 0, 0)
        self.tuning.content_layout.addLayout(tuning_form)
        self._add_fields(tuning_form, self.TUNING)
        outer.addWidget(self.tuning)
        self.show_values(dict(self.JOB_DEFAULTS))
        self._show_rows()

    def _add_fields(self, form: QtWidgets.QFormLayout, fields) -> None:
        for key, label, low, high, step, decimals, tip in fields:
            spin = double_spin(low, low, high, step, decimals, tip=tip) if decimals else int_spin(int(low), int(low), int(high), int(step), tip)
            spin.valueChanged.connect(lambda value, k=key: self._on_value(k, value))
            form.addRow(label, spin)
            self.spins[key] = spin

    def _fill_strategies(self) -> None:
        current = self.strategy.currentData()
        self.strategy.blockSignals(True)
        self.strategy.clear()
        for key, (label, _neighbour, gradient) in self.STRATEGIES.items():
            if self.stem or not gradient:
                self.strategy.addItem(label, key)
        index = self.strategy.findData(current)
        self.strategy.setCurrentIndex(max(index, 0))
        self.strategy.blockSignals(False)

    # ------------------------------------------------------------------ showing only what matters
    def _flags(self) -> Tuple[bool, bool]:
        _label, neighbour, gradient = self.STRATEGIES[self.strategy.currentData() or "uniform"]
        return neighbour, gradient

    def _show_rows(self) -> None:
        neighbour, gradient = self._flags()
        for key, *_ in self.NEIGHBOURS:
            self.form.setRowVisible(self.spins[key], neighbour)
        for key, *_ in self.GRADIENT:
            self.form.setRowVisible(self.spins[key], gradient)
        for key, *_ in self.RELAX:
            self.moves_form.setRowVisible(self.spins[key], self.stem)

    def _on_strategy(self, _index: int = 0) -> None:
        neighbour, gradient = self._flags()
        self._show_rows()
        self.config_changed.emit({"neighbour_seeding": neighbour, "gradient_seeding": gradient})

    def _on_weights(self) -> None:
        try:
            values = sorted({float(t) for t in self.weights.text().replace(",", " ").split()}, reverse=True)
        except ValueError:
            values = []
        if values and all(0.0 < v <= 1.5 for v in values):
            self.config_changed.emit({"weight_options": values})
        else:
            self.weights.setText(self._weights_text(self._weights))

    @staticmethod
    def _weights_text(values: Sequence[float]) -> str:
        return " ".join(f"{w:g}" for w in values)

    _weights: Sequence[float] = (1.0,)

    def _on_value(self, key: str, value) -> None:
        if key in self.JOB_KEYS:
            return
        if key == "max_atoms":
            self.config_changed.emit({"max_atoms": int(value) or None})
        else:
            self.config_changed.emit({key: float(value)})

    def show_values(self, config: Dict[str, Any]) -> None:
        """Show a SeedConfig dictionary (and job options) without sending anything."""

        for key, spin in self.spins.items():
            if key in config and config[key] is not None:
                set_quietly(spin, config[key])
            elif key == "max_atoms" and key in config:
                set_quietly(spin, 0)
        if "neighbour_seeding" in config or "gradient_seeding" in config:
            neighbour, gradient = self._flags()
            neighbour = bool(config.get("neighbour_seeding", neighbour))
            gradient = bool(config.get("gradient_seeding", gradient)) and self.stem
            for key, (_label, n, g) in self.STRATEGIES.items():
                if (n, g) == (neighbour, gradient):
                    index = self.strategy.findData(key)
                    self.strategy.blockSignals(True)
                    self.strategy.setCurrentIndex(max(index, 0))
                    self.strategy.blockSignals(False)
            self._show_rows()
        if "weight_options" in config:
            self._weights = tuple(config["weight_options"])
            set_quietly(self.weights, self._weights_text(self._weights))

    def job_options(self) -> Dict[str, int]:
        return {key: int(self.spins[key].value()) for key in self.JOB_KEYS}

    def set_stem(self, stem: bool) -> None:
        """The loss landscape and the relaxation need STEM (Part II, Section 5)."""

        self.stem = bool(stem)
        self._fill_strategies()
        self._show_rows()


class InsertPanel(QtWidgets.QGroupBox):
    """Insertion of atoms: one choice of method, the shared collision rule, the options of the method."""

    METHODS = (("Zufaellig wuerfeln (Seeding)", "seeding"), ("Aus Diff-Minima", "minima"),
               ("Manuell (Klick)", "manual"), ("Propeller (Atome spalten)", "propeller"),
               ("Aus ML-Vorhersage", "detector"))
    COLLISION = (("touch_A", "Entfernen bis [A]", "Atome, die naeher als das am neuen Atom liegen, werden entfernt."),
                 ("merge_A", "Verschieben bis [A]",
                  "Zwischen 'Entfernen bis' und diesem Radius wird nicht neu eingefuegt:\n"
                  "das Nachbaratom wandert in die Mitte zum neuen Punkt."))

    config_changed = QtCore.Signal(dict)
    method_changed = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__("Atome einfuegen", parent)
        self.seeding, self.minima = SeedingPanel(), MinimaPanel()
        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(form)
        self.method_combo = QtWidgets.QComboBox()
        self.method_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.method_combo.setMinimumContentsLength(12)
        for label, key in self.METHODS:
            self.method_combo.addItem(label, key)
        self.method_combo.setToolTip(
            "Wie Atome in die aktive Gruppe kommen:\n"
            "- Seeding: zufaellige Versuche (einfuegen, optional verschieben/entfernen/ausweichen);\n"
            "  behalten wird, was den Loss nicht verschlechtert. Laeuft als Job.\n"
            "- Diff-Minima: einmalig an den Minima von Sim - Target (dort fehlt Helligkeit) einfuegen,\n"
            "  wahlweise mit Rand, Kollisionsregel und Loss-Test.\n"
            "- Manuell: Linksklick setzt, Rechtsklick entfernt - ohne Loss-Test und ohne Kollisionsregel.\n"
            "- Propeller: jedes Atom testweise in zwei Atome spalten, die Achse drehen; gespalten wird\n"
            "  nur, wenn der Loss besser wird. Laeuft als Job.\n"
            "- ML-Vorhersage: die Atome, die der Detektor (Bereich ML-Detektion) findet, der Fit aber nicht hat,\n"
            "  mit der vorhergesagten Intensitaet einfuegen, wahlweise mit Kollisionsregel und Loss-Test.\n"
            "Fuer alle ausser Manuell gilt: nur im Arbeitsbereich (falls gesetzt), nicht im Rand, und beim\n"
            "Start werden Atome mit Occupancy unter 0.5 aus dem Modell entfernt.")
        form.addRow("Methode", self.method_combo)
        self.collision: Dict[str, QtWidgets.QDoubleSpinBox] = {}
        for key, label, tip in self.COLLISION:
            spin = double_spin(0.5 if key == "touch_A" else 1.0, 0.0, 10.0, 0.05, 2, tip=tip)
            spin.valueChanged.connect(lambda value, k=key: self.config_changed.emit({k: float(value)}))
            form.addRow(label, spin)
            self.collision[key] = spin
        layout.addWidget(self.seeding)
        layout.addWidget(self.minima)
        self.manual = QtWidgets.QLabel("Linksklick in Sim, Diff oder Target setzt ein Atom,\nRechtsklick entfernt das naechste "
                                       "(Radius unten).\nNicht aktiv, solange in der Toolbar Zoom oder Pan gewaehlt ist.")
        self.radius_spin = double_spin(3.0, 0.5, 50.0, 0.5, 1, suffix=" px", tip="Suchradius fuers Entfernen per Rechtsklick")
        self.manual_box = QtWidgets.QWidget()
        manual_layout = QtWidgets.QFormLayout(self.manual_box)
        manual_layout.setContentsMargins(0, 0, 0, 0)
        manual_layout.addRow(self.manual)
        manual_layout.addRow("Entfernradius", self.radius_spin)
        layout.addWidget(self.manual_box)
        self.propeller_box = QtWidgets.QWidget()
        prop = QtWidgets.QFormLayout(self.propeller_box)
        prop.setContentsMargins(0, 0, 0, 0)
        note = QtWidgets.QLabel("Geht alle Atome durch (vom letzten zum ersten) und spaltet jedes in zwei Atome im\n"
                                "gewaehlten Abstand. Die Achse des Paares wird gedreht, der Winkel mit dem besten\n"
                                "Loss zaehlt. Wird der Loss mit keinem Winkel besser, bleibt das Atom ungespalten.")
        self.prop_distance = double_spin(0.5, 0.05, 10.0, 0.05, 2, suffix=" A",
                                         tip="Abstand der beiden neuen Atome voneinander (Angstroem).")
        self.prop_angles = QtWidgets.QSpinBox()
        self.prop_angles.setRange(1, 90)
        self.prop_angles.setValue(12)
        self.prop_angles.setToolTip("Anzahl der Drehwinkel zwischen 0 und 180 Grad, die je Atom probiert werden.")
        self.prop_gain = double_spin(0.0, 0.0, 1.0, 0.0005, 5,
                                     tip="Der Loss muss mindestens um diesen Betrag besser werden, damit gespalten wird.")
        self.prop_first = QtWidgets.QComboBox()
        self.prop_first.addItem("Alle Winkel probieren, den besten nehmen", False)
        self.prop_first.addItem("Beim ersten Winkel mit besserem Loss weiter", True)
        self.prop_first.setToolTip("Erster Treffer: sobald ein Winkel den Loss um den Mindestgewinn unter den aktuellen\n"
                                   "Loss bringt, wird gespalten und das naechste Atom kommt dran (schneller).\n"
                                   "Sonst werden alle Winkel getestet und der beste genommen.")
        self.propeller_btn = QtWidgets.QPushButton("Propeller starten")
        self.propeller_btn.setToolTip("Pause/Resume/Stop gelten auch hierfuer.")
        prop.addRow(note)
        prop.addRow("Abstand", self.prop_distance)
        prop.addRow("Winkel", self.prop_angles)
        prop.addRow("Mindestgewinn Loss", self.prop_gain)
        prop.addRow("Suche", self.prop_first)
        prop.addRow(self.propeller_btn)
        layout.addWidget(self.propeller_box)
        self.detector_box = QtWidgets.QWidget()
        found = QtWidgets.QFormLayout(self.detector_box)
        found.setContentsMargins(0, 0, 0, 0)
        found.addRow(QtWidgets.QLabel("Setzt die vorhergesagten Atome ohne gefitteten Partner (cyan + der\n"
                                      "Vorhersage, Bereich ML-Detektion) ein, hellste zuerst, mit der\n"
                                      "vorhergesagten Intensitaet I."))
        self.det_collisions = QtWidgets.QCheckBox("Kollisionsregel")
        self.det_collisions.setChecked(True)
        self.det_collisions.setToolTip("Wie bei den Minima: Atome naeher als 'Entfernen bis' werden entfernt,\n"
                                       "bis 'Verschieben bis' wird zur Mitte verschoben.")
        self.det_loss = QtWidgets.QCheckBox("Loss darf nicht schlechter werden")
        self.det_loss.setChecked(True)
        self.det_loss.setToolTip("Ein Atom kommt nur hinein, wenn es den Loss nicht verschlechtert.")
        self.insert_detected_btn = QtWidgets.QPushButton("Fehlende Atome einfuegen")
        found.addRow(self.det_collisions)
        found.addRow(self.det_loss)
        found.addRow(self.insert_detected_btn)
        layout.addWidget(self.detector_box)

        self.duplicate_btn = QtWidgets.QPushButton("Doppelte Atome suchen")
        self.duplicate_btn.setToolTip(
            "Sucht besetzte Atome der aktiven Gruppe, die naeher als der Wert rechts beieinander liegen\n"
            "(zwei Atome auf einem Platz). Sie teilen sich die Intensitaet des Platzes: jedes sieht wie ein\n"
            "leichteres Atom aus, und exakt deckungsgleiche Atome trennen sich im Training nie wieder.\n"
            "Die Stellen werden im Bild rot eingekreist; geaendert wird nichts.\n"
            "Zusammenlegen: Modus Training, 'Modell bearbeiten' -> 'Nahe Atome verschmelzen'.")
        self.duplicate_spin = double_spin(0.5, 0.0, 5.0, 0.05, 2, prefix="d < ", suffix=" A",
                                          tip="Atome naeher als das gelten als doppelt (Graphen: Bindung 1.42 A).")
        self.duplicate_label = QtWidgets.QLabel("")
        self.duplicate_label.setWordWrap(True)
        self.duplicate_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.duplicate_label.setVisible(False)
        layout.addWidget(row_of(self.duplicate_btn, self.duplicate_spin))
        layout.addWidget(self.duplicate_label)

        self.seeding.config_changed.connect(self.config_changed.emit)
        self.method_combo.currentIndexChanged.connect(lambda _=None: self._method_changed())
        self._active = True
        self.set_active(False)

    def detector_options(self) -> Dict[str, Any]:
        return {"check_collisions": self.det_collisions.isChecked(), "check_loss": self.det_loss.isChecked()}

    def propeller_options(self) -> Dict[str, Any]:
        return {"distance_A": float(self.prop_distance.value()), "angles": int(self.prop_angles.value()),
                "min_gain": float(self.prop_gain.value()), "first": bool(self.prop_first.currentData())}

    @property
    def method(self) -> str:
        return self.method_combo.currentData()

    def _method_changed(self) -> None:
        self._apply()
        self.method_changed.emit(self.method)

    def set_active(self, active: bool) -> None:
        """Shown in the insertion mode only; the minima marks vanish with it."""

        self._active = bool(active)
        self._apply()

    def _apply(self) -> None:
        self.setVisible(self._active)
        self.seeding.setVisible(self.method == "seeding")
        self.minima.setVisible(self.method == "minima")
        self.manual_box.setVisible(self.method == "manual")
        self.propeller_box.setVisible(self.method == "propeller")
        self.detector_box.setVisible(self.method == "detector")
        if not self._active or self.method != "minima":
            self.minima.show_check.setChecked(False)

    DUPLICATE_LINES = 8

    def show_duplicates(self, report: Optional[Dict[str, Any]]) -> None:
        """The result of the check (``None``: nothing checked yet)."""

        self.duplicate_label.setVisible(report is not None)
        if report is None:
            self.duplicate_label.setText("")
            return
        if not report["sites"]:
            self.duplicate_label.setText(f"keine doppelten Atome (d < {report['distance_A']:.2f} A)")
            return
        lines = [f"{report['sites']} Stellen mit zusammen {report['atoms']} Atomen (d < {report['distance_A']:.2f} A):"]
        for site in report["list"][:self.DUPLICATE_LINES]:
            values = " + ".join(f"{v:.2f}" for v in site["intensity"])
            lines.append(f"Zeile {site['row']:.0f}, Spalte {site['col']:.0f}: {len(site['atoms'])} Atome, "
                         f"Abstand {site['distance_A']:.2f} A, I = {values} = {site['intensity_sum']:.2f}")
        if report["sites"] > self.DUPLICATE_LINES:
            lines.append(f"... und {report['sites'] - self.DUPLICATE_LINES} weitere")
        self.duplicate_label.setText("\n".join(lines))

    def show_values(self, config: Dict[str, Any]) -> None:
        """Show the configuration of the core without sending anything."""

        for key, spin in self.collision.items():
            if key in config:
                set_quietly(spin, float(config[key]))
        if "margin_px" in config:
            set_quietly(self.minima.spins["margin_px"], float(config["margin_px"]))
        self.seeding.show_values(config)


class DetectionPanel(CollapsibleSection):
    """ML-Detektion: two buttons that open the standalone predict and train interfaces, plus the overlay.

    Training and prediction themselves live in their own windows (``temsim_gui.train_gui`` and
    ``temsim_gui.predict``).  This panel only launches them and shows the comparison of a handed-back
    prediction with the fit (which the core computes).
    """

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__("ML-Detektion", expanded=False, parent=parent)
        self.setToolTip(
            "Atome per neuronalem Netz finden. Zwei eigene Fenster:\n"
            "- Vorhersage: ein globales Modell (~/data/models) auf Target + I-Target anwenden. Nach 'Übernehmen'\n"
            "  gehen die Positionen hierher zurueck; der Core entscheidet, welche dem Fit fehlen, und fuegt sie ein\n"
            "  (Methode 'Aus ML-Vorhersage' bei 'Atome einfuegen').\n"
            "- Training: ein Modell auf diesem Lauf oder auf Eintraegen der Sammlung trainieren (mit\n"
            "  Fortschrittsbalken), dann 'als global setzen'.\n"
            "- Sammlung: gute Optimierungen als Schnappschuss sammeln, in Gruppen (Schlagworte).\n"
            "Braucht i_target.tif.")
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        self.content_layout.addLayout(form)
        self.missing_label = QtWidgets.QLabel("Kein I-Target geladen: ML-Vorhersage ist gesperrt.")
        self.missing_label.setStyleSheet("color: #c62828")
        self.missing_label.setWordWrap(True)
        form.addRow(self.missing_label)

        self.predict_btn = QtWidgets.QPushButton("Vorhersage-GUI öffnen …")
        self.predict_btn.setToolTip("Öffnet das Vorhersage-Fenster, vorbelegt mit Target und I-Target dieses Laufs.")
        self.train_btn = QtWidgets.QPushButton("Training-GUI öffnen …")
        self.train_btn.setToolTip("Öffnet das Trainings-Fenster für diesen Lauf (Fortschrittsbalken, als global setzen).")
        form.addRow(self.predict_btn)
        form.addRow(self.train_btn)

        self.group_combo = QtWidgets.QComboBox()
        self.group_combo.setEditable(True)
        self.group_combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        self.group_combo.setMinimumContentsLength(10)
        self.group_combo.setToolTip("Gruppe des neuen Eintrags (z.B. 'Optimiert', 'Handverlesen'). Ein neuer Name\n"
                                    "legt die Gruppe an; leer = ohne Gruppe. Zuordnen und Auswaehlen in der Training-GUI.")
        self.collect_btn = QtWidgets.QPushButton("Zur Sammlung")
        self.collect_btn.setToolTip("Den jetzigen Stand dieses Laufs (Target, I-Target, gefittete Atome mit I) als\n"
                                    "Schnappschuss in die Sammlung guter Optimierungen (~/data/ml_collection) legen.\n"
                                    "Aus der Sammlung wird in der Training-GUI trainiert.")
        form.addRow("Sammlung", row_of(self.group_combo, self.collect_btn))

        self.tolerance = double_spin(0.5, 0.05, 5.0, 0.05, 2, suffix=" A",
                                     tip="Vorhersage und gefittetes Atom gelten als dasselbe Atom, wenn sie naeher\n"
                                         "als das liegen (bestimmt, was 'neu' ist).")
        form.addRow("Toleranz Vergleich", self.tolerance)
        self.show_pred = QtWidgets.QCheckBox("Vorhersage anzeigen")
        self.show_pred.setToolTip("Kreise: vorhergesagte Atome mit gefittetem Partner (weiss) und ohne (cyan +:\n"
                                  "dort fehlt dem Fit vermutlich ein Atom).")
        self.show_dev = QtWidgets.QCheckBox("Abweichungen markieren")
        self.show_dev.setToolTip("Rotes x: gefittete Atome, die das Netz nicht bestaetigt (moegliche Fehl-Atome).")
        form.addRow(row_of(self.show_pred, self.show_dev))
        self.result_label = QtWidgets.QLabel("-")
        self.result_label.setWordWrap(True)
        form.addRow("Ergebnis", self.result_label)
        self.set_available(False, True)

    # ------------------------------------------------------------------ showing
    def set_available(self, has_target: bool, idle: bool) -> None:
        self.missing_label.setVisible(not has_target)
        self.predict_btn.setEnabled(has_target)
        self.train_btn.setEnabled(has_target)
        self.collect_btn.setEnabled(has_target)

    @property
    def group(self) -> str:
        return self.group_combo.currentText().strip()

    def set_groups(self, groups: Sequence[str]) -> None:
        text = self.group_combo.currentText()
        self.group_combo.blockSignals(True)
        self.group_combo.clear()
        self.group_combo.addItems(list(groups))
        self.group_combo.setEditText(text)
        self.group_combo.blockSignals(False)

    def show_result(self, summary: Dict[str, Any]) -> None:
        self.result_label.setText(f"{summary.get('predicted', 0)} vorhergesagt ({summary.get('model') or '-'}): "
                                  f"{summary.get('new', 0)} fehlen im Fit, {summary.get('unconfirmed', 0)} gefittete "
                                  f"nicht bestaetigt")


class NitrogenPanel(QtWidgets.QGroupBox):
    """Stickstoff-Validierung: hand-marked N (ImageJ .roi), a carbon reference, discs around the marks; the core
    optimises there and compares the intensities of the marks with the carbon reference (histogram)."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__("Stickstoff-Validierung", parent)
        self.setToolTip(
            "Die von Hand markierten Stickstoffe (.roi aus ImageJ) gelten als wahr: dort sitzt ein Atom, dessen\n"
            "Intensitaet frei optimiert wird (es darf auch C oder O herauskommen).\n"
            "Optimiert wird nur in Kreisen um die Marken und in einer C-Referenz (Bereich nur mit Kohlenstoff,\n"
            "kalibriert den Kontrast); der Loss zaehlt nur dort, Atome ausserhalb bleiben wie sie sind.\n"
            "Kohlenstoffe findet das globale ML-Modell.\n"
            "Ergebnis: I / <I> der C-Referenz als Histogramm, Tabellen im Ausgabeordner (nitrogen/).")
        form = QtWidgets.QFormLayout(self)
        self.roi_edit = QtWidgets.QLineEdit()
        self.roi_edit.setPlaceholderText("leer: .roi im Datenordner")
        self.roi_btn = QtWidgets.QPushButton("…")
        self.roi_btn.setFixedWidth(30)
        self.load_btn = QtWidgets.QPushButton("Laden")
        form.addRow("Marken (.roi)", row_of(self.roi_edit, self.roi_btn, self.load_btn))
        self.marks_label = QtWidgets.QLabel("keine Marken")
        self.show_marks = QtWidgets.QCheckBox("anzeigen")
        self.show_marks.setChecked(True)
        form.addRow(row_of(self.marks_label, self.show_marks))

        self.radius = double_spin(5.0, 1.0, 30.0, 0.5, 1, suffix=" Å",
                                  tip="Radius der Kreise um jede Marke: dort werden die Kohlenstoffe gesucht und\n"
                                      "optimiert (5 Å reicht bis zur dritten Nachbarschale).")
        self.neighbour = double_spin(3.0, 0.5, 20.0, 0.25, 2, suffix=" Å",
                                     tip="Ausgewertete C-Nachbarn: Abstand zur Marke hoechstens so viel (kleiner als\n"
                                         "der Radius, weil am Kreisrand Atome ausserhalb fehlen).")
        form.addRow("Radius um N", self.radius)
        form.addRow("Nachbarn bis", self.neighbour)

        self.size = double_spin(2.0, 0.3, 20.0, 0.1, 1, suffix=" nm",
                                tip="Kantenlaenge der vorgeschlagenen C-Referenz. Passt kein Quadrat dieser Groesse\n"
                                    "(Abstand zu den Marken, Defekte, Maske), wird es schrittweise kleiner.")
        self.suggest_btn = QtWidgets.QPushButton("vorschlagen")
        self.zoom_btn = QtWidgets.QPushButton("= Zoom")
        self.zoom_btn.setToolTip("Den aktuellen Zoom als C-Referenz nehmen (nur Kohlenstoff darin!).")
        form.addRow("C-Referenz", row_of(self.size, self.suggest_btn, self.zoom_btn))
        self.reference_label = QtWidgets.QLabel("-")
        self.reference_label.setWordWrap(True)
        form.addRow("", self.reference_label)

        self.steps = int_spin(1500, 10, 1_000_000, 100, tip="hoechstens so viele Trainingsschritte")
        self.patience = int_spin(200, 0, 1_000_000, 50,
                                 tip="Konvergenz: Ende, wenn der Loss so viele Schritte nicht besser wurde (0 = aus)")
        form.addRow("Schritte", row_of(self.steps, QtWidgets.QLabel("Konvergenz"), self.patience))
        self.train_aberrations = QtWidgets.QCheckBox("Aberrationen")
        self.train_positions = QtWidgets.QCheckBox("Positionen")
        self.train_intensities = QtWidgets.QCheckBox("Intensitäten")
        self.train_normalisation = QtWidgets.QCheckBox("Normierung")
        for box, tip in ((self.train_aberrations, "alle Aberrationen der Optik"),
                         (self.train_positions, "Positionen aller Atome (Marken und Kohlenstoffe)"),
                         (self.train_intensities, "Intensitaeten aller Atome; aus: die Startwerte bleiben\n"
                                                  "(ML-Vorhersage), das Histogramm zeigt dann nur diese"),
                         (self.train_normalisation, "Skala und Untergrund des Bildes")):
            box.setChecked(True)
            box.setToolTip(tip)
        form.addRow("Trainiert", row_of(self.train_aberrations, self.train_positions))
        form.addRow("", row_of(self.train_intensities, self.train_normalisation))
        self.insert_atoms = QtWidgets.QCheckBox("Kohlenstoffe per ML einfügen")
        self.insert_atoms.setChecked(True)
        self.insert_atoms.setToolTip("An: das globale ML-Modell sagt die Atome in den Kreisen und der Referenz\n"
                                     "vorher, fehlende werden eingefuegt.\n"
                                     "Aus: es wird nichts eingefuegt ausser einem Atom an jeder Marke, an der noch\n"
                                     "keines sitzt (Start als Kohlenstoff); die uebrigen Atome muessen schon da sein.")
        form.addRow("Beim Start", self.insert_atoms)
        self.exponent = double_spin(1.7, 0.5, 3.0, 0.1, 2,
                                    tip="Erwartungslinien im Histogramm: (Z/6)^n, ADF etwa n = 1.7")
        form.addRow("Exponent n", self.exponent)

        self.start_btn = QtWidgets.QPushButton("Validierung starten")
        self.start_btn.setToolTip("Marken setzen, ML findet die Kohlenstoffe, Training (was unter 'Trainiert'\n"
                                  "gewaehlt ist) in den Kreisen und der Referenz, dann Auswertung und Export.")
        self.focus_btn = QtWidgets.QPushButton("Fokus aufheben")
        self.focus_btn.setToolTip("Der Loss zaehlt wieder im ganzen Bild (die Atome bleiben).")
        form.addRow(row_of(self.start_btn, self.focus_btn))
        self.result_label = QtWidgets.QLabel("-")
        self.result_label.setWordWrap(True)
        form.addRow("Ergebnis", self.result_label)
        self.histogram_btn = QtWidgets.QPushButton("Histogramm …")
        self.histogram_btn.setEnabled(False)
        form.addRow(self.histogram_btn)

    def options(self) -> Dict[str, Any]:
        return {"radius_A": float(self.radius.value()), "neighbour_A": float(self.neighbour.value()),
                "reference_nm": float(self.size.value()), "max_steps": int(self.steps.value()),
                "patience": int(self.patience.value()), "exponent": float(self.exponent.value()),
                "aberrations": "all" if self.train_aberrations.isChecked() else "none",
                "positions": self.train_positions.isChecked(),
                "intensities": self.train_intensities.isChecked(),
                "normalisation": self.train_normalisation.isChecked(),
                "insert": self.insert_atoms.isChecked()}

    def show_state(self, state: Dict[str, Any], pixel_A: Optional[float] = None) -> None:
        marks = int(state.get("marks") or 0)
        self.marks_label.setText(f"{marks} Marken" + (f" ({state['source'].rsplit('/', 1)[-1]})"
                                                      if state.get("source") else "") if marks else "keine Marken")
        ref = state.get("reference")
        if ref:
            text = f"Zeilen {ref[0]}–{ref[1]}, Spalten {ref[2]}–{ref[3]}"
            if pixel_A:
                text += f" ({(ref[1] - ref[0]) * pixel_A / 10:.2f} × {(ref[3] - ref[2]) * pixel_A / 10:.2f} nm)"
            self.reference_label.setText(text)
        else:
            self.reference_label.setText("-")
        self.focus_btn.setEnabled(bool(state.get("focus")))
        summary = state.get("summary")
        self.histogram_btn.setEnabled(bool(summary))
        if summary:
            def spread(part) -> str:
                if not part.get("count"):
                    return "- (n=0)"
                return f"{part['mean']:.3f} ± {part['std']:.3f} (Median {part['median']:.3f}, n={part['count']})"
            self.result_label.setText(
                f"N: I/I_C = {spread(summary['nitrogen'])}\n"
                f"C-Nachbarn: {spread(summary['neighbours'])}\n"
                f"C-Referenz: {spread(summary['reference'])}\n"
                f"Erwartung N {summary['expected']['N']:.2f}, O {summary['expected']['O']:.2f}"
                + (f"; {summary['lost']} Marken ohne Atom" if summary.get("lost") else ""))
        else:
            self.result_label.setText("-")


class StrainPanel(QtWidgets.QWidget):
    """Control points of the displacement field, per group."""

    apply_clicked = QtCore.Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setToolTip("Zahl der Kontrollpunkte je Gruppe. Beim Uebernehmen wird das vorhandene Feld interpoliert -\n"
                        "Verfeinern kostet fast nichts, Vergroebern verliert Struktur.")
        self.form = QtWidgets.QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.spins: Dict[str, List[QtWidgets.QSpinBox]] = {}

    def build(self, control_points: Dict[str, Sequence[int]]) -> None:
        """One row per group; the rows are rebuilt when a different run is opened."""

        self.spins.clear()
        while self.form.rowCount() > 0:
            self.form.removeRow(0)
        for name, points in control_points.items():
            holder = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(holder)
            layout.setContentsMargins(0, 0, 0, 0)
            spins = []
            for index, value in enumerate(points):
                spin = int_spin(int(value), 2, 200)
                layout.addWidget(spin)
                if index == 0:
                    layout.addWidget(QtWidgets.QLabel("x"))
                spins.append(spin)
            self.spins[name] = spins
            self.form.addRow(name, holder)
        self.apply_btn = QtWidgets.QPushButton("uebernehmen (interpoliert)")
        self.apply_btn.clicked.connect(self.apply_clicked.emit)
        self.form.addRow("", self.apply_btn)

    def values(self) -> Dict[str, List[int]]:
        return {name: [int(s.value()) for s in spins] for name, spins in self.spins.items()}
