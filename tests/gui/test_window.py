"""Part V, Sections 5-12: the window against a real core (offscreen)."""

import os

import numpy as np
import pytest

from temsim.service.client import Client

from ..service.helpers import make_run

from temsim_gui.connection import Connection
from temsim_gui.main_window import MainWindow


@pytest.fixture
def window(server, tmp_path, qapp, pump):
    path, _, _ = make_run(tmp_path / "run", n=(20, 12))
    with Client(server.endpoint, timeout=60.0) as c:
        c.open_run(path)
    connection = Connection(server.endpoint, timeout=60.0)
    w = MainWindow(connection)
    pump(lambda: w.controller.experiment is not None and w.canvas.frame is not None)
    yield w
    w.controller.finish(False)
    connection.close()
    w.close()


def test_opens_and_fills_panels(window, pump):
    c = window.controller
    assert [g.name for g in c.experiment.groups] == ["g1"]
    assert len(window.canvas.frame.layers) == 2 and window.canvas.frame.shape == (64, 72)
    assert window.control.tile_combo.count() > 3
    pump(lambda: bool(window.values.current()))
    assert window.train.touched is False


def test_edit_buttons_round_trip(window, pump):
    window.control.remove_spin.setValue(2.0)
    count = sum(len(layer.pos) for layer in window.canvas.frame.layers)
    revision = window.canvas.frame.revision
    window.control.remove_btn.click()
    pump(lambda: window.canvas.frame.revision != revision)
    assert sum(len(layer.pos) for layer in window.canvas.frame.layers) < count


def test_training_runs_and_stops(window, pump):
    window.control.start_btn.click()
    pump(lambda: window.controller.state == "running")
    pump(lambda: len(window.canvas.history) > 3)
    window.control.stop_btn.click()
    pump(lambda: window.controller.state == "idle")
    assert np.isfinite(window.canvas.history.arrays()[1]).all()


def test_seeding_view_and_live_patch(window, pump):
    window.control.set_mode("insert")
    window.control.seed_btn.click()
    pump(lambda: window.controller.job_kind == "seeding")
    assert "ux" not in window.canvas.keys()
    assert "hist_w" in window.canvas.keys()
    window.seeding.spins["move_sigma_A"].setValue(0.3)
    pump(lambda: window.controller.state == "running" or window.controller.state == "idle")
    window.control.stop_btn.click()
    pump(lambda: window.controller.state == "idle")
    window.control.set_mode("training")
    window.control.start_btn.click()
    pump(lambda: window.controller.job_kind == "training" and "hist" in window.canvas.keys())
    window.control.stop_btn.click()
    pump(lambda: window.controller.state == "idle")


def test_work_window_follows_the_zoom(window, pump):
    from temsim_gui import tiles
    canvas = window.canvas
    canvas.set_view(tiles.COMPARE)
    canvas.axes_by_key["sim"].set_xlim(9.5, 29.5)
    canvas.axes_by_key["sim"].set_ylim(4.5, 24.5)
    window.control.window_check.setChecked(True)
    pump(lambda: canvas.work_window is not None)
    assert canvas.work_window == (5, 25, 10, 30) and len(canvas._window_artists) == 3
    with Client(window.connection.endpoint, timeout=60.0) as c:
        assert c.info()["info"]["window"] == [5, 25, 10, 30]
    window.control.start_btn.click()
    pump(lambda: len(canvas.history) > 3)
    window.control.stop_btn.click()
    pump(lambda: window.controller.state == "idle")
    window.control.window_check.setChecked(False)
    pump(lambda: canvas.work_window is None)
    assert not canvas._window_artists


def test_minima_marks(window, pump):
    window.control.set_mode("insert")
    window.insert.method_combo.setCurrentIndex(window.insert.method_combo.findData("minima"))
    window.minima.show_check.setChecked(True)
    pump(lambda: window.canvas.minima_points is not None)
    assert window.canvas.minima_points.shape[1] == 2


def test_spawned_core_and_launch_arguments(tmp_path, qapp, pump):
    from temsim_gui.connection import spawn_core
    from temsim_gui.launch import parse
    assert parse(["--run", "x", "--device", "cpu"]).device == "cpu"
    core = spawn_core("cpu")
    try:
        path, _, _ = make_run(tmp_path / "run", n=(10, 6))
        connection = Connection(core.endpoint, timeout=60.0)
        window = MainWindow(connection, core)
        window.controller.open_run(path)
        pump(lambda: window.canvas.frame is not None)
        window.close()
        pump(lambda: core.process.poll() is not None, timeout=30)
    finally:
        core.stop()


def test_loss_blit_does_not_stack_ticks(window):
    canvas = window.canvas
    canvas.draw()
    canvas.history.reset()
    for n, step in enumerate(range(0, 4000, 40)):
        canvas.history.add(step, -0.01 - step / 11000.0)
        if n % 10 == 0:
            canvas.update_loss()
    canvas.update_loss()
    height = canvas.get_width_height(physical=True)[1]
    box = canvas._loss_box
    rows, columns = slice(height - int(box.y1), height - int(box.y0)), slice(0, 280)

    def ink():
        return int((np.asarray(canvas.buffer_rgba())[rows, columns, :3].max(axis=2) < 100).sum())

    incremental = ink()
    canvas.draw()
    assert incremental < 1.25 * ink()


def test_only_what_the_mode_needs_is_shown(window, pump):
    w, c = window, window.control

    def shown(widget):
        return not widget.isHidden()

    assert c.mode == "training"
    assert shown(c.start_btn) and not shown(c.seed_btn) and shown(c.gradient_box) and shown(w.editor_scroll)
    assert not shown(w.insert) and shown(w.strain_section)
    assert not shown(c.pause_btn) and not shown(c.resume_btn) and not shown(c.stop_btn)

    c.set_mode("insert")
    assert shown(w.insert) and shown(c.seed_btn) and not shown(c.start_btn)
    assert shown(w.seeding) and not shown(w.minima)
    assert not shown(c.gradient_box) and not shown(c.edit_section)
    assert not shown(w.editor_scroll) and not shown(w.strain_section)
    w.insert.method_combo.setCurrentIndex(w.insert.method_combo.findData("minima"))
    assert shown(w.minima) and not shown(w.seeding) and not shown(c.seed_btn)

    c.set_mode("training")
    w.insert.method_combo.setCurrentIndex(0)
    c.start_btn.click()
    pump(lambda: w.controller.state == "running")
    assert shown(c.pause_btn) and shown(c.stop_btn) and not shown(c.resume_btn)
    assert not c.mode_combo.isEnabled()
    c.pause_btn.click()
    pump(lambda: w.controller.state == "paused")
    assert shown(c.resume_btn) and not shown(c.pause_btn)
    c.stop_btn.click()
    pump(lambda: w.controller.state == "idle")


def test_insertion_options_follow_the_strategy_and_stay_in_sync(window, pump):
    s = window.seeding
    form = s.form
    assert form.isRowVisible(s.spins["max_atoms"])
    assert not form.isRowVisible(s.spins["bond_A"]) and not form.isRowVisible(s.spins["gradient_temperature"])
    s.strategy.setCurrentIndex(s.strategy.findData("neighbour"))
    assert form.isRowVisible(s.spins["bond_A"]) and not form.isRowVisible(s.spins["gradient_temperature"])
    s.set_stem(False)
    assert s.strategy.findData("gradient") < 0 and s.strategy.currentData() == "neighbour"
    s.set_stem(True)
    assert s.strategy.findData("both") >= 0
    s.show_values({"neighbour_seeding": True, "gradient_seeding": True})
    assert s.strategy.currentData() == "both" and form.isRowVisible(s.spins["gradient_temperature"])
    window.insert.show_values({"touch_A": 0.7, "merge_A": 1.3})
    assert window.insert.collision["touch_A"].value() == 0.7
    assert "touch_A" not in s.spins


def test_workspace_loading_and_saving_by_name(tmp_path, qapp, pump):
    from temsim.service.jobs import Clock
    from temsim.service.server import Server
    from temsim_gui.open_dialog import OpenDialog

    make_run(tmp_path / "ws" / "alt", n=(20, 12))
    server = Server("tcp://127.0.0.1:*", device="cpu", clock=Clock(frame_interval=0.0, save_interval=0),
                    workspace=str(tmp_path / "ws"))
    server.start()
    connection = Connection(server.endpoint, timeout=60.0)
    window = MainWindow(connection)
    try:
        c = window.controller
        pump(lambda: c.workspace is not None)
        listing = {}
        c.send(c.client.workspace, listing.update)
        pump(lambda: bool(listing))
        dialog = OpenDialog(listing)
        assert dialog.tree.topLevelItemCount() == 1 and dialog.selected() is None
        dialog.tree.topLevelItem(0).setSelected(True)
        entry = dialog.selected()
        assert entry["path"] == "alt" and dialog.open_button.isEnabled() and dialog.resume
        c.open_entry(entry)
        pump(lambda: c.experiment is not None and window.canvas.frame is not None)
        c.save_named("kopie")
        pump(lambda: (tmp_path / "ws" / "kopie" / "experiment.json").exists())
    finally:
        c.finish(False)
        connection.close()
        window.close()
        server.stop()


def test_link_panel_shows_the_core_and_can_stop_it(tmp_path, qapp, pump):
    from temsim.service.jobs import Clock
    from temsim.service.server import Server
    core = Server("tcp://127.0.0.1:0", "cpu", Clock(0.2))
    endpoint = core.start()
    connection = Connection(endpoint, timeout=60.0)
    w = MainWindow(connection)
    try:
        link, c = w.link, w.controller
        assert link.endpoint_label.text() == endpoint and link.device_label.text() == "cpu"
        connection.last_seen -= 10.0                       # a quiet core is asked
        c.check_link()
        pump(lambda: "verbunden" in link.state_label.text() and link.rtt_label.text().endswith("ms"))
        c.shutdown_core()
        pump(lambda: "gestoppt" in link.state_label.text())
        core._thread.join(10.0)
        assert not core._thread.is_alive() and not link.shutdown_btn.isEnabled()
    finally:
        c._link_timer.stop()
        connection.close(timeout=2.0)
        w.close()
        core.stop()


def test_detector_handoff_shows_and_inserts(server, tmp_path, qapp, pump):
    """The predict tool hands positions back; the main GUI overlays them and inserts the new ones."""

    import os

    path, _, target = make_run(tmp_path / "run", n=(20, 12))
    np.save(os.path.join(path, "i_target.npy"), (target ** 2).astype(np.float32))
    server.session.set_workspace(str(tmp_path / "ws"))
    with Client(server.endpoint, timeout=60.0) as c:
        c.open_run(path)
    server.session.detection.collection_root = str(tmp_path / "coll")
    connection = Connection(server.endpoint, timeout=60.0)
    w = MainWindow(connection)
    try:
        pump(lambda: w.controller.experiment is not None and w.canvas.frame is not None)
        d = w.detection
        pump(lambda: d.predict_btn.isEnabled())

        # the open run goes into the collection, into a new group
        d.group_combo.setEditText("Handverlesen")
        d.collect_btn.click()
        pump(lambda: d.group_combo.findText("Handverlesen") >= 0)
        entries = server.session.detection.collection().entries("Handverlesen")
        assert len(entries) == 1 and entries[0]["atoms"] > 0
        assert not d.missing_label.isVisibleTo(d)

        # the ML tools are processes of their own (they import torch): record instead of starting them
        started = []
        w.controller._start_process = lambda module, args, done=None: started.append((module, args, done))

        # the predict tool gets the images of the open run (needs i_target) and a handoff file
        w.controller.open_predict_window()
        module, args, finished = started[-1]
        assert module == "temsim_ml.predict"
        given = dict(zip(args[::2], args[1::2]))
        assert np.array_equal(np.load(given["--target"]), w.canvas.frame.target.astype(np.float32))
        assert np.load(given["--i-target"]).shape == w.canvas.frame.i_target.shape

        # "Übernehmen" there writes the confirmed prediction: one atom in a gap, one on a fitted atom
        from temsim_ml.predict import write_handoff
        fitted, _ = server.session.detection.fitted_atoms()
        write_handoff(given["--handoff"], np.array([fitted[0] + (4.0, 4.0), fitted[0]]), np.array([3.0, 6.0]))
        d.show_dev.setChecked(True)
        finished()                                               # the process ends: the GUI takes the file
        pump(lambda: d.result_label.text() != "-")
        assert d.show_pred.isChecked() and not os.path.exists(os.path.dirname(given["--handoff"]))
        assert len(w.canvas.detected) >= 1

        # insert the ones the fit lacks (checks off so the gap atom goes in)
        w.control.set_mode("insert")
        w.insert.method_combo.setCurrentIndex(w.insert.method_combo.findData("detector"))
        assert w.insert.detector_box.isVisibleTo(w.insert)
        w.insert.det_collisions.setChecked(False)
        w.insert.det_loss.setChecked(False)
        revision = w.canvas.frame.revision
        w.insert.insert_detected_btn.click()
        pump(lambda: w.canvas.frame.revision != revision)

        # the training tool is started for this run
        w.controller.open_train_window()
        assert started[-1][:2] == ("temsim_ml.train", ["--run", server.session.info()["out_dir"]])
    finally:
        w.controller.finish(False)
        connection.close()
        w.close()


def test_nitrogen_mode_loads_marks_runs_and_shows_the_histogram(window, pump, tmp_path, monkeypatch):
    from temsim.learning import detection as det
    from temsim_gui.panels import NITROGEN
    from ..data.test_roi_nitrogen import point_roi

    model = det.save_detector(str(tmp_path / "models" / "m"), det.UNet(2, 8, 2), {"scale": 6.0})
    monkeypatch.setattr(det, "resolve_model", lambda name="": model)
    from temsim.service.detection import Detection          # an untrained net: insert nothing it "finds"
    monkeypatch.setattr(Detection, "insert", lambda self, **_k: {"candidates": 0, "accepted": 0})
    c, n = window.controller, window.nitrogen
    run = c.info["out_dir"]
    frame = c.canvas.frame
    np.save(os.path.join(run, "i_target.npy"), np.asarray(frame.target, dtype=np.float32) ** 2)
    c.open_run(run)
    pump(lambda: c.info.get("i_target"))
    window.control.set_mode(NITROGEN)
    assert not n.isHidden() and window.insert.isHidden() and not window.control.start_btn.isVisible()
    atoms = c.canvas.frame.layers[0].pos
    corner = atoms[np.argsort(atoms.sum(axis=1))[:2]]                 # two atoms near a corner
    (tmp_path / "marks.roi").write_bytes(point_roi(list(corner[:, 1]), list(corner[:, 0])))
    n.roi_edit.setText(str(tmp_path / "marks.roi"))
    n.load_btn.click()
    pump(lambda: len(window.canvas.nitrogen_marks) == 2)
    n.radius.setValue(0.5)
    n.size.setValue(0.5)
    n.suggest_btn.click()
    pump(lambda: window.canvas.nitrogen_reference is not None)
    assert "Zeilen" in n.reference_label.text()
    c.nitrogen_reference([0, 64, 24, 72])                          # a larger one: the test run has few atoms
    pump(lambda: window.canvas.nitrogen_reference == (0, 64, 24, 72))
    n.steps.setValue(3)
    n.patience.setValue(0)
    n.neighbour.setValue(1.0)
    assert n.options()["aberrations"] == "all" and n.options()["intensities"] is True
    n.train_aberrations.setChecked(False)
    n.train_positions.setChecked(False)
    assert n.options()["aberrations"] == "none" and n.options()["positions"] is False
    n.start_btn.click()
    pump(lambda: c._histogram is not None and c._histogram.isVisible(), timeout=120)
    assert "N: I/I_C" in n.result_label.text() and n.histogram_btn.isEnabled() and n.focus_btn.isEnabled()
    c._histogram.close()                                           # the button shows the result again
    assert not c._histogram.isVisible()
    n.histogram_btn.click()
    assert c._histogram.isVisible()
    n.focus_btn.click()
    pump(lambda: not n.focus_btn.isEnabled())


def test_duplicate_check_lists_and_marks_the_sites(window, pump):
    window.control.set_mode("insert")
    assert not window.insert.duplicate_btn.isHidden() and window.insert.duplicate_label.isHidden()
    window.insert.duplicate_spin.setValue(0.05)             # the random atoms of the test run lie close together
    window.insert.duplicate_btn.click()
    pump(lambda: not window.insert.duplicate_label.isHidden())
    assert "keine doppelten Atome" in window.insert.duplicate_label.text() and not len(window.canvas.duplicate_points)
    spot = window.canvas.frame.layers[0].pos[3]
    window.controller.edit("add_atoms", points=[[float(spot[0]), float(spot[1])]])      # a second atom on the site
    pump(lambda: len(window.canvas.duplicate_points) == 1)                # the check repeats itself after an edit
    assert "1 Stellen mit zusammen 2 Atomen" in window.insert.duplicate_label.text()
    assert np.allclose(window.canvas.duplicate_points[0], spot, atol=1e-3) and window.canvas._duplicate_artists
    window.controller.edit("merge_close", distance_A=0.05)
    pump(lambda: len(window.canvas.duplicate_points) == 0)
    assert not window.canvas._duplicate_artists
