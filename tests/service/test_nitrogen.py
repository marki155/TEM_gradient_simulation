"""Nitrogen validation in the core: marks, reference, focus, the job, extraction and files."""

import os

import numpy as np
import pytest

from temsim.learning import detection as det
from temsim.service.nitrogen import NitrogenError, NitrogenJob
from temsim.service.session import Session

from .helpers import make_run


@pytest.fixture
def session(tmp_path):
    path, _, target = make_run(tmp_path / "run")
    np.save(os.path.join(path, "i_target.npy"), (target ** 2).astype(np.float32))
    s = Session("cpu")
    s.set_workspace(str(tmp_path / "ws"))
    s.open_run(path)
    return s


def test_reference_avoids_the_marks_and_the_focus_is_discs_plus_reference(session):
    n = session.nitrogen
    with pytest.raises(NitrogenError):
        n.suggest_reference()
    n.set_points([[14.0, 14.0], [20.0, 16.0], [500.0, 500.0]])        # the last one lies outside
    assert len(n.points) == 2
    r0, r1, c0, c1 = n.suggest_reference(size_nm=0.6, radius_A=0.5)
    px = n.pixel_A()
    for row, col in n.points:                                         # keeps radius + 1 A from every mark
        dr, dc = max(r0 - row, 0, row - (r1 - 1)), max(c0 - col, 0, col - (c1 - 1))
        assert np.hypot(dr, dc) >= 1.5 / px - 1e-9
    n.radius_A = 1.0
    focus = n.focus_mask()
    assert focus[14, 14] and focus[r0, c0] and not focus[14, 14 + 6] and focus.sum() < focus.size / 2
    n.apply_focus(True)
    loss_mask = session.model.objective.regions()[1].cpu().numpy()
    assert (loss_mask == focus).all()
    n.apply_focus(False)
    assert session.model.objective.focus is None


def test_training_with_a_focus_leaves_the_atoms_outside_alone(session):
    import torch
    n, params = session.nitrogen, session.model.params
    atoms, _ = session.detection.fitted_atoms()
    n.set_points(atoms[[5]])
    n.radius_A = 1.5
    n.apply_focus(True)
    layer = session.model.settings.layer(session.model.experiment.layers[0].name)
    layer.free_positions.enabled = layer.intensities.enabled = True
    layer.intensities.lr = 0.05
    pos = np.round(params.positions(0).detach().cpu().numpy()).astype(int)
    h, w = n.shape()
    on_image = (pos[:, 0] >= 0) & (pos[:, 0] < h) & (pos[:, 1] >= 0) & (pos[:, 1] < w)
    inside = np.zeros(len(pos), dtype=bool)
    inside[on_image] = n.focus_mask()[pos[on_image, 0], pos[on_image, 1]]
    assert inside.any() and (~inside).any()
    before = {name: getattr(params.layers[0], name).detach().clone() for name in ("shifts", "intensity", "logit")}
    for _ in range(5):
        session.trainer.step()
    for name, value in before.items():                               # no data outside the focus: nothing moves
        assert torch.equal(getattr(params.layers[0], name).detach()[~inside], value[~inside]), name
    assert not torch.equal(params.layers[0].intensity.detach()[inside], before["intensity"][inside])
    n.apply_focus(False)                                             # without the focus every atom is free again
    session.trainer.step()
    assert not torch.equal(params.layers[0].intensity.detach()[~inside], before["intensity"][~inside])


def test_place_snaps_to_atoms_and_track_follows_them(session):
    n = session.nitrogen
    atoms, _ = session.detection.fitted_atoms()
    n.set_points([atoms[3] + 0.5, [2.0, 3.0]])
    before = len(atoms)
    report = n.place(intensity=7.0)
    assert report == {"marks": 2, "added": 1, "taken": 1}
    after, _ = session.detection.fitted_atoms()
    layer = session.model.params.layers[session.layer_index()]
    assert len(after) == before + 1 and float(layer.intensity[-1]) == pytest.approx(7.0)
    assert np.allclose(n.points[0], atoms[3])
    with np.errstate(all="ignore"):
        session.edit("remove_near", points=[[2.0, 3.0]], radius_px=1.0)
    assert n.track() == 1                                              # the second mark lost its atom


def test_job_trains_and_writes_the_histogram(session, tmp_path):
    model = det.save_detector(str(tmp_path / "models" / "m"), det.UNet(2, 8, 2), {"scale": 6.0})
    atoms, _ = session.detection.fitted_atoms()
    n = session.nitrogen
    n.set_points(atoms[[5, 20]])
    job = NitrogenJob(session, model=model, threshold=0.99, radius_A=1.5, reference=[30, 64, 40, 72],
                      max_steps=4, patience=0, neighbour_A=1.5, margin_A=0.2)
    assert session.model.objective.focus is not None
    first = job.advance()
    assert first["phase"] == "detector" and job.report["marks"]["taken"] == 2
    while not job.done:
        job.advance()
    summary = job.report["summary"]
    assert job.count == 4 and summary["nitrogen"]["count"] == 2 and summary["reference"]["count"] > 0
    assert summary["reference"]["mean"] == pytest.approx(1.0)
    folder = job.report["path"]
    for name in ("nitrogen.csv", "carbon_reference.csv", "carbon_neighbours.csv", "nitrogen_summary.json",
                 "nitrogen_histogram.png"):
        assert os.path.exists(os.path.join(folder, name)), name
    state, arrays = n.state(), n.arrays()
    assert state["summary"] and arrays["nitrogen.int"].shape == (2,) and arrays["marks"].shape == (2, 2)
    with pytest.raises(NitrogenError):
        NitrogenJob(session, model=model, start="weird")


def test_job_trains_only_what_is_chosen(session, tmp_path):
    model = det.save_detector(str(tmp_path / "models" / "m"), det.UNet(2, 8, 2), {"scale": 6.0})
    atoms, _ = session.detection.fitted_atoms()
    session.nitrogen.set_points(atoms[[5, 20]])
    job = NitrogenJob(session, model=model, threshold=0.99, radius_A=1.5, reference=[30, 64, 40, 72],
                      max_steps=4, patience=0, neighbour_A=1.5, margin_A=0.2, export=False,
                      aberrations="none", intensities=False)
    job.advance()
    positions, before = session.detection.fitted_atoms()
    settings = session.model.settings
    assert not settings.aberrations.enabled and not any(settings.aberration_flags.values())
    while not job.done:
        job.advance()
    moved, after = session.detection.fitted_atoms()
    assert np.array_equal(before, after) and not np.array_equal(positions, moved)


def test_predictions_next_to_a_mark_do_not_replace_the_marked_atom(session, tmp_path, monkeypatch):
    from temsim.service.detection import Prediction
    model = det.save_detector(str(tmp_path / "models" / "m"), det.UNet(2, 8, 2), {"scale": 6.0})
    atoms, _ = session.detection.fitted_atoms()
    n = session.nitrogen
    mark = atoms[5] + [0.0, 0.3 / n.pixel_A()]             # snaps to atom 5
    n.set_points(np.array([mark]))
    px = 0.8 / n.pixel_A()                                 # 0.5 .. 1 Å: the insertion would merge
    near, far = atoms[5] + [px, 0.0], atoms[5] + [0.0, 3 * px]

    def predict(self, **kwargs):
        self.prediction = Prediction(np.array([near, far]), np.array([6.0, 6.0]), np.zeros((2, 2)), "test")
        return {"predicted": 2}
    monkeypatch.setattr(type(session.detection), "predict", predict)
    job = NitrogenJob(session, model=model, radius_A=1.5, reference=[30, 64, 40, 72], max_steps=2, patience=0,
                      export=False)
    job.advance()
    assert job.report["protected"] == 1 and len(session.detection.prediction.positions) == 1
    after, _ = session.detection.fitted_atoms()
    assert np.abs(after - atoms[5]).sum(axis=1).min() < 1e-6      # the marked atom is where it was


def test_job_without_insertion_keeps_the_atoms_and_needs_no_detector(session):
    atoms, _ = session.detection.fitted_atoms()
    n = session.nitrogen
    n.set_points(np.array([atoms[5], [2.0, 3.0]]))         # one mark on an atom, one where none is
    session.alt_target = None                              # no second target: only the detector needs it
    job = NitrogenJob(session, radius_A=1.5, reference=[30, 64, 40, 72], max_steps=2, patience=0, export=False,
                      insert=False)
    job.advance()
    after, _ = session.detection.fitted_atoms()
    assert len(after) == len(atoms) + 1 and job.report["marks"] == {"marks": 2, "added": 1, "taken": 1}
    assert job.report["detector"]["inserted"] == 0
    while not job.done:
        job.advance()
    assert job.report["summary"]["nitrogen"]["count"] == 2
