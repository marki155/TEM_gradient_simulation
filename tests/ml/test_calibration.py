"""The abTEM reference: the specimen, the files of the data set, the comparison with the truth (abTEM itself
is not needed here; the image is replaced by a made-up one)."""

import csv
import json
import os

import numpy as np
import pytest

from temsim.data import roi as rois
from temsim_ml.calibration import evaluate as ev
from temsim_ml.calibration import simulate as sim
from temsim_ml.calibration import structure as st


def test_specimen_has_the_four_kinds_of_defects():
    s = st.build(size_A=77.2, per_kind=8, seed=3)
    assert s.size_A == pytest.approx(76.48, abs=0.01) and max(abs(v) for v in s.strain) < 0.004
    assert sorted(set(d["kind"] for d in s.dopants)) == sorted(st.KINDS)
    assert all(sum(1 for d in s.dopants if d["kind"] == k) == 8 for k in st.KINDS)
    assert s.count("N") == 16 and s.count("O") == 16 and len(s.symbols) == 31 * 18 * 4 - 16
    bond = st.LATTICE_A / np.sqrt(3)
    for d in s.dopants:
        distance = st._periodic_distance(s.positions, (d["x_A"], d["y_A"]), s.size_A)
        neighbours = int(((distance > 0.1) & (distance < 1.2 * bond)).sum())
        assert neighbours == (3 if d["kind"].startswith("graphitic") else 2)
        if "vacancy_x_A" in d:
            gap = st._periodic_distance(s.positions, (d["vacancy_x_A"], d["vacancy_y_A"]), s.size_A)
            assert gap.min() > 0.9 * bond
        assert not (d["x_A"] < s.reference_A + 3 and d["y_A"] < s.reference_A + 3)
    marks = st.marks(s, 0.0747)
    assert marks.shape == (32, 2) and marks[0, 1] == pytest.approx(s.dopants[0]["x_A"] / 0.0747)
    assert not np.allclose(st.marks(s, 0.0747, jitter_A=0.3), marks)
    with pytest.raises(ValueError):
        st.build(kinds=("pyrrolic_N",))


def test_resize_noise_and_roi():
    image = np.random.default_rng(0).normal(size=(16, 16))
    big = sim.fourier_resize(image, 64)
    assert np.allclose(big[::4, ::4], image) and big.mean() == pytest.approx(image.mean())
    assert sim.fourier_resize(image, 16, blur_A=0.5, size_A=4.0).std() < image.std()
    row, col = np.mgrid[0:128, 0:128]
    ideal = 1.0 + 0.5 * np.cos(2 * np.pi * row / 32) * np.cos(2 * np.pi * col / 32)
    from scipy import ndimage
    for contrast in (0.0, 0.1):
        counts, scale, background = sim.add_noise(ideal, 3.9, 4.0, contrast=contrast)
        signal = ndimage.gaussian_filter(ideal * scale, 4.0, mode="wrap").std()
        assert (counts - (ideal + background) * scale).std() / signal == pytest.approx(3.9, rel=0.1)
        if contrast:
            assert background > 0 and signal / counts.mean() == pytest.approx(contrast, rel=0.05)
    points = np.array([[5.25, 10.5], [40.75, 30.0]])
    assert np.allclose(rois.parse_points(rois.build_points(points)), points)


def _fake_result(folder, specimen, pixel_A, ratios):
    """What a reconstruction leaves: the tables of the nitrogen validation and the atoms of the model."""

    where = os.path.join(folder, ev.OUTPUT_DIR, os.path.basename(folder))
    os.makedirs(os.path.join(where, "nitrogen"))
    with open(os.path.join(where, "nitrogen", "nitrogen.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_px", "col_px", "intensity", "ratio_to_carbon"])
        for d in specimen.dopants:
            ratio = ratios[d["element"]] + (0.05 if d["kind"].startswith("graphitic") else -0.05)
            writer.writerow([d["y_A"] / pixel_A + 1.0, d["x_A"] / pixel_A, 4 * ratio, ratio])
    for name in ("carbon_reference.csv", "carbon_neighbours.csv"):
        with open(os.path.join(where, "nitrogen", name), "w", newline="") as f:
            csv.writer(f).writerows([["row_px", "col_px", "intensity", "ratio_to_carbon"], [1, 1, 4, 1.0]])
    part = {"count": 1, "mean": 1.0, "median": 1.0, "std": 0.0}
    with open(os.path.join(where, "nitrogen", "nitrogen_summary.json"), "w") as f:
        json.dump({"reference": part, "neighbours": part, "carbon_mean": 4.0, "settings": {"radius_A": 5.0}}, f)
    with open(os.path.join(where, "atoms.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_px", "col_px", "intensity", "layer"])
        for x, y in specimen.positions[1:]:                # one atom of the truth is missing ...
            writer.writerow([y / pixel_A, x / pixel_A, 4, 0])
        d = next(d for d in specimen.dopants if "vacancy_x_A" in d)
        writer.writerow([d["vacancy_y_A"] / pixel_A, d["vacancy_x_A"] / pixel_A, 4, 0])   # ... one fills a vacancy
    return where


def test_dataset_files_and_evaluation(tmp_path):
    o = sim.Settings(size_A=40.0, pixels=128, per_kind=1, spacing_A=10.0, reference_A=8.0, jitter_A=0.2)
    specimen = st.build(o.size_A, o.per_kind, o.spacing_A, reference_A=o.reference_A)
    folder = str(tmp_path / "ref")
    ideal = 1.0 + 0.1 * np.random.default_rng(1).random((o.pixels, o.pixels))
    paths = sim.write_dataset(folder, specimen, ideal, o)
    pixel_A = specimen.size_A / o.pixels
    assert all(os.path.exists(p) for p in paths.values())
    marked = rois.read_points(paths["roi"])
    assert marked.shape == (4, 2)
    assert json.load(open(paths["init"]))["pixel_size_nm"] == pytest.approx(pixel_A / 10)
    from temsim_ml.batch import job as jobs
    entry = jobs.folder_input(folder)                     # the folder reads like a measurement
    assert entry["target"].endswith("GAUSS_abtem.tif") and entry["i_target"].endswith(os.sep + "abtem.tif")
    assert entry["roi"].endswith(".roi") and entry["init"]

    before = rois.read_points(paths["roi"])
    again = sim.renoise(folder, noise_ratio=1.0, jitter_A=0.5, log=lambda *a: None)
    assert json.load(open(paths["settings"]))["noise_ratio"] == 1.0
    assert not np.allclose(rois.read_points(again["roi"]), before) and os.path.exists(again["lattice"])
    with pytest.raises(ValueError):
        sim.renoise(folder, size_A=10.0)

    where = _fake_result(folder, specimen, pixel_A, {"N": 1.4, "O": 1.8})
    report = ev.evaluate(folder)
    test, cal = report["test"], report["calibration"]
    assert test["dopants_found"] == 4 and test["position_error_A"]["mean"] == pytest.approx(pixel_A, rel=1e-3)
    assert test["mark_error_A"]["mean"] > 0
    assert test["atoms_extra"] == 1 and test["atoms_found"] <= test["atoms_in_discs"]
    assert test["N_from_O"]["wrong"] == 0 and 1.45 < test["N_from_O"]["threshold"] < 1.75
    assert cal["kinds"]["graphitic_N"]["ratio"]["mean"] == pytest.approx(1.45)
    assert cal["kinds"]["pyridinic_O"]["ratio"]["mean"] == pytest.approx(1.75)
    assert cal["elements"]["N"]["count"] == 2 and 1.2 < cal["model_ratio"]["N"] < cal["model_ratio"]["O"] < 2.0
    for name in ("calibration.json", "calibration.png", "calibration.txt"):
        assert os.path.exists(os.path.join(where, name)), name
    assert "KALIBRIERUNG" in ev.text(report)
