"""ImageJ point selections and the numbers / picture of a nitrogen validation."""

import io
import json
import os
import struct
import zipfile

import numpy as np
import pytest

from temsim.data import nitrogen as results
from temsim.data import roi as rois
from temsim.data.dataset import find_second, find_target


def point_roi(xs, ys, subpixel=True):
    """A multi-point selection as ImageJ writes it."""

    n = len(xs)
    left, top = int(min(xs)), int(min(ys))
    header = bytearray(64)
    header[0:4] = b"Iout"
    struct.pack_into(">h", header, 4, 228)
    header[6] = rois.POINT
    struct.pack_into(">hhhhH", header, 8, top, left, int(max(ys)) + 1, int(max(xs)) + 1, n)
    struct.pack_into(">h", header, 50, rois.SUB_PIXEL if subpixel else 0)
    body = struct.pack(f">{n}h", *[int(x) - left for x in xs]) + struct.pack(f">{n}h", *[int(y) - top for y in ys])
    if subpixel:
        body += struct.pack(f">{n}f", *xs) + struct.pack(f">{n}f", *ys)
    return bytes(header) + body


def test_point_selection_gives_rows_and_columns(tmp_path):
    data = point_roi([10.5, 30.25], [5.0, 40.75])
    assert np.allclose(rois.parse_points(data), [[5.0, 10.5], [40.75, 30.25]])
    assert np.allclose(rois.parse_points(point_roi([10.5, 30.25], [5.0, 40.75], subpixel=False)), [[5, 10], [40, 30]])
    (tmp_path / "marks.roi").write_bytes(data)
    assert rois.find_roi(str(tmp_path)).endswith("marks.roi")
    assert len(rois.read_points(str(tmp_path / "marks.roi"))) == 2
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.roi", data)
        archive.writestr("b.roi", point_roi([1.0], [2.0]))
    (tmp_path / "set.zip").write_bytes(buffer.getvalue())
    assert len(rois.read_points(str(tmp_path / "set.zip"))) == 3
    with pytest.raises(rois.RoiError):
        rois.parse_points(b"nonsense" * 10)


def test_gauss_named_images_are_target_and_second(tmp_path):
    np.save(tmp_path / "GAUSS_scan1.npy", np.ones((4, 4)))
    np.save(tmp_path / "scan1.npy", np.ones((4, 4)))
    assert find_target(str(tmp_path)).endswith("GAUSS_scan1.npy")
    assert find_second(str(tmp_path)).endswith(os.sep + "scan1.npy")
    np.save(tmp_path / "i_target.npy", np.ones((4, 4)))
    assert find_second(str(tmp_path)).endswith("i_target.npy")


def _result(rng):
    def part(n, mean):
        return {"positions": rng.uniform(0, 50, (n, 2)), "intensity": rng.normal(mean, 0.2, n)}
    nitrogen = part(20, 6.5)
    nitrogen.update(marked=nitrogen["positions"] + 0.5, moved_A=np.full(20, 0.1))
    return {"nitrogen": nitrogen, "reference": part(50, 5.0), "neighbours": part(80, 4.9), "lost": 1,
            "reference_rect": [0, 10, 0, 10], "settings": {"radius_A": 5.0}}


def test_ratios_tables_and_histogram(tmp_path):
    result = _result(np.random.default_rng(0))
    summary = results.summarise(result)
    assert summary["reference"]["mean"] == pytest.approx(1.0)
    assert summary["nitrogen"]["mean"] == pytest.approx(6.5 / 5.0, abs=0.05) and summary["lost"] == 1
    assert summary["expected"]["N"] == pytest.approx((7 / 6) ** 1.7)
    paths = results.write_tables(str(tmp_path), result, summary)
    lines = open(paths["nitrogen"]).read().splitlines()
    assert lines[0].startswith("row_px,col_px,intensity,ratio_to_carbon,marked_row_px") and len(lines) == 21
    assert json.load(open(paths["summary"]))["reference_rect"] == [0, 10, 0, 10]
    png = results.save_png(str(tmp_path / "h.png"), result, summary)
    assert os.path.getsize(png) > 1000
    from matplotlib.figure import Figure
    figure = Figure()
    results.draw(figure, result, summary)
    assert [ax.get_ylabel() for ax in figure.axes] == ["Dichte", "Anzahl"]
    with pytest.raises(ValueError):
        results.summarise({**result, "reference": {"positions": np.zeros((0, 2)), "intensity": np.zeros(0)}})
