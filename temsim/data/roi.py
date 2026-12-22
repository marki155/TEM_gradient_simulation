"""Part III, Section 2.1: point selections of ImageJ (``.roi``).

ImageJ stores a multi-point selection in a small binary file (big endian): the
magic ``Iout``, a version, the type (10 = points), the bounding box and the number
of points, then the integer coordinates relative to the box and, if the option
``SUB_PIXEL_RESOLUTION`` (128) is set, the same coordinates as 32-bit floats.  The
points are returned as ``(row, col)`` pixel positions, the convention of the rest of
the program (``x`` is the column, ``y`` the row); hand-set points are about a
pixel off anyway and are refined by the optimisation.

A ``.zip`` of several selections (the ROI manager) is read entry by entry.
"""

from __future__ import annotations

import os
import struct
import zipfile
from typing import List

import numpy as np

POINT = 10
SUB_PIXEL = 128


class RoiError(ValueError):
    pass


def parse_points(data: bytes) -> np.ndarray:
    """``(n, 2)`` row, column of a point selection; other selections give their polygon vertices."""

    if len(data) < 64 or data[:4] != b"Iout":
        raise RoiError("no ImageJ selection (magic 'Iout' missing)")
    kind = data[6]
    top, left, _bottom, _right, n = struct.unpack(">hhhhH", data[8:18])
    options = struct.unpack(">h", data[50:52])[0]
    if n == 0:
        return np.zeros((0, 2))
    if options & SUB_PIXEL and kind in (0, 1, 2, 3, 4, 7, 8, 10):
        o = 64 + 4 * n
        if len(data) < o + 8 * n:
            raise RoiError("selection file is cut off")
        x = np.array(struct.unpack(f">{n}f", data[o:o + 4 * n]), dtype=float)
        y = np.array(struct.unpack(f">{n}f", data[o + 4 * n:o + 8 * n]), dtype=float)
    else:
        if len(data) < 64 + 4 * n:
            raise RoiError("selection file is cut off")
        x = np.array(struct.unpack(f">{n}h", data[64:64 + 2 * n]), dtype=float) + left
        y = np.array(struct.unpack(f">{n}h", data[64 + 2 * n:64 + 4 * n]), dtype=float) + top
    return np.column_stack([y, x])


def read_points(path: str) -> np.ndarray:
    """The points of a ``.roi`` file (or of all selections of a ROI-manager ``.zip``)."""

    if path.lower().endswith(".zip"):
        found: List[np.ndarray] = []
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.lower().endswith(".roi"):
                    found.append(parse_points(archive.read(name)))
        return np.concatenate(found) if found else np.zeros((0, 2))
    with open(path, "rb") as f:
        return parse_points(f.read())


def find_roi(folder: str) -> str:
    """The selection file of a data folder (``*.roi``, else a ROI-manager ``*.zip``), or ``""``."""

    if not os.path.isdir(folder):
        return ""
    names = sorted(os.listdir(folder))
    for ending in (".roi", ".zip"):
        hits = [n for n in names if n.lower().endswith(ending) and not n.startswith(".")]
        if hits:
            return os.path.join(folder, hits[0])
    return ""


def build_points(points: np.ndarray) -> bytes:
    """A multi-point selection with sub-pixel coordinates, as ImageJ writes it (``points``: row, column)."""

    points = np.asarray(points, dtype=float).reshape(-1, 2)
    ys, xs = points[:, 0], points[:, 1]
    n = len(points)
    left, top = (int(xs.min()), int(ys.min())) if n else (0, 0)
    right, bottom = (int(xs.max()) + 1, int(ys.max()) + 1) if n else (0, 0)
    header = bytearray(64)
    header[0:4] = b"Iout"
    struct.pack_into(">h", header, 4, 228)
    header[6] = POINT
    struct.pack_into(">hhhhH", header, 8, top, left, bottom, right, n)
    struct.pack_into(">h", header, 50, SUB_PIXEL)
    body = struct.pack(f">{n}h", *[int(x) - left for x in xs]) + struct.pack(f">{n}h", *[int(y) - top for y in ys])
    body += struct.pack(f">{n}f", *xs) + struct.pack(f">{n}f", *ys)
    return bytes(header) + body


def write_points(path: str, points: np.ndarray) -> str:
    with open(path, "wb") as f:
        f.write(build_points(points))
    return path
