r"""The specimen: a periodic sheet of graphene with dopants at known places.

The orthogonal cell of graphene (:math:`a = 2.46` Å, bond :math:`d = a/\sqrt3`) is
:math:`a \times 3d` with four atoms.  :math:`n_x \times n_y` cells closest to the
wanted size are strained by a fraction of a percent to a *square* sheet, so that the
image is periodic and has square pixels.

The defect sites lie on a square grid (``spacing_A``), away from the border
(``margin_A``); one corner stays free of defects (``reference_A``) -- the carbon
reference of the validation.  The kinds are dealt out evenly in random order.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

LATTICE_A = 2.46
KINDS = ("graphitic_N", "graphitic_O", "pyridinic_N", "pyridinic_O")
LABELS = {"graphitic_N": "graphitisches N", "graphitic_O": "graphitisches O",
          "pyridinic_N": "pyridinisches N", "pyridinic_O": "pyridinisches O"}


@dataclasses.dataclass
class Specimen:
    size_A: float                    # edge of the square sheet
    positions: np.ndarray            # (n, 2) x, y [Å]
    symbols: List[str]
    dopants: List[Dict[str, Any]]    # kind, element, x_A, y_A, (vacancy_x_A, vacancy_y_A)
    strain: Tuple[float, float]      # relative change of the lattice along x, y
    reference_A: float               # the corner [0, reference_A]^2 has no defect

    def count(self, symbol: str) -> int:
        return sum(1 for s in self.symbols if s == symbol)


def sheet(size_A: float) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Positions of a square periodic sheet close to ``size_A`` and its strain."""

    bond = LATTICE_A / np.sqrt(3.0)
    nx, ny = max(1, round(size_A / LATTICE_A)), max(1, round(size_A / (3 * bond)))
    lx, ly = nx * LATTICE_A, ny * 3 * bond
    size = 0.5 * (lx + ly)
    basis = np.array([[0.0, 0.0], [0.0, bond], [LATTICE_A / 2, 1.5 * bond], [LATTICE_A / 2, 2.5 * bond]])
    cells = np.array([[i * LATTICE_A, j * 3 * bond] for i in range(nx) for j in range(ny)])
    positions = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 2)
    positions = positions * np.array([size / lx, size / ly])
    return positions, float(size), (float(size / lx - 1), float(size / ly - 1))


def _periodic_distance(positions: np.ndarray, point: Sequence[float], size: float) -> np.ndarray:
    delta = np.abs(positions - np.asarray(point, dtype=float))
    delta = np.minimum(delta, size - delta)
    return np.hypot(delta[:, 0], delta[:, 1])


def sites(size_A: float, spacing_A: float, margin_A: float, reference_A: float, clearance_A: float) -> np.ndarray:
    """Grid points for the defects, outside the reference corner (plus ``clearance_A``)."""

    span = size_A - 2 * margin_A
    if span < 0:
        return np.zeros((0, 2))
    n = int(span // spacing_A) + 1
    offset = margin_A + 0.5 * (span - (n - 1) * spacing_A)
    grid = offset + spacing_A * np.arange(n)
    points = np.array([[x, y] for x in grid for y in grid])
    limit = reference_A + clearance_A
    return points[~((points[:, 0] < limit) & (points[:, 1] < limit))]


def build(size_A: float = 77.2, per_kind: int = 8, spacing_A: float = 12.0, margin_A: float = 8.0,
          reference_A: float = 22.0, clearance_A: float = 6.0, kinds: Sequence[str] = KINDS,
          seed: int = 0) -> Specimen:
    """Graphene with ``per_kind`` defects of every kind (fewer if the sheet has no room)."""

    unknown = sorted(set(kinds) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown kinds {unknown}")
    rng = np.random.default_rng(seed)
    positions, size, strain = sheet(size_A)
    symbols = ["C"] * len(positions)
    places = sites(size, spacing_A, margin_A, reference_A, clearance_A)
    wanted = per_kind * len(kinds)
    if len(places) > wanted:
        places = places[np.sort(rng.choice(len(places), wanted, replace=False))]
    order = np.array([kinds[k % len(kinds)] for k in range(len(places))])
    rng.shuffle(order)
    bond = LATTICE_A / np.sqrt(3.0)
    removed: List[int] = []
    dopants: List[Dict[str, Any]] = []
    for place, kind in zip(places, order):
        centre = int(np.argmin(_periodic_distance(positions, place, size)))
        element = kind[-1]
        entry: Dict[str, Any] = {"kind": str(kind), "element": element}
        if kind.startswith("graphitic"):
            atom = centre
        else:
            distance = _periodic_distance(positions, positions[centre], size)
            neighbours = np.flatnonzero((distance > 0.5 * bond) & (distance < 1.2 * bond))
            atom = int(rng.choice(neighbours))
            removed.append(centre)
            entry["vacancy_x_A"], entry["vacancy_y_A"] = (float(v) for v in positions[centre])
        symbols[atom] = element
        entry["x_A"], entry["y_A"] = (float(v) for v in positions[atom])
        dopants.append(entry)
    keep = np.ones(len(positions), dtype=bool)
    keep[removed] = False
    return Specimen(size_A=size, positions=positions[keep], symbols=[s for s, k in zip(symbols, keep) if k],
                    dopants=dopants, strain=strain, reference_A=float(reference_A))


def marks(specimen: Specimen, pixel_A: float, jitter_A: float = 0.0, seed: int = 0) -> np.ndarray:
    """The dopants as ``(row, col)`` pixel positions (``x`` is the column), optionally displaced at random
    like marks set by hand."""

    points = np.array([[d["y_A"], d["x_A"]] for d in specimen.dopants], dtype=float).reshape(-1, 2) / pixel_A
    if jitter_A > 0 and len(points):
        points = points + np.random.default_rng(seed).normal(0.0, jitter_A / pixel_A, points.shape)
    return points
