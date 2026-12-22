r"""The reference image: STEM annular dark field of the specimen with abTEM.

* potential of independent atoms, sampled at ``sampling_A`` (0.05 Å: the detector
  reaches 200 mrad, i.e. :math:`4.8\ \text{Å}^{-1}` at 80 kV, below the anti-aliasing
  limit :math:`\tfrac23 \cdot 1/(2 \cdot 0.05\ \text{Å})`);
* thermal motion as frozen phonons (``configs`` snapshots, r.m.s. displacement ``u_A``
  per direction);
* PRISM (the scattering matrix, ``interpolation`` 2: probe window half of the sheet; 0: every probe by a
  multislice run of its own).  abTEM 1.0.6 gives wrong images for an interpolation above 2 (no correlation
  with the plain probe scan), so these are refused; with 2 the image agrees within 0.4 % on a 40 Å sheet.
  The time grows with the sixth power of the edge: 40 Å takes about 3 min per snapshot, 76 Å over an hour;
* a periodic scan with a step of 0.3 Å (``scan`` positions per edge; the Nyquist step of
  the probe is :math:`\lambda / 4\alpha = 0.42` Å), Fourier-interpolated to ``pixels``;
* the source as a Gaussian of r.m.s. ``source_A`` (the convention of
  :func:`temsim.physics.imaging.probe_intensity`).

The files of the folder are those of a measurement (``NAME`` = ``abtem``):

* ``NAME.tif`` -- the raw image: a constant background (the filtered signal has the standard
  deviation ``contrast`` times the mean) and Poisson noise ``noise_ratio`` times the filtered
  signal.  The defaults 0.126 and 3.9 are those of the measurement the tool was made for
  (about 4 electrons per pixel; from the skewness of its noise);
* ``GAUSS_NAME.tif`` -- the same, Gauss-filtered (``gauss_px``): the target of the fit;
* ``GAUSS_NAME.roi`` -- the dopants as an ImageJ point selection (``jitter_A``: displaced
  at random like marks set by hand);
* ``init.json`` -- pixel size, voltage, mode;
* ``truth/`` -- ``ideal.tif`` (no noise), ``truth.csv`` (the dopants: kind, element,
  position), ``atoms.csv`` (all atoms), ``simulation.json`` (the parameters).
"""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import time
from typing import Any, Dict

import numpy as np

from . import structure as st

NAME = "abtem"
TRUTH_DIR = "truth"


@dataclasses.dataclass
class Settings:
    size_A: float = 77.2
    pixels: int = 1024
    per_kind: int = 8
    spacing_A: float = 12.0
    reference_A: float = 22.0
    margin_A: float = 8.0
    clearance_A: float = 6.0
    voltage_kV: float = 80.0
    convergence_mrad: float = 24.81
    detector_mrad: tuple = (60.0, 200.0)
    source_A: float = 0.3
    u_A: float = 0.06
    configs: int = 4
    sampling_A: float = 0.05
    scan: int = 0                    # 0: a step of about 0.3 Å
    interpolation: int = 2
    parametrization: str = "lobato"
    noise_ratio: float = 3.9
    contrast: float = 0.126
    gauss_px: float = 4.0
    jitter_A: float = 0.3
    seed: int = 0


def fourier_resize(image: np.ndarray, pixels: int, blur_A: float = 0.0, size_A: float = 1.0) -> np.ndarray:
    """A periodic image on ``pixels`` x ``pixels`` points (zero padding of its spectrum), optionally convolved
    with a Gaussian of r.m.s. ``blur_A``."""

    n = image.shape[0]
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    if blur_A > 0:
        k = np.fft.fftshift(np.fft.fftfreq(n, d=size_A / n))
        spectrum = spectrum * np.exp(-2 * np.pi ** 2 * blur_A ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    if pixels != n:
        if pixels < n:
            raise ValueError("fourier_resize only enlarges")
        pad = (pixels - n) // 2
        if n % 2 == 0:                                    # the Nyquist row belongs to both signs
            spectrum[0, :] *= 0.5
            spectrum[:, 0] *= 0.5
            spectrum = np.pad(spectrum, ((0, 1), (0, 1)))
            spectrum[-1, :] = spectrum[0, :]
            spectrum[:, -1] = spectrum[:, 0]
            spectrum = np.pad(spectrum, ((pad, pixels - n - pad - 1), (pad, pixels - n - pad - 1)))
        else:
            spectrum = np.pad(spectrum, ((pad, pixels - n - pad), (pad, pixels - n - pad)))
    out = np.fft.ifft2(np.fft.ifftshift(spectrum)).real * (pixels / n) ** 2
    return out


def scan_points(size_A: float, step_A: float = 0.3) -> int:
    """Probe positions per edge for a step of at most ``step_A`` (even)."""

    return 2 * int(np.ceil(size_A / step_A / 2))


def scan_image(specimen: st.Specimen, o: Settings, log=print) -> np.ndarray:
    """The annular dark field signal (fraction of the beam) on the scan positions, axes (x, y)."""

    import abtem
    from ase import Atoms

    if o.interpolation not in (0, 1, 2):
        raise ValueError("interpolation must be 0, 1 or 2 (abTEM 1.0.6 is wrong above 2)")
    steps = int(o.scan) or scan_points(specimen.size_A)
    thickness = 4.0
    xyz = np.column_stack([specimen.positions, np.full(len(specimen.positions), thickness / 2)])
    atoms = Atoms(symbols=specimen.symbols, positions=xyz, cell=[specimen.size_A, specimen.size_A, thickness],
                  pbc=True)
    abtem.config.set({"device": "cpu"})
    source = atoms
    if o.configs > 0 and o.u_A > 0:
        source = abtem.FrozenPhonons(atoms, num_configs=int(o.configs), sigmas=float(o.u_A), seed=int(o.seed))
    potential = abtem.Potential(source, sampling=float(o.sampling_A), slice_thickness=2.0,
                                parametrization=o.parametrization)
    log(f"Potential {potential.gpts} Punkte, {potential.num_slices} Schichten, "
        f"{max(int(o.configs), 1)} Konfiguration(en)")
    detector = abtem.AnnularDetector(inner=float(o.detector_mrad[0]), outer=float(o.detector_mrad[1]))
    scan = abtem.GridScan(start=(0, 0), end=(1, 1), fractional=True, gpts=(steps, steps),
                          endpoint=False, potential=potential)
    if o.interpolation > 0:
        waves = abtem.SMatrix(potential=potential, energy=o.voltage_kV * 1e3,
                              semiangle_cutoff=float(o.convergence_mrad), interpolation=int(o.interpolation))
        measurement = waves.scan(scan=scan, detectors=detector)
    else:
        probe = abtem.Probe(energy=o.voltage_kV * 1e3, semiangle_cutoff=float(o.convergence_mrad))
        probe.grid.match(potential)
        measurement = probe.scan(potential, scan=scan, detectors=detector)
    array = np.asarray(measurement.compute(progress_bar=False).array, dtype=np.float64)
    while array.ndim > 2:                                 # an ensemble axis that was not reduced
        array = array.mean(axis=0)
    return array


def add_noise(ideal: np.ndarray, noise_ratio: float, gauss_px: float, seed: int = 0, contrast: float = 0.0):
    """Counts with Poisson noise; returns the counts, the counts per unit of ``ideal`` and the background.

    ``contrast`` > 0 adds a constant background so that the standard deviation of the filtered signal is this
    fraction of the mean (a measurement has much more background than a single sheet in vacuum).  The dose is
    then chosen such that the noise is ``noise_ratio`` times the filtered signal:
    :math:`\\sqrt{N} / (c N) =` ratio for the mean count :math:`N` and the contrast :math:`c`.
    """

    from scipy import ndimage
    if noise_ratio <= 0:
        return ideal.astype(np.float32), 1.0, 0.0
    smooth = ndimage.gaussian_filter(ideal, gauss_px, mode="wrap")
    background = max(0.0, float(smooth.std()) / contrast - float(ideal.mean())) if contrast > 0 else 0.0
    mean = float(ideal.mean()) + background
    mean_counts = 1.0 / (noise_ratio * float(smooth.std()) / mean) ** 2
    scale = mean_counts / mean
    counts = np.random.default_rng(seed).poisson((np.clip(ideal, 0, None) + background) * scale)
    return counts.astype(np.float32), float(scale), float(background)


def write_dataset(folder: str, specimen: st.Specimen, ideal: np.ndarray, o: Settings,
                  extra: Dict[str, Any] = None) -> Dict[str, str]:
    """``ideal``: (row, col) = (y, x), ``o.pixels`` squared."""

    import tifffile
    from scipy import ndimage

    from temsim.data.roi import write_points

    os.makedirs(os.path.join(folder, TRUTH_DIR), exist_ok=True)
    pixel_A = specimen.size_A / o.pixels
    raw, scale, background = add_noise(ideal, o.noise_ratio, o.gauss_px, o.seed, o.contrast)
    target = ndimage.gaussian_filter(raw.astype(np.float64), o.gauss_px, mode="wrap").astype(np.float32)
    paths = {"raw": os.path.join(folder, f"{NAME}.tif"), "target": os.path.join(folder, f"GAUSS_{NAME}.tif"),
             "roi": os.path.join(folder, f"GAUSS_{NAME}.roi"), "init": os.path.join(folder, "init.json"),
             "ideal": os.path.join(folder, TRUTH_DIR, "ideal.tif"),
             "truth": os.path.join(folder, TRUTH_DIR, "truth.csv"),
             "atoms": os.path.join(folder, TRUTH_DIR, "atoms.csv"),
             "settings": os.path.join(folder, TRUTH_DIR, "simulation.json")}
    tifffile.imwrite(paths["raw"], raw)
    tifffile.imwrite(paths["target"], target)
    tifffile.imwrite(paths["ideal"], ideal.astype(np.float32))
    marked = st.marks(specimen, pixel_A, o.jitter_A, o.seed)
    write_points(paths["roi"], marked)
    with open(paths["init"], "w", encoding="utf-8") as f:
        json.dump({"pixel_size_nm": pixel_A / 10.0, "voltage_kV": o.voltage_kV, "imaging": {"mode": "stem_haadf"}}, f)
    with open(paths["truth"], "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kind", "element", "row_px", "col_px", "x_A", "y_A", "marked_row_px", "marked_col_px"])
        for d, m in zip(specimen.dopants, marked):
            writer.writerow([d["kind"], d["element"], f"{d['y_A'] / pixel_A:.4f}", f"{d['x_A'] / pixel_A:.4f}",
                             f"{d['x_A']:.4f}", f"{d['y_A']:.4f}", f"{m[0]:.4f}", f"{m[1]:.4f}"])
    with open(paths["atoms"], "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["element", "row_px", "col_px", "x_A", "y_A"])
        for symbol, (x, y) in zip(specimen.symbols, specimen.positions):
            writer.writerow([symbol, f"{y / pixel_A:.4f}", f"{x / pixel_A:.4f}", f"{x:.4f}", f"{y:.4f}"])
    with open(paths["settings"], "w", encoding="utf-8") as f:
        json.dump({**dataclasses.asdict(o), "size_A": specimen.size_A, "pixel_A": pixel_A,
                   "strain": list(specimen.strain), "atoms": len(specimen.symbols),
                   "dopants": len(specimen.dopants), "counts_per_unit": scale, "background": background,
                   "mean_counts": float(raw.mean()), **(extra or {})}, f, indent=1)
    return paths


def run(folder: str, o: Settings = None, log=print) -> Dict[str, str]:
    o = o or Settings()
    started = time.time()
    specimen = st.build(o.size_A, o.per_kind, o.spacing_A, margin_A=o.margin_A, reference_A=o.reference_A,
                        clearance_A=o.clearance_A, seed=o.seed)
    log(f"Graphen {specimen.size_A:.2f} Å, {len(specimen.symbols)} Atome, {len(specimen.dopants)} Dotieratome, "
        f"Dehnung {specimen.strain[0]:+.2%} / {specimen.strain[1]:+.2%}")
    coarse = scan_image(specimen, o, log)
    ideal = fourier_resize(coarse, o.pixels, o.source_A, specimen.size_A).T      # (x, y) -> (row = y, col = x)
    seconds = time.time() - started
    paths = write_dataset(folder, specimen, ideal, o, {"seconds": round(seconds, 1)})
    from . import picture
    paths["lattice"], paths["images"] = picture.lattice(folder), picture.images(folder)
    log(f"fertig nach {seconds / 60:.1f} min: {folder}")
    return paths


def renoise(folder: str, log=print, **changes) -> Dict[str, str]:
    """Write the files of the data set again from ``truth/ideal.tif`` with other noise settings
    (``noise_ratio``, ``contrast``, ``gauss_px``, ``jitter_A``, ``seed``); the abTEM image is kept."""

    import tifffile
    allowed = {"noise_ratio", "contrast", "gauss_px", "jitter_A", "seed"}
    unknown = sorted(set(changes) - allowed)
    if unknown:
        raise ValueError(f"only {sorted(allowed)} can change, not {unknown}")
    with open(os.path.join(folder, TRUTH_DIR, "simulation.json"), encoding="utf-8") as f:
        saved = json.load(f)
    names = {f.name for f in dataclasses.fields(Settings)}
    values = {k: v for k, v in saved.items() if k in names}
    structure_seed = int(values["seed"])
    values["detector_mrad"] = tuple(values["detector_mrad"])
    o = Settings(**{**values, **changes})
    specimen = st.build(o.size_A, o.per_kind, o.spacing_A, margin_A=o.margin_A, reference_A=o.reference_A,
                        clearance_A=o.clearance_A, seed=int(saved.get("structure_seed", structure_seed)))
    ideal = tifffile.imread(os.path.join(folder, TRUTH_DIR, "ideal.tif")).astype(np.float64)
    extra = {"seconds": saved.get("seconds"), "structure_seed": int(saved.get("structure_seed", structure_seed))}
    paths = write_dataset(folder, specimen, ideal, o, extra)
    from . import picture
    paths["lattice"], paths["images"] = picture.lattice(folder), picture.images(folder)
    log(f"neu geschrieben: {folder}")
    return paths
