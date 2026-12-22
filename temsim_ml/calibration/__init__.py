r"""Part V, Section 15: an independent reference image with known dopants (abTEM).

The nitrogen validation (Part IV, Section 3.5) gives the intensity of a marked atom
relative to carbon.  What ratio a nitrogen or an oxygen atom *should* give is taken
here from an independent simulation: a multislice calculation of abTEM (frozen
phonons, PRISM) of graphene with four kinds of defects,

* **graphitic N / O** -- the atom replaces a carbon atom of the lattice (three neighbours);
* **pyridinic N / O** -- a carbon atom is missing and one of its three neighbours is
  the dopant (two neighbours, at the edge of the vacancy).

The image is written like a measurement (noisy raw image, Gauss-filtered target,
the dopants as an ImageJ point selection), reconstructed by the nitrogen validation
and compared with the truth.  That is

1. a **test**: are the dopants found where they are, and are the four kinds told apart;
2. a **calibration**: the ratio :math:`I/\langle I\rangle_{\rm C}` that the fit
   returns for a true N or O, per kind of defect.

The positions are those of the ideal lattice (the defects are not relaxed).

Three steps, each a command (the first needs abTEM, the others the core)::

    ~/.venvs/abtem/bin/python -m temsim_ml.calibration simulate FOLDER
    python -m temsim_ml.calibration reconstruct FOLDER [--device cuda]
    python -m temsim_ml.calibration evaluate FOLDER

:mod:`structure` needs only numpy, :mod:`simulate` abTEM and ASE (no torch),
:mod:`evaluate` numpy and matplotlib.
"""
