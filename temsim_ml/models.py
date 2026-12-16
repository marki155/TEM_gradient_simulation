r"""Part V, Section 13: where trained detectors live.

Two places, both outside any single run:

* the **global** directory ``~/data/models`` (override with ``TEMSIM_MODELS``) --
  models here are always available, in every run and workspace;
* a **local** staging directory ``~/data/models_local`` -- a model freshly
  trained on one run lands here and is only copied to the global directory once
  it has proven itself ("Als global setzen").

A model is a directory with ``detector.pt`` and ``meta.json`` (Part II,
Section 8.3).
"""

from __future__ import annotations

import os
import shutil

from temsim.learning import detection as det

GLOBAL_MODELS, LOCAL_MODELS, list_models = det.GLOBAL_MODELS, det.LOCAL_MODELS, det.list_models


def promote(path: str, name: str = "", target_dir: str = GLOBAL_MODELS) -> str:
    """Copy the model directory ``path`` into ``target_dir`` (default: global); returns the new path."""

    if not det.is_detector(path):
        raise ValueError(f"no detector in {path}")
    os.makedirs(target_dir, exist_ok=True)
    destination = os.path.join(target_dir, name or os.path.basename(path.rstrip("/")))
    if os.path.abspath(destination) == os.path.abspath(path):
        return destination
    if os.path.exists(destination):
        shutil.rmtree(destination)
    shutil.copytree(path, destination)
    return destination
