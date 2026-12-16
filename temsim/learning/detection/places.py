"""Part II, Section 8.3: where trained detectors live outside any run.

* the **global** directory ``~/data/models`` (override with ``TEMSIM_MODELS``): always available;
* a **local** staging directory ``~/data/models_local`` for models freshly trained on one run.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

from .training import is_detector, read_meta

GLOBAL_MODELS = os.path.expanduser(os.environ.get("TEMSIM_MODELS") or "~/data/models")
LOCAL_MODELS = os.path.expanduser("~/data/models_local")


def list_models(directory: str = GLOBAL_MODELS) -> List[Dict[str, Any]]:
    """The detectors in ``directory``, newest first: ``{name, path, meta}``."""

    if not os.path.isdir(directory):
        return []
    found = []
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if is_detector(path):
            found.append({"name": name, "path": path, "meta": read_meta(path)})
    found.sort(key=lambda m: m["meta"].get("created", ""), reverse=True)
    return found


def resolve_model(name: str = "", directory: str = GLOBAL_MODELS) -> str:
    """The path of a detector: ``""`` the newest in ``directory``, a bare name one in it, a path itself."""

    if not name:
        found = list_models(directory)
        if not found:
            raise FileNotFoundError(f"no detector in {directory}")
        return found[0]["path"]
    path = os.path.expanduser(name) if (os.path.isabs(name) or os.sep in name) else os.path.join(directory, name)
    if not is_detector(path):
        raise FileNotFoundError(f"no detector in {path}")
    return path
