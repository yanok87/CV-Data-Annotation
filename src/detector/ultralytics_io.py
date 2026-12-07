"""Shared Ultralytics predict settings that avoid littering runs/detect/predict*."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from detector.paths import PROJECT_ROOT

# Single reused dir; Ultralytics still mkdir's a save_dir even with save=False.
_SCRATCH = PROJECT_ROOT / "runs" / ".ultralytics_scratch"


def predict_opts(**extra: Any) -> dict[str, Any]:
    """Default kwargs for inference-only predict() calls."""
    opts: dict[str, Any] = {
        "save": False,
        "verbose": False,
        "project": str(_SCRATCH),
        "name": "predict",
        "exist_ok": True,
    }
    opts.update(extra)
    return opts


def scratch_dir() -> Path:
    return _SCRATCH
