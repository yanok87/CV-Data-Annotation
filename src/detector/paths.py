"""Repo root for scripts under scripts/*/."""

from __future__ import annotations

from pathlib import Path

# src/detector/paths.py → parents[2] = repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
