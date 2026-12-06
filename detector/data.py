"""Load reviewed YOLO labels and list frames by clip split."""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import numpy as np


def load_yolo_labels_from_zip(zip_path: Path) -> dict[str, np.ndarray]:
    labels: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            norm = name.replace("\\", "/")
            if "obj_train_data/" not in norm or not norm.endswith(".txt"):
                continue
            stem = Path(name).stem
            text = zf.read(name).decode("utf-8")
            rows = []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, w, h = parts[:5]
                rows.append([float(cls), float(cx), float(cy), float(w), float(h)])
            labels[stem] = (
                np.asarray(rows, dtype=np.float32)
                if rows
                else np.zeros((0, 5), dtype=np.float32)
            )
    return labels


def list_items_by_videos(
    manifest: Path,
    frames_root: Path,
    labels: dict[str, np.ndarray],
    videos: list[str],
) -> list[tuple[Path, np.ndarray, str]]:
    """Return (image_path, boxes, source_video) for rows whose video is in videos."""
    wanted = set(videos)
    items: list[tuple[Path, np.ndarray, str]] = []
    with manifest.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            video = row["video"]
            if video not in wanted:
                continue
            rel = Path(row["image"])
            stem = rel.stem
            path = frames_root / rel
            if not path.is_file():
                raise FileNotFoundError(path)
            if stem not in labels:
                raise KeyError(f"No label for {stem} in reviewed labels")
            items.append((path, labels[stem], video))
    return items


def summarize_items(items: list[tuple[Path, np.ndarray, str]]) -> dict:
    clips = sorted({video for _, _, video in items})
    n_boxes = int(sum(len(boxes) for _, boxes, _ in items))
    return {
        "clips": clips,
        "frames": len(items),
        "boxes": n_boxes,
    }
