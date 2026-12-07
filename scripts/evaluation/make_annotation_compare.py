#!/usr/bin/env python3
"""Side-by-side initial YOLO vs reviewed CVAT for one frame per clip.

  python scripts/evaluation/make_annotation_compare.py

Writes artifacts/annotation_compare/{clip}_side_by_side.jpg
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
from detector.paths import PROJECT_ROOT

from detector.data import load_yolo_labels_from_zip
from detector.metrics import xywhn_to_xyxy


ROOT = PROJECT_ROOT
OUT = ROOT / "artifacts" / "annotation_compare"
FRAMES = ROOT / "data" / "frames"
MANIFEST = FRAMES / "manifest.csv"
INITIAL_ROOT = ROOT / "data" / "annotations" / "initial" / "labels" / "frames"

TRAIN_CMP = ROOT / "data" / "annotations" / "reviewed" / "train_annotation_comparison.csv"
EVAL_CMP = ROOT / "data" / "annotations" / "reviewed" / "eval_annotation_comparison.csv"

REVIEWED_ZIPS = {
    "train_a": ROOT / "data" / "annotations" / "reviewed" / "cvat_train_40_reviewed_yolo.zip",
    "train_b": ROOT / "data" / "annotations" / "reviewed" / "cvat_train_40_reviewed_yolo.zip",
    "train_c": ROOT / "data" / "annotations" / "reviewed" / "cvat_train_40_reviewed_yolo.zip",
    "train_d": ROOT / "data" / "annotations" / "reviewed" / "cvat_train_40_reviewed_yolo.zip",
    "eval": ROOT / "data" / "annotations" / "reviewed" / "cvat_eval_31_reviewed_yolo.zip",
    "eval_1": ROOT / "data" / "annotations" / "reviewed" / "cvat_eval_1_10_reviewed_yolo.zip",
}

CLIPS = ["train_a", "train_b", "train_c", "train_d", "eval", "eval_1"]
INITIAL_COLOR = (0, 140, 255)  # orange (BGR)
REVIEWED_COLOR = (0, 200, 0)  # green


def read_yolo_txt(path: Path) -> list[tuple[float, float, float, float]]:
    if not path.is_file():
        return []
    boxes: list[tuple[float, float, float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        _, cx, cy, w, h = parts[:5]
        boxes.append((float(cx), float(cy), float(w), float(h)))
    return boxes


def draw_boxes(
    img: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    color: tuple[int, int, int],
) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for cx, cy, bw, bh in boxes:
        x1, y1, x2, y2 = xywhn_to_xyxy((cx, cy, bw, bh))
        p1 = (int(x1 * w), int(y1 * h))
        p2 = (int(x2 * w), int(y2 * h))
        cv2.rectangle(out, p1, p2, color, 2)
    return out


def banner(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(
        out, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA
    )
    return out


def manifest_by_stem() -> dict[str, dict[str, str]]:
    by_stem: dict[str, dict[str, str]] = {}
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            stem = Path(row["image"]).stem
            by_stem[stem] = row
    return by_stem


def initial_label_path(image_rel: str) -> Path:
    # image_rel like train/train_a/train_a_000000028.jpg
    return INITIAL_ROOT / Path(image_rel).with_suffix(".txt")


def pick_stem_from_csv(csv_path: Path, clip: str) -> str:
    best_stem = ""
    best_delta = -1
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("clip") != clip:
                continue
            delta = abs(int(row["delta"]))
            if delta > best_delta:
                best_delta = delta
                best_stem = row["image"]
    if not best_stem:
        raise SystemExit(f"No comparison rows for clip {clip} in {csv_path}")
    return best_stem


def pick_eval1_stem(reviewed: dict[str, np.ndarray], by_stem: dict[str, dict[str, str]]) -> str:
    best_stem = ""
    best_delta = -1
    for stem, row in by_stem.items():
        if row["video"] != "eval_1.mp4":
            continue
        init = read_yolo_txt(initial_label_path(row["image"]))
        rev = reviewed.get(stem)
        n_rev = 0 if rev is None else len(rev)
        delta = abs(n_rev - len(init))
        if delta > best_delta:
            best_delta = delta
            best_stem = stem
    if not best_stem:
        raise SystemExit("No eval_1 frames found")
    return best_stem


def main() -> None:
    by_stem = manifest_by_stem()
    # Cache reviewed labels per zip
    reviewed_cache: dict[str, dict[str, np.ndarray]] = {}
    OUT.mkdir(parents=True, exist_ok=True)

    for clip in CLIPS:
        zip_path = REVIEWED_ZIPS[clip]
        zip_key = str(zip_path)
        if zip_key not in reviewed_cache:
            reviewed_cache[zip_key] = load_yolo_labels_from_zip(zip_path)
        reviewed = reviewed_cache[zip_key]

        if clip.startswith("train_"):
            stem = pick_stem_from_csv(TRAIN_CMP, clip)
        elif clip == "eval":
            stem = pick_stem_from_csv(EVAL_CMP, clip)
        else:
            stem = pick_eval1_stem(reviewed, by_stem)

        row = by_stem.get(stem)
        if row is None:
            raise SystemExit(f"Stem {stem} missing from manifest")
        img_path = FRAMES / row["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            raise SystemExit(f"Cannot read {img_path}")

        init_boxes = read_yolo_txt(initial_label_path(row["image"]))
        rev_arr = reviewed.get(stem)
        rev_boxes: list[tuple[float, float, float, float]] = []
        if rev_arr is not None and len(rev_arr):
            for b in rev_arr:
                rev_boxes.append((float(b[1]), float(b[2]), float(b[3]), float(b[4])))

        left = banner(
            draw_boxes(img, init_boxes, INITIAL_COLOR),
            f"{clip}  INITIAL YOLO  n={len(init_boxes)}",
        )
        right = banner(
            draw_boxes(img, rev_boxes, REVIEWED_COLOR),
            f"{clip}  REVIEWED CVAT  n={len(rev_boxes)}",
        )
        # Match heights if needed
        h = max(left.shape[0], right.shape[0])
        if left.shape[0] != h:
            left = cv2.resize(left, (left.shape[1], h))
        if right.shape[0] != h:
            right = cv2.resize(right, (right.shape[1], h))
        pair = np.hstack([left, right])
        # Downscale wide pairs for README readability
        max_w = 1600
        if pair.shape[1] > max_w:
            scale = max_w / pair.shape[1]
            pair = cv2.resize(pair, (max_w, int(pair.shape[0] * scale)))

        out = OUT / f"{clip}_side_by_side.jpg"
        cv2.imwrite(str(out), pair, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(
            f"wrote {out.name}  stem={stem}  initial={len(init_boxes)} "
            f"reviewed={len(rev_boxes)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
