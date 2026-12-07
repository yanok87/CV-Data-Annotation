#!/usr/bin/env python3
"""Materialize Albumentations-expanded YOLO train set from reviewed 30 frames.

Keeps originals + 99 seeded aug copies per source → 3000 train images.
Val = unaugmented reviewed train_d (copied/symlinked from runs/yolo_dataset).

  python scripts/training/build_aug_dataset.py
  python scripts/training/build_aug_dataset.py --force
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import albumentations as A
import cv2
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
from detector.paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
SRC = ROOT / "runs" / "yolo_dataset"
DST = ROOT / "runs" / "yolo_dataset_aug"

SEED = 42
AUGS_PER_IMAGE = 99  # + 1 original → 100 per source → 3000 total
JPEG_QUALITY = 85
MAX_RETRY = 25


PIPELINE_SPEC = {
    "HorizontalFlip": {"p": 0.5},
    "Affine": {
        "translate_percent": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
        "scale": (0.9, 1.1),
        "rotate": (-8, 8),
        "p": 0.9,
    },
    "ColorJitter": {
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
        "hue": 0.05,
        "p": 0.8,
    },
    "RandomBrightnessContrast": {"p": 0.3},
    "bbox_params": {
        "format": "yolo",
        "label_fields": ["class_labels"],
        "clip": True,
        "filter_invalid_bboxes": True,
        "min_visibility": 0.3,
    },
}


def make_transform() -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
                scale=(0.9, 1.1),
                rotate=(-8, 8),
                p=0.9,
            ),
            A.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.8
            ),
            A.RandomBrightnessContrast(p=0.3),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            clip=True,
            filter_invalid_bboxes=True,
            min_visibility=0.3,
        ),
    )


def read_yolo_labels(path: Path) -> tuple[list[list[float]], list[int]]:
    bboxes: list[list[float]] = []
    labels: list[int] = []
    if not path.is_file():
        return bboxes, labels
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls = int(float(parts[0]))
        box = [float(x) for x in parts[1:]]
        bboxes.append(box)
        labels.append(cls)
    return bboxes, labels


def write_yolo_labels(path: Path, bboxes: list, labels: list) -> None:
    lines = []
    for cls, box in zip(labels, bboxes):
        cx, cy, w, h = (float(x) for x in box)
        lines.append(f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def build(*, force: bool) -> Path:
    if not (SRC / "images" / "train").is_dir():
        raise SystemExit(f"Missing source dataset {SRC}")

    data_yaml = DST / "data.yaml"
    if data_yaml.is_file() and not force:
        n = len(list((DST / "images" / "train").glob("*.jpg")))
        if n >= 3000:
            print(f"Aug dataset already present ({n} train jpg); use --force to rebuild")
            return data_yaml

    if DST.exists() and force:
        shutil.rmtree(DST)

    train_img_dir = DST / "images" / "train"
    train_lbl_dir = DST / "labels" / "train"
    val_img_dir = DST / "images" / "val"
    val_lbl_dir = DST / "labels" / "val"
    for d in (train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Val: unaugmented train_d
    for img in sorted((SRC / "images" / "val").glob("*.jpg")):
        link_or_copy(img, val_img_dir / img.name)
        lbl = SRC / "labels" / "val" / f"{img.stem}.txt"
        if lbl.is_file():
            link_or_copy(lbl, val_lbl_dir / lbl.name)

    sources = sorted((SRC / "images" / "train").glob("*.jpg"))
    if len(sources) != 30:
        raise SystemExit(f"Expected 30 train sources, found {len(sources)}")

    transform = make_transform()
    rng = random.Random(SEED)
    manifest: list[dict] = []
    skipped_empty = 0
    written = 0

    for src_img in sources:
        image = cv2.imread(str(src_img))
        if image is None:
            raise SystemExit(f"Failed to read {src_img}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        bboxes, labels = read_yolo_labels(SRC / "labels" / "train" / f"{src_img.stem}.txt")
        if not bboxes:
            raise SystemExit(f"No boxes for {src_img.name}")

        # Original (aug_idx=0)
        out_stem = f"{src_img.stem}_aug000"
        cv2.imwrite(
            str(train_img_dir / f"{out_stem}.jpg"),
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
        )
        write_yolo_labels(train_lbl_dir / f"{out_stem}.txt", bboxes, labels)
        manifest.append(
            {
                "source": src_img.name,
                "aug_idx": 0,
                "output": f"{out_stem}.jpg",
                "kind": "original",
                "n_boxes": len(bboxes),
            }
        )
        written += 1

        for aug_idx in range(1, AUGS_PER_IMAGE + 1):
            local_seed = rng.randint(0, 2**31 - 1)
            ok = False
            for attempt in range(MAX_RETRY):
                seed_i = (local_seed + attempt) % (2**32 - 1)
                random.seed(seed_i)
                np.random.seed(seed_i)
                out = transform(image=image, bboxes=bboxes, class_labels=labels)
                if out["bboxes"]:
                    ok = True
                    break
                skipped_empty += 1
            if not ok:
                raise SystemExit(
                    f"Could not produce non-empty boxes for {src_img.name} aug {aug_idx}"
                )

            out_stem = f"{src_img.stem}_aug{aug_idx:03d}"
            cv2.imwrite(
                str(train_img_dir / f"{out_stem}.jpg"),
                cv2.cvtColor(out["image"], cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
            )
            write_yolo_labels(
                train_lbl_dir / f"{out_stem}.txt", out["bboxes"], out["class_labels"]
            )
            manifest.append(
                {
                    "source": src_img.name,
                    "aug_idx": aug_idx,
                    "output": f"{out_stem}.jpg",
                    "kind": "albumentations",
                    "seed": local_seed,
                    "n_boxes": len(out["bboxes"]),
                }
            )
            written += 1

    data_yaml.write_text(
        "\n".join(
            [
                f"path: {DST.resolve()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: vehicle",
                "nc: 1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    meta = {
        "seed": SEED,
        "sources": len(sources),
        "augs_per_image": AUGS_PER_IMAGE,
        "train_images_written": written,
        "val_images": len(list(val_img_dir.glob("*.jpg"))),
        "skipped_empty_retries": skipped_empty,
        "jpeg_quality": JPEG_QUALITY,
        "pipeline": PIPELINE_SPEC,
        "source_dataset": str(SRC.resolve()),
    }
    (DST / "manifest.json").write_text(
        json.dumps({"meta": meta, "items": manifest}, indent=2) + "\n", encoding="utf-8"
    )
    (DST / "build_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {written} train + {meta['val_images']} val → {DST} "
        f"(empty retries={skipped_empty})",
        flush=True,
    )
    return data_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    build(force=args.force)


if __name__ == "__main__":
    main()
