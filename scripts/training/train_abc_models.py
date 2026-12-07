#!/usr/bin/env python3
"""Train A/B/C(+C_ft/C_aug) checkpoints for the project comparison.

B — fine-tune COCO YOLO11x (A) on reviewed train_a/b/c (30 frames), val=train_d.
C — compact student (yolo_vehicle_compact.yaml, <500k) hard-distilled from B:
    train labels = B predictions on the same 30 frames (random YAML init).
    Direct weight transfer A/B→compact is impossible (0 shape-compatible tensors).
C_ft — post-distillation supervised fine-tune of C on reviewed GT (same 30/10 split).
C_aug — post-distillation FT of C on Albumentations-expanded reviewed GT (~3000).

Split unchanged. Does not touch eval holdout for training.

  python scripts/training/train_abc_models.py              # train B then C
  python scripts/training/train_abc_models.py --only B
  python scripts/training/train_abc_models.py --only C     # requires B checkpoint
  python scripts/training/train_abc_models.py --only C_ft  # requires C checkpoint
  python scripts/training/train_abc_models.py --only C_aug # requires C + aug dataset
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
from detector.paths import PROJECT_ROOT

from detector.data import list_items_by_videos, load_yolo_labels_from_zip
from detector.ultralytics_io import predict_opts


ROOT = PROJECT_ROOT
CFG = ROOT / "configs" / "detector_config.json"
DATA_YAML = ROOT / "runs" / "yolo_dataset" / "data.yaml"
DATA_YAML_AUG = ROOT / "runs" / "yolo_dataset_aug" / "data.yaml"
COMPACT_YAML = ROOT / "src" / "detector" / "yolo_vehicle_compact.yaml"
A_WEIGHTS = ROOT / "src" / "detector" / "yolo11x.pt"

OUT = ROOT / "runs" / "compare_abc_checkpoints"
B_DIR = OUT / "yolo11x_vehicle_finetuned"
C_DIR = OUT / "compact_from_B"
C_FT_DIR = OUT / "compact_from_B_ft"
C_AUG_DIR = OUT / "compact_from_B_aug"
B_STABLE = B_DIR / "weights" / "best.pt"
C_STABLE = C_DIR / "weights" / "best.pt"
C_FT_STABLE = C_FT_DIR / "weights" / "best.pt"
C_AUG_STABLE = C_AUG_DIR / "weights" / "best.pt"

IMGSZ = 1280
EPOCHS_B = 30
EPOCHS_C = 40
EPOCHS_C_FT = 30
EPOCHS_C_AUG = 30
BATCH = 1
BATCH_C_AUG = 2
SEED = 42
LR_B = 1e-4  # lower than compact student; YOLO11x diverged at 1e-3
LR_C = 1e-3
LR_C_FT = 1e-4  # conservative post-distillation FT
LR_C_AUG = 1e-4
WEIGHT_DECAY = 1e-4
PARAM_BUDGET = 500_000
EXPECTED_C_PARAMS = 438_250
# Teacher preds for distillation (same NMS as eval protocol)
TEACHER_CONF = 0.25
TEACHER_NMS_IOU = 0.7


def device_str() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def count_params(model: YOLO) -> int:
    return int(sum(p.numel() for p in model.model.parameters()))


def common_train_kwargs(
    project: Path,
    name: str,
    epochs: int,
    device: str,
    *,
    lr0: float,
    patience: int = 20,
) -> dict:
    return {
        "data": str(DATA_YAML.resolve()),
        "epochs": epochs,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "seed": SEED,
        "device": device,
        "project": str(project.resolve()),
        "name": name,
        "exist_ok": True,
        "optimizer": "AdamW",
        "lr0": lr0,
        "weight_decay": WEIGHT_DECAY,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "fliplr": 0.0,
        "flipud": 0.0,
        "degrees": 0.0,
        "translate": 0.0,
        "scale": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.15,
        "erasing": 0.0,
        "auto_augment": None,
        "close_mosaic": 0,
        "workers": 0,
        "patience": patience,
        "plots": False,
        "verbose": True,
    }


def ensure_dataset() -> None:
    if not DATA_YAML.is_file():
        raise SystemExit(
            f"Missing staged YOLO dataset {DATA_YAML}. "
            "Expected runs/yolo_dataset with train_a/b/c + train_d images/labels."
        )
    train_n = len(list((DATA_YAML.parent / "images" / "train").glob("*.jpg")))
    val_n = len(list((DATA_YAML.parent / "images" / "val").glob("*.jpg")))
    if train_n != 30 or val_n != 10:
        raise SystemExit(f"Expected 30 train / 10 val frames, got {train_n}/{val_n}")


def train_b(device: str) -> Path:
    ensure_dataset()
    B_DIR.mkdir(parents=True, exist_ok=True)
    (B_DIR / "weights").mkdir(parents=True, exist_ok=True)

    if not A_WEIGHTS.is_file():
        raise SystemExit(f"missing A weights {A_WEIGHTS}")

    model = YOLO(str(A_WEIGHTS))
    params_before = count_params(model)
    ultra_project = B_DIR / "ultralytics"
    kwargs = common_train_kwargs(
        ultra_project, "train", EPOCHS_B, device, lr0=LR_B, patience=15
    )
    kwargs["pretrained"] = True  # start from loaded A weights
    kwargs["warmup_epochs"] = 1.0

    init = {
        "version": "B",
        "source_A": str(A_WEIGHTS.resolve()),
        "ultralytics_version": ultralytics.__version__,
        "params_before_train": params_before,
        "data": str(DATA_YAML.resolve()),
        "train_frames": 30,
        "val_frames": 10,
        "imgsz": IMGSZ,
        "epochs": EPOCHS_B,
        "lr0": LR_B,
        "device": device,
        "note": (
            "Fine-tune YOLO11x on reviewed train_a/b/c; val=train_d; nc→1 vehicle. "
            "lr0=1e-4 (1e-3 caused collapse after epoch 1 in prior run)."
        ),
    }
    (B_DIR / "init.json").write_text(json.dumps(init, indent=2) + "\n", encoding="utf-8")
    (B_DIR / "train_settings.json").write_text(
        json.dumps({"train_kwargs": kwargs, "init": init}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"=== Train B (YOLO11x finetune) params={params_before} ===", flush=True)
    model.train(**kwargs)

    best = ultra_project / "train" / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"missing {best}")
    shutil.copy2(best, B_STABLE)

    reloaded = YOLO(str(B_STABLE))
    params_after = count_params(reloaded)
    meta = {
        **init,
        "checkpoint": str(B_STABLE.resolve()),
        "total_params": params_after,
        "nc": int(reloaded.model.nc) if hasattr(reloaded.model, "nc") else None,
        "names": dict(reloaded.names) if reloaded.names is not None else None,
    }
    (B_DIR / "checkpoint_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"B saved {B_STABLE} params={params_after}", flush=True)
    return B_STABLE


def write_teacher_labels(teacher: YOLO, train_img_dir: Path, out_lbl_dir: Path) -> dict:
    """Hard-distill labels: B predictions → YOLO txt (class 0)."""
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    n_boxes = 0
    n_frames = 0
    per_frame = {}
    for img in sorted(train_img_dir.glob("*.jpg")):
        r0 = teacher.predict(
            **predict_opts(
                source=str(img),
                conf=TEACHER_CONF,
                imgsz=IMGSZ,
                iou=TEACHER_NMS_IOU,
                max_det=10000,
            )
        )[0]
        lines = []
        if r0.boxes is not None and len(r0.boxes):
            h, w = float(r0.orig_shape[0]), float(r0.orig_shape[1])
            xyxy = r0.boxes.xyxy.cpu().numpy()
            for x1, y1, x2, y2 in xyxy:
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                cx = ((x1 + x2) / 2) / w
                cy = ((y1 + y2) / 2) / h
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (out_lbl_dir / f"{img.stem}.txt").write_text(
            ("\n".join(lines) + ("\n" if lines else "")), encoding="utf-8"
        )
        per_frame[img.name] = len(lines)
        n_boxes += len(lines)
        n_frames += 1
    return {"frames": n_frames, "teacher_boxes": n_boxes, "per_frame": per_frame}


def stage_distill_dataset(teacher_ckpt: Path) -> Path:
    """Dataset: train images + B teacher labels; val = reviewed train_d GT."""
    src = DATA_YAML.parent
    dst = C_DIR / "distill_dataset"
    img_train = dst / "images" / "train"
    img_val = dst / "images" / "val"
    lbl_train = dst / "labels" / "train"
    lbl_val = dst / "labels" / "val"
    for d in (img_train, img_val, lbl_train, lbl_val):
        d.mkdir(parents=True, exist_ok=True)

    # Symlink images
    for split, img_d in (("train", img_train), ("val", img_val)):
        for src_img in (src / "images" / split).glob("*.jpg"):
            dest = img_d / src_img.name
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            dest.symlink_to(src_img.resolve())

    # Val keeps reviewed GT
    for src_lbl in (src / "labels" / "val").glob("*.txt"):
        shutil.copy2(src_lbl, lbl_val / src_lbl.name)

    teacher = YOLO(str(teacher_ckpt))
    teacher_stats = write_teacher_labels(teacher, img_train, lbl_train)

    # Also record reviewed GT box counts on train for comparison
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    labels = load_yolo_labels_from_zip(Path(cfg["train"]["train_labels_zip"]))
    train_items = list_items_by_videos(
        Path(cfg["train"]["manifest"]),
        Path(cfg["train"]["frames_root"]),
        labels,
        list(cfg["data_splits"]["train_videos"]),
    )
    gt_boxes = int(sum(len(b) for _, b, _ in train_items))

    yaml_path = dst / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {dst.resolve()}",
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
        "teacher_checkpoint": str(Path(teacher_ckpt).resolve()),
        "teacher_conf": TEACHER_CONF,
        "teacher_nms_iou": TEACHER_NMS_IOU,
        "teacher_stats": teacher_stats,
        "reviewed_gt_boxes_on_train_abc": gt_boxes,
        "note": (
            "Train labels = hard predictions from B (not reviewed GT, not YOLO11n). "
            "Val labels = reviewed train_d GT."
        ),
    }
    (C_DIR / "distill_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Distill labels: {teacher_stats}", flush=True)
    return yaml_path


def train_c(device: str, teacher_ckpt: Path) -> Path:
    ensure_dataset()
    if not teacher_ckpt.is_file():
        raise SystemExit(f"B checkpoint missing: {teacher_ckpt}")
    if not COMPACT_YAML.is_file():
        raise SystemExit(f"missing {COMPACT_YAML}")

    C_DIR.mkdir(parents=True, exist_ok=True)
    (C_DIR / "weights").mkdir(parents=True, exist_ok=True)

    data_yaml = stage_distill_dataset(teacher_ckpt)

    # Compact from YAML — random init; hard-distill from B predictions
    model = YOLO(str(COMPACT_YAML))
    total = count_params(model)
    if total >= PARAM_BUDGET:
        raise SystemExit(f"C params {total} >= {PARAM_BUDGET}")
    if total != EXPECTED_C_PARAMS:
        print(f"WARNING: expected {EXPECTED_C_PARAMS} params, got {total}", flush=True)

    # Prove zero tensor transfer from B (architecture mismatch)
    donor = YOLO(str(teacher_ckpt))
    donor_sd = dict(donor.model.named_parameters())
    shape_match = 0
    for name, p in model.model.named_parameters():
        src = donor_sd.get(name)
        if src is not None and tuple(src.shape) == tuple(p.shape):
            shape_match += p.numel()

    ultra_project = C_DIR / "ultralytics"
    kwargs = common_train_kwargs(
        ultra_project, "train", EPOCHS_C, device, lr0=LR_C, patience=20
    )
    kwargs["data"] = str(data_yaml.resolve())
    kwargs["pretrained"] = False

    init = {
        "version": "C",
        "yaml": str(COMPACT_YAML.resolve()),
        "ultralytics_version": ultralytics.__version__,
        "total_params": total,
        "under_500k": total < PARAM_BUDGET,
        "teacher_B": str(Path(teacher_ckpt).resolve()),
        "shape_compatible_params_from_B": shape_match,
        "init": "random (YAML); hard-distilled from B predictions",
        "imgsz": IMGSZ,
        "epochs": EPOCHS_C,
        "device": device,
    }
    (C_DIR / "init.json").write_text(json.dumps(init, indent=2) + "\n", encoding="utf-8")
    (C_DIR / "train_settings.json").write_text(
        json.dumps({"train_kwargs": kwargs, "init": init}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"=== Train C (compact from B) params={total} "
        f"shape_match_from_B={shape_match} ===",
        flush=True,
    )
    model.train(**kwargs)

    best = ultra_project / "train" / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"missing {best}")
    shutil.copy2(best, C_STABLE)

    reloaded = YOLO(str(C_STABLE))
    params_after = count_params(reloaded)
    if params_after >= PARAM_BUDGET:
        raise SystemExit(f"C reloaded params {params_after} >= {PARAM_BUDGET}")
    meta = {
        **init,
        "checkpoint": str(C_STABLE.resolve()),
        "total_params_reloaded": params_after,
    }
    (C_DIR / "checkpoint_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"C saved {C_STABLE} params={params_after}", flush=True)
    return C_STABLE


def train_c_ft(device: str, parent_ckpt: Path) -> Path:
    """Post-distillation supervised fine-tune of C on reviewed GT."""
    ensure_dataset()
    if not parent_ckpt.is_file():
        raise SystemExit(f"C checkpoint missing: {parent_ckpt}")

    C_FT_DIR.mkdir(parents=True, exist_ok=True)
    (C_FT_DIR / "weights").mkdir(parents=True, exist_ok=True)

    model = YOLO(str(parent_ckpt))
    total = count_params(model)
    if total >= PARAM_BUDGET:
        raise SystemExit(f"C_ft params {total} >= {PARAM_BUDGET}")
    if total != EXPECTED_C_PARAMS:
        print(f"WARNING: expected {EXPECTED_C_PARAMS} params, got {total}", flush=True)

    ultra_project = C_FT_DIR / "ultralytics"
    kwargs = common_train_kwargs(
        ultra_project, "train", EPOCHS_C_FT, device, lr0=LR_C_FT, patience=15
    )
    kwargs["data"] = str(DATA_YAML.resolve())

    init = {
        "version": "C_ft",
        "method": "post_distillation_supervised_ft",
        "parent_C": str(Path(parent_ckpt).resolve()),
        "train_labels": "reviewed GT train_a/b/c via runs/yolo_dataset",
        "val_labels": "reviewed train_d GT",
        "ultralytics_version": ultralytics.__version__,
        "total_params": total,
        "under_500k": total < PARAM_BUDGET,
        "imgsz": IMGSZ,
        "epochs": EPOCHS_C_FT,
        "lr0": LR_C_FT,
        "device": device,
        "hypothesis": (
            "Supervised FT after hard distillation may compensate some teacher errors "
            "(280 teacher boxes vs 688 reviewed GT on the same frames)."
        ),
    }
    (C_FT_DIR / "init.json").write_text(json.dumps(init, indent=2) + "\n", encoding="utf-8")
    (C_FT_DIR / "train_settings.json").write_text(
        json.dumps({"train_kwargs": kwargs, "init": init}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"=== Train C_ft (post-distillation FT of C) params={total} lr0={LR_C_FT} ===",
        flush=True,
    )
    model.train(**kwargs)

    best = ultra_project / "train" / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"missing {best}")
    shutil.copy2(best, C_FT_STABLE)

    reloaded = YOLO(str(C_FT_STABLE))
    params_after = count_params(reloaded)
    if params_after >= PARAM_BUDGET:
        raise SystemExit(f"C_ft reloaded params {params_after} >= {PARAM_BUDGET}")
    meta = {
        **init,
        "checkpoint": str(C_FT_STABLE.resolve()),
        "total_params_reloaded": params_after,
    }
    (C_FT_DIR / "checkpoint_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"C_ft saved {C_FT_STABLE} params={params_after}", flush=True)
    return C_FT_STABLE


def ensure_aug_dataset() -> Path:
    if DATA_YAML_AUG.is_file():
        n = len(list((DATA_YAML_AUG.parent / "images" / "train").glob("*.jpg")))
        if n >= 3000:
            return DATA_YAML_AUG
    print("Aug dataset missing/incomplete; running build_aug_dataset.build()", flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_aug_dataset import build

    return build(force=False)


def train_c_aug(device: str, parent_ckpt: Path) -> Path:
    """Post-distillation FT of C on Albumentations-expanded reviewed GT."""
    data_yaml = ensure_aug_dataset()
    if not parent_ckpt.is_file():
        raise SystemExit(f"C checkpoint missing: {parent_ckpt}")

    C_AUG_DIR.mkdir(parents=True, exist_ok=True)
    (C_AUG_DIR / "weights").mkdir(parents=True, exist_ok=True)

    model = YOLO(str(parent_ckpt))
    total = count_params(model)
    if total >= PARAM_BUDGET:
        raise SystemExit(f"C_aug params {total} >= {PARAM_BUDGET}")
    if total != EXPECTED_C_PARAMS:
        print(f"WARNING: expected {EXPECTED_C_PARAMS} params, got {total}", flush=True)

    n_train = len(list((data_yaml.parent / "images" / "train").glob("*.jpg")))
    ultra_project = C_AUG_DIR / "ultralytics"
    kwargs = common_train_kwargs(
        ultra_project, "train", EPOCHS_C_AUG, device, lr0=LR_C_AUG, patience=15
    )
    kwargs["data"] = str(data_yaml.resolve())
    kwargs["batch"] = BATCH_C_AUG
    # Offline Albumentations already expanded data — disable online augs
    kwargs["hsv_v"] = 0.0

    init = {
        "version": "C_aug",
        "method": "post_distill_ft_albumentations",
        "parent_C": str(Path(parent_ckpt).resolve()),
        "train_labels": f"reviewed GT + Albumentations offline expand ({n_train} images)",
        "val_labels": "reviewed train_d GT (unaugmented)",
        "data_yaml": str(data_yaml.resolve()),
        "ultralytics_version": ultralytics.__version__,
        "total_params": total,
        "under_500k": total < PARAM_BUDGET,
        "imgsz": IMGSZ,
        "epochs": EPOCHS_C_AUG,
        "batch": BATCH_C_AUG,
        "lr0": LR_C_AUG,
        "device": device,
        "hypothesis": (
            "Offline Albumentations expansion of 30 reviewed frames to ~3000 may "
            "improve compact generalization vs C_ft on 30 frames only."
        ),
    }
    (C_AUG_DIR / "init.json").write_text(json.dumps(init, indent=2) + "\n", encoding="utf-8")
    (C_AUG_DIR / "train_settings.json").write_text(
        json.dumps({"train_kwargs": kwargs, "init": init}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"=== Train C_aug params={total} lr0={LR_C_AUG} batch={BATCH_C_AUG} "
        f"n_train={n_train} ===",
        flush=True,
    )
    model.train(**kwargs)

    best = ultra_project / "train" / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"missing {best}")
    shutil.copy2(best, C_AUG_STABLE)

    reloaded = YOLO(str(C_AUG_STABLE))
    params_after = count_params(reloaded)
    if params_after >= PARAM_BUDGET:
        raise SystemExit(f"C_aug reloaded params {params_after} >= {PARAM_BUDGET}")
    meta = {
        **init,
        "checkpoint": str(C_AUG_STABLE.resolve()),
        "total_params_reloaded": params_after,
    }
    (C_AUG_DIR / "checkpoint_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"C_aug saved {C_AUG_STABLE} params={params_after}", flush=True)
    return C_AUG_STABLE


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only", choices=("B", "C", "C_ft", "C_aug", "all"), default="all"
    )
    args = ap.parse_args()
    device = device_str()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"device={device} ultralytics={ultralytics.__version__}", flush=True)

    b_path = B_STABLE
    if args.only in ("B", "all"):
        b_path = train_b(device)
    if args.only in ("C", "all"):
        if not b_path.is_file():
            raise SystemExit(f"Need B at {b_path} before training C")
        train_c(device, b_path)
    if args.only == "C_ft":
        if not C_STABLE.is_file():
            raise SystemExit(f"Need C at {C_STABLE} before training C_ft")
        train_c_ft(device, C_STABLE)
    if args.only == "C_aug":
        if not C_STABLE.is_file():
            raise SystemExit(f"Need C at {C_STABLE} before training C_aug")
        train_c_aug(device, C_STABLE)

    summary = {
        "B": str(B_STABLE) if B_STABLE.is_file() else None,
        "C": str(C_STABLE) if C_STABLE.is_file() else None,
        "C_ft": str(C_FT_STABLE) if C_FT_STABLE.is_file() else None,
        "C_aug": str(C_AUG_STABLE) if C_AUG_STABLE.is_file() else None,
        "reproduce": "python scripts/training/train_abc_models.py",
        "reproduce_c_ft": "python scripts/training/train_abc_models.py --only C_ft",
        "reproduce_c_aug": "python scripts/training/build_aug_dataset.py && python scripts/training/train_abc_models.py --only C_aug",
    }
    (OUT / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
