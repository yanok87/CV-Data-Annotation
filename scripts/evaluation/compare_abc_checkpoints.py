#!/usr/bin/env python3
"""Reproducible comparison of checkpoints A / B / C / C_ft / C_aug on project data.

Split (unchanged):
  train = train_a/b/c, val = train_d, final test = eval

Versions:
  A — COCO YOLO11x before adaptation (yolo11x.pt)
  B — YOLO11x after fine-tuning (train_abc_models.py)
  C — compact hard-distilled from B (train_abc_models.py)
  C_ft — post-distillation supervised FT of C on reviewed GT
  C_aug — post-distillation FT of C on Albumentations-expanded GT (~3000)

  python scripts/training/train_abc_models.py
  python scripts/training/train_abc_models.py --only C_ft
  python scripts/training/build_aug_dataset.py && python scripts/training/train_abc_models.py --only C_aug
  python scripts/evaluation/compare_abc_checkpoints.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
from detector.paths import PROJECT_ROOT

from detector.data import list_items_by_videos, load_yolo_labels_from_zip
from detector.metrics import IOU_MATCH, match_frame, xywhn_to_xyxy
from detector.ultralytics_io import predict_opts


ROOT = PROJECT_ROOT
CFG = ROOT / "configs" / "detector_config.json"
INFER_CFG = ROOT / "configs" / "inference_config.json"
OUT = ROOT / "runs" / "compare_abc_checkpoints"

# Evaluation protocol (shared)
IMGSZ = 1280
AP_CONF = 0.001  # Ultralytics val default
NMS_IOU = 0.7  # Ultralytics val default
WORK_CONF = 0.25  # fixed operating point for TP/FP/FN
MATCH_IOU = IOU_MATCH  # 0.50

# Project vehicle definition (same as detect_vehicles / inference_config.json)
COCO_VEHICLE_IDS = [2, 3, 5, 7]

VERSIONS = {
    "A": {
        "title": "COCO YOLO11x (before adaptation)",
        "checkpoint": ROOT / "src" / "detector" / "yolo11x.pt",
        "origin": "Official Ultralytics COCO-pretrained YOLO11x (autolabel weights)",
        "kind": "yolo11x_coco",
    },
    "B": {
        "title": "YOLO11x after fine-tuning",
        "checkpoint": OUT / "yolo11x_vehicle_finetuned" / "weights" / "best.pt",
        "origin": (
            "Fine-tuned YOLO11x (from A/yolo11x.pt) on reviewed train_a/b/c "
            "(30 frames) → val train_d; imgsz=1280"
        ),
        "kind": "yolo11x_finetuned",
        "expected_path_hint": "runs/compare_abc_checkpoints/yolo11x_vehicle_finetuned/weights/best.pt",
    },
    "C": {
        "title": "Compact model derived from B",
        "checkpoint": OUT / "compact_from_B" / "weights" / "best.pt",
        "origin": (
            "detector/yolo_vehicle_compact.yaml hard-distilled from B predictions "
            "on train_a/b/c (conf=0.25); random YAML init "
            "(0 shape-compatible tensors from YOLO11x)"
        ),
        "kind": "compact_from_B",
        "expected_path_hint": "runs/compare_abc_checkpoints/compact_from_B/weights/best.pt",
        "require_under_500k": True,
    },
    "C_ft": {
        "title": "Post-distillation supervised fine-tune of C",
        "checkpoint": OUT / "compact_from_B_ft" / "weights" / "best.pt",
        "origin": (
            "C weights fine-tuned on reviewed train_a/b/c GT (688 boxes) → "
            "val train_d; imgsz=1280; lr0=1e-4"
        ),
        "kind": "compact_from_B_post_distill_ft",
        "expected_path_hint": "runs/compare_abc_checkpoints/compact_from_B_ft/weights/best.pt",
        "require_under_500k": True,
    },
    "C_aug": {
        "title": "Post-distillation FT of C on Albumentations-expanded GT",
        "checkpoint": OUT / "compact_from_B_aug" / "weights" / "best.pt",
        "origin": (
            "C weights fine-tuned on ~3000 Albumentations-expanded reviewed GT "
            "images (from 30 sources) → val train_d; imgsz=1280; lr0=1e-4"
        ),
        "kind": "compact_from_B_albumentations_ft",
        "expected_path_hint": "runs/compare_abc_checkpoints/compact_from_B_aug/weights/best.pt",
        "require_under_500k": True,
    },
}


def device_str() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def count_params(model: YOLO) -> int:
    return int(sum(p.numel() for p in model.model.parameters()))


def write_val_yaml(name: str, images_rel: str, labels_rel: str | None = None) -> Path:
    """YAML whose `val` points at the requested split of the staged YOLO dataset."""
    data_root = ROOT / "runs" / "yolo_dataset"
    # Prefer existing staged dataset (symlinks to data/frames + reviewed labels)
    if not data_root.is_dir():
        raise SystemExit(f"Missing staged dataset {data_root}")
    out = OUT / f"data_{name}.yaml"
    out.write_text(
        "\n".join(
            [
                f"path: {data_root.resolve()}",
                f"train: {images_rel}",
                f"val: {images_rel}",
                "names:",
                "  0: vehicle",
                "nc: 1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return out


def stage_eval_yaml() -> Path:
    """Build a one-off eval.yaml from reviewed eval zip + frames (31 / 83)."""
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    labels = load_yolo_labels_from_zip(Path(cfg["train"]["eval_labels_zip"]))
    items = list_items_by_videos(
        Path(cfg["train"]["manifest"]),
        Path(cfg["train"]["frames_root"]),
        labels,
        list(cfg["data_splits"]["final_test_videos"]),
    )
    items = sorted(items, key=lambda t: t[0].name)
    root = OUT / "eval_dataset"
    img_dir = root / "images" / "val"
    lbl_dir = root / "labels" / "val"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for path, boxes, _ in items:
        dest = img_dir / path.name
        if not dest.exists():
            dest.symlink_to(path.resolve())
        lines = [
            f"{int(r[0])} {float(r[1]):.6f} {float(r[2]):.6f} "
            f"{float(r[3]):.6f} {float(r[4]):.6f}"
            for r in boxes
        ]
        (lbl_dir / f"{path.stem}.txt").write_text(
            ("\n".join(lines) + ("\n" if lines else "")), encoding="utf-8"
        )
    yaml_path = OUT / "data_eval.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {root.resolve()}",
                "train: images/val",
                "val: images/val",
                "names:",
                "  0: vehicle",
                "nc: 1",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path, len(items), int(sum(len(b) for _, b, _ in items))


@torch.no_grad()
def collect_frame_preds(
    model: YOLO,
    path: Path,
    *,
    conf: float,
    coco_filter: bool,
) -> list[tuple[float, float, float, float, float]]:
    """Predict → list of (score, cx, cy, w, h) in original-image YOLO space."""
    pred_kwargs = predict_opts(
        source=str(path),
        conf=conf,
        imgsz=IMGSZ,
        iou=NMS_IOU,
        max_det=10000,
    )
    if coco_filter:
        pred_kwargs["classes"] = list(COCO_VEHICLE_IDS)
    r0 = model.predict(**pred_kwargs)[0]
    preds: list[tuple[float, float, float, float, float]] = []
    if r0.boxes is None or len(r0.boxes) == 0:
        return preds
    h, w = float(r0.orig_shape[0]), float(r0.orig_shape[1])
    xyxy = r0.boxes.xyxy.cpu().numpy()
    scores = r0.boxes.conf.cpu().numpy()
    for (x1, y1, x2, y2), score in zip(xyxy, scores):
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        cx = ((x1 + x2) / 2) / w
        cy = ((y1 + y2) / 2) / h
        preds.append((float(score), float(cx), float(cy), float(bw), float(bh)))
    return preds


def run_ultralytics_ap50(
    model: YOLO,
    items: list,
    *,
    coco_filter: bool,
) -> dict:
    """AP@0.50 via Ultralytics ap_per_class (same engine as YOLO.val metrics).

    All vehicle detections (COCO 2/3/5/7 for version A, or nc=1 for compact) are
    treated as class 0 against reviewed vehicle GT. Predictions use conf=AP_CONF
    so low-score boxes enter the PR curve (not filtered at 0.25).
    """
    stats_tp = []
    stats_conf = []
    stats_pred_cls = []
    stats_target_cls = []

    for path, boxes, _ in items:
        gts = [(float(b[1]), float(b[2]), float(b[3]), float(b[4])) for b in boxes]
        preds = collect_frame_preds(
            model, path, conf=AP_CONF, coco_filter=coco_filter
        )
        n_gt = len(gts)
        stats_target_cls.extend([0] * n_gt)
        if not preds:
            continue
        # IoU matrix preds × gts in xyxy
        pred_xyxy = torch.tensor(
            [xywhn_to_xyxy((cx, cy, w, h)) for _, cx, cy, w, h in preds],
            dtype=torch.float32,
        )
        gt_xyxy = torch.tensor(
            [xywhn_to_xyxy(g) for g in gts], dtype=torch.float32
        ) if n_gt else torch.zeros((0, 4))
        confs = np.array([p[0] for p in preds], dtype=np.float64)
        order = np.argsort(-confs)
        matched = set()
        tp_i = np.zeros((len(preds), 1), dtype=bool)
        for oi in order:
            if n_gt == 0:
                break
            ious = box_iou(pred_xyxy[oi : oi + 1], gt_xyxy)[0].numpy()
            j = int(ious.argmax()) if len(ious) else -1
            if j >= 0 and ious[j] >= MATCH_IOU and j not in matched:
                matched.add(j)
                tp_i[oi, 0] = True
        stats_tp.append(tp_i)
        stats_conf.append(confs)
        stats_pred_cls.append(np.zeros(len(preds), dtype=int))

    if not stats_tp:
        ap50 = 0.0
    else:
        tp = np.concatenate(stats_tp, axis=0)
        conf = np.concatenate(stats_conf, axis=0)
        pred_cls = np.concatenate(stats_pred_cls, axis=0)
        target_cls = np.array(stats_target_cls, dtype=int)
        (_tp, _fp, _p, _r, _f1, ap, _uniq, *_rest) = ap_per_class(
            tp, conf, pred_cls, target_cls, plot=False, names={0: "vehicle"}
        )
        # ap shape (n_classes, n_iou); index 0 is IoU=0.50 when only one column
        ap50 = float(ap[0, 0]) if ap.size else 0.0

    return {
        "ap50": ap50,
        "validator": "ultralytics.utils.metrics.ap_per_class",
        "validator_conf": AP_CONF,
        "validator_nms_iou": NMS_IOU,
        "match_iou_for_tp": MATCH_IOU,
        "single_cls_vehicle": True,
        "coco_vehicle_class_ids": list(COCO_VEHICLE_IDS) if coco_filter else None,
        "imgsz": IMGSZ,
    }


@torch.no_grad()
def run_operating_point(
    model: YOLO,
    items: list,
    *,
    coco_filter: bool,
    expected_frames: int,
    expected_gt: int,
) -> dict:
    sum_gt = sum_pred = sum_tp = sum_fp = sum_fn = 0
    for path, boxes, _ in items:
        gts = [(float(b[1]), float(b[2]), float(b[3]), float(b[4])) for b in boxes]
        preds = collect_frame_preds(
            model, path, conf=WORK_CONF, coco_filter=coco_filter
        )
        tp, fp, fn = match_frame(preds, gts, iou_thr=MATCH_IOU)
        sum_gt += len(gts)
        sum_pred += len(preds)
        sum_tp += tp
        sum_fp += fp
        sum_fn += fn

    if len(items) != expected_frames or sum_gt != expected_gt:
        raise SystemExit(
            f"count mismatch: frames={len(items)} gt={sum_gt} "
            f"expected {expected_frames}/{expected_gt}"
        )
    assert sum_tp + sum_fn == sum_gt
    assert sum_tp + sum_fp == sum_pred
    precision = (sum_tp / sum_pred) if sum_pred else 0.0
    recall = (sum_tp / sum_gt) if sum_gt else 0.0
    return {
        "frames": len(items),
        "gt_boxes": sum_gt,
        "predictions": sum_pred,
        "tp": sum_tp,
        "fp": sum_fp,
        "fn": sum_fn,
        "precision": precision,
        "recall": recall,
        "conf": WORK_CONF,
        "match_iou": MATCH_IOU,
        "nms_iou": NMS_IOU,
    }


def describe_checkpoint(spec: dict) -> tuple[dict, YOLO | None]:
    ckpt = spec.get("checkpoint")
    if ckpt is None or not Path(ckpt).is_file():
        return (
            {
                "status": "ще не створено",
                "checkpoint": None,
                "origin": spec["origin"],
                "total_params": None,
                "under_500k": None,
            },
            None,
        )
    model = YOLO(str(ckpt))
    n = count_params(model)
    out = {
        "status": "готово",
        "checkpoint": str(Path(ckpt).resolve()),
        "origin": spec["origin"],
        "total_params": n,
        "under_500k": n < 500_000,
    }
    if spec.get("require_under_500k") and n >= 500_000:
        raise SystemExit(f"{spec['title']}: total_params={n} violates <500000")
    return out, model


def load_split_items(
    videos: list[str], labels_zip: Path
) -> list:
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    labels = load_yolo_labels_from_zip(labels_zip)
    items = list_items_by_videos(
        Path(cfg["train"]["manifest"]),
        Path(cfg["train"]["frames_root"]),
        labels,
        videos,
    )
    return sorted(items, key=lambda t: t[0].name)


def eval_available(
    key: str,
    spec: dict,
    *,
    split: str,
    items: list,
    expected_frames: int,
    expected_gt: int,
    run_eval: bool,
) -> dict:
    base = {
        "version": key,
        "title": spec["title"],
        "split": split,
    }
    meta, model = describe_checkpoint(spec)
    base.update(meta)
    if not run_eval or model is None:
        base.update(
            {
                "ap50": None,
                "predictions": None,
                "tp": None,
                "fp": None,
                "fn": None,
                "precision": None,
                "recall": None,
            }
        )
        return base

    coco_filter = spec["kind"] == "yolo11x_coco"
    # Fine-tuned YOLO11x (B): expect nc=1 vehicle checkpoint when created.
    if spec["kind"] == "yolo11x_finetuned":
        coco_filter = False

    ap = run_ultralytics_ap50(model, items, coco_filter=coco_filter)
    op = run_operating_point(
        model,
        items,
        coco_filter=coco_filter,
        expected_frames=expected_frames,
        expected_gt=expected_gt,
    )
    base.update(
        {
            "ap50": ap["ap50"],
            "ap_protocol": ap,
            "predictions": op["predictions"],
            "tp": op["tp"],
            "fp": op["fp"],
            "fn": op["fn"],
            "precision": op["precision"],
            "recall": op["recall"],
            "operating_point": op,
        }
    )
    return base


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.6f}"
    return str(x)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    infer = json.loads(INFER_CFG.read_text(encoding="utf-8"))
    assert infer["coco_vehicle_class_ids"] == COCO_VEHICLE_IDS

    # Inventory
    inventory = {}
    for key, spec in VERSIONS.items():
        meta, _model = describe_checkpoint(spec)
        inventory[key] = {
            "title": spec["title"],
            **meta,
            "path_hint": spec.get("expected_path_hint"),
        }
        del _model

    protocol = {
        "imgsz": IMGSZ,
        "ap_validator": "ultralytics.utils.metrics.ap_per_class",
        "ap_conf": AP_CONF,
        "nms_iou": NMS_IOU,
        "single_cls": True,
        "vehicle_definition": {
            "export_class": "vehicle (id 0)",
            "coco_source_ids_for_A": COCO_VEHICLE_IDS,
            "note": "Same mapping as detect_vehicles.py / inference_config.json",
        },
        "operating_point": {
            "conf": WORK_CONF,
            "match_iou": MATCH_IOU,
            "nms_iou": NMS_IOU,
            "matching": "greedy by descending confidence; one GT per match",
        },
        "split": {
            "train": cfg["data_splits"]["train_videos"],
            "validation": cfg["data_splits"]["validation_videos"],
            "final_test": cfg["data_splits"]["final_test_videos"],
        },
        "note_eval_clip": (
            "eval.mp4 (31 frames, 83 reviewed GT) was previously used to score an "
            "earlier non-YOLO compact detector; kept as final holdout for "
            "B/C/C_ft/C_aug when B and C exist."
        ),
    }

    # --- train_d ---
    train_d_videos = list(cfg["data_splits"]["validation_videos"])
    train_labels_zip = Path(cfg["train"]["train_labels_zip"])
    train_d_items = load_split_items(train_d_videos, train_labels_zip)

    train_d_rows = []
    for key, spec in VERSIONS.items():
        print(f"=== train_d / {key} ===", flush=True)
        row = eval_available(
            key,
            spec,
            split="train_d",
            items=train_d_items,
            expected_frames=10,
            expected_gt=756,
            run_eval=Path(spec["checkpoint"]).is_file()
            if spec.get("checkpoint")
            else False,
        )
        train_d_rows.append(row)
        print(
            f"{key}: status={row['status']} params={row['total_params']} "
            f"AP50={fmt(row['ap50'])} TP={fmt(row['tp'])} FP={fmt(row['fp'])} "
            f"FN={fmt(row['fn'])}",
            flush=True,
        )

    # Deltas on train_d
    ap_a = next(r["ap50"] for r in train_d_rows if r["version"] == "A")
    ap_b = next(r["ap50"] for r in train_d_rows if r["version"] == "B")
    ap_c = next(r["ap50"] for r in train_d_rows if r["version"] == "C")
    ap_c_ft = next(r["ap50"] for r in train_d_rows if r["version"] == "C_ft")
    ap_c_aug = next(r["ap50"] for r in train_d_rows if r["version"] == "C_aug")
    deltas = {
        "B_minus_A_finetune_effect": (None if ap_b is None or ap_a is None else ap_b - ap_a),
        "C_minus_B_shrink_effect": (None if ap_c is None or ap_b is None else ap_c - ap_b),
        "C_ft_minus_C_post_distill_ft_effect": (
            None if ap_c_ft is None or ap_c is None else ap_c_ft - ap_c
        ),
        "C_aug_minus_C": (
            None if ap_c_aug is None or ap_c is None else ap_c_aug - ap_c
        ),
        "C_aug_minus_C_ft": (
            None if ap_c_aug is None or ap_c_ft is None else ap_c_aug - ap_c_ft
        ),
    }

    # --- eval holdout: when B and C exist; include C_ft / C_aug if ready ---
    b_ready = inventory["B"]["status"] == "готово"
    c_ready = inventory["C"]["status"] == "готово"
    c_ft_ready = inventory["C_ft"]["status"] == "готово"
    c_aug_ready = inventory["C_aug"]["status"] == "готово"
    eval_rows = []
    if b_ready and c_ready:
        eval_labels_zip = Path(cfg["train"]["eval_labels_zip"])
        eval_videos = list(cfg["data_splits"]["final_test_videos"])
        eval_items = load_split_items(eval_videos, eval_labels_zip)
        assert len(eval_items) == 31
        assert sum(len(b) for _, b, _ in eval_items) == 83
        eval_keys = ["B", "C"]
        if c_ft_ready:
            eval_keys.append("C_ft")
        if c_aug_ready:
            eval_keys.append("C_aug")
        for key in eval_keys:
            print(f"=== eval / {key} ===", flush=True)
            row = eval_available(
                key,
                VERSIONS[key],
                split="eval",
                items=eval_items,
                expected_frames=31,
                expected_gt=83,
                run_eval=True,
            )
            eval_rows.append(row)
        if not c_ft_ready:
            eval_rows.append(
                {
                    "version": "C_ft",
                    "split": "eval",
                    "status": inventory["C_ft"]["status"],
                    "note": "skipped until C_ft checkpoint exists",
                    "ap50": None,
                }
            )
        if not c_aug_ready:
            eval_rows.append(
                {
                    "version": "C_aug",
                    "split": "eval",
                    "status": inventory["C_aug"]["status"],
                    "note": "skipped until C_aug checkpoint exists",
                    "ap50": None,
                }
            )
    else:
        eval_rows = [
            {
                "version": "B",
                "split": "eval",
                "status": inventory["B"]["status"],
                "note": "skipped until B and C are both fixed",
                "ap50": None,
            },
            {
                "version": "C",
                "split": "eval",
                "status": inventory["C"]["status"],
                "note": "skipped until B and C are both fixed",
                "ap50": None,
            },
            {
                "version": "C_ft",
                "split": "eval",
                "status": inventory["C_ft"]["status"],
                "note": "skipped until B and C are both fixed",
                "ap50": None,
            },
            {
                "version": "C_aug",
                "split": "eval",
                "status": inventory["C_aug"]["status"],
                "note": "skipped until B and C are both fixed",
                "ap50": None,
            },
        ]

    report = {
        "protocol": protocol,
        "inventory": inventory,
        "train_d": {
            "frames": 10,
            "gt_boxes": 756,
            "rows": train_d_rows,
            "deltas_ap50": deltas,
        },
        "eval": {
            "frames": 31,
            "gt_boxes": 83,
            "note": protocol["note_eval_clip"],
            "evaluated": bool(b_ready and c_ready),
            "rows": eval_rows,
        },
        "reproduce": "python compare_abc_checkpoints.py",
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== Inventory ===", flush=True)
    for key, meta in inventory.items():
        print(
            f"{key}: {meta['status']} | params={meta['total_params']} | "
            f"{meta['checkpoint'] or meta.get('path_hint')}",
            flush=True,
        )

    print("\n=== train_d (10 / 756) ===", flush=True)
    print(
        "ver | status | params | AP@0.50 | preds@0.25 | TP | FP | FN | P | R | ckpt",
        flush=True,
    )
    for r in train_d_rows:
        print(
            f"{r['version']} | {r['status']} | {fmt(r['total_params'])} | "
            f"{fmt(r['ap50'])} | {fmt(r['predictions'])} | {fmt(r['tp'])} | "
            f"{fmt(r['fp'])} | {fmt(r['fn'])} | {fmt(r.get('precision'))} | "
            f"{fmt(r.get('recall'))} | {r['checkpoint'] or 'ще не створено'}",
            flush=True,
        )
    print(
        f"Δ AP@0.50  B−A (finetune) = {fmt(deltas['B_minus_A_finetune_effect'])}",
        flush=True,
    )
    print(
        f"Δ AP@0.50  C−B (shrink)   = {fmt(deltas['C_minus_B_shrink_effect'])}",
        flush=True,
    )
    print(
        f"Δ AP@0.50  C_ft−C (post-distill FT) = "
        f"{fmt(deltas['C_ft_minus_C_post_distill_ft_effect'])}",
        flush=True,
    )
    print(
        f"Δ AP@0.50  C_aug−C = {fmt(deltas['C_aug_minus_C'])}",
        flush=True,
    )
    print(
        f"Δ AP@0.50  C_aug−C_ft = {fmt(deltas['C_aug_minus_C_ft'])}",
        flush=True,
    )
    print(
        f"\nProtocol: imgsz={IMGSZ}; AP via ultralytics ap_per_class "
        f"conf>={AP_CONF} nms_iou={NMS_IOU}; op-point conf={WORK_CONF} "
        f"match_iou={MATCH_IOU}; A uses COCO ids {COCO_VEHICLE_IDS}→vehicle",
        flush=True,
    )
    print(f"Wrote {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
