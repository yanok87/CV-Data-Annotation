#!/usr/bin/env python3
"""Distance-band metrics for compact models C and C_ft.

Band sources (split by clip):
  0–200 m  ← reviewed eval.mp4
  200–400 m ← reviewed eval_1.mp4

Assumptions (approximate; uncalibrated aerial/highway footage):
  d = L / (h_norm * 2 * tan(FOV_v / 2))
  L = 4.5 m, FOV_v = 60 deg

  python scripts/evaluation/eval_distance_bands.py
"""

from __future__ import annotations

import csv
import json
import math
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

from detector.data import load_yolo_labels_from_zip
from detector.metrics import IOU_MATCH, xywhn_to_xyxy
from detector.ultralytics_io import predict_opts


ROOT = PROJECT_ROOT
OUT = ROOT / "runs" / "compare_abc_checkpoints"
FRAMES = ROOT / "data" / "frames"
MANIFEST = FRAMES / "manifest.csv"

EVAL_ZIP = ROOT / "data" / "annotations" / "reviewed" / "cvat_eval_31_reviewed_yolo.zip"
EVAL1_ZIP = (
    ROOT / "data" / "annotations" / "reviewed" / "cvat_eval_1_10_reviewed_yolo.zip"
)

IMGSZ = 1280
NMS_IOU = 0.7
WORK_CONF = 0.25
AP_CONF = 0.001
MATCH_IOU = IOU_MATCH

L_M = 4.5
FOV_V_DEG = 60.0
NEAR = "0-200"
FAR = "200-400"

BAND_SOURCES = {
    NEAR: {
        "video": "eval.mp4",
        "zip": EVAL_ZIP,
        "expected_frames": 31,
        "source_url": "https://www.pexels.com/video/32179597/",
        "sampling": "first frame per occupied second",
    },
    FAR: {
        "video": "eval_1.mp4",
        "zip": EVAL1_ZIP,
        "expected_frames": 10,
        "source_url": (
            "https://www.pexels.com/video/"
            "aerial-view-of-urban-traffic-on-busy-highway-35988419/"
        ),
        "sampling": "10 equal intervals, middle frame each",
    },
}

MODELS = {
    "C": {
        "title": "Compact from B",
        "checkpoint": OUT / "compact_from_B" / "weights" / "best.pt",
    },
    "C_ft": {
        "title": "Post-distillation FT of C",
        "checkpoint": OUT / "compact_from_B_ft" / "weights" / "best.pt",
    },
}


def device_str() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def distance_m(h_norm: float) -> float:
    if h_norm <= 0:
        return float("inf")
    return L_M / (h_norm * 2.0 * math.tan(math.radians(FOV_V_DEG) / 2.0))


def band_of(d: float) -> str:
    if d <= 200.0:
        return NEAR
    if d <= 400.0:
        return FAR
    return ">400"


@torch.no_grad()
def collect_preds(
    model: YOLO, path: Path, *, conf: float
) -> list[tuple[float, float, float, float, float]]:
    r0 = model.predict(
        **predict_opts(
            source=str(path),
            conf=conf,
            imgsz=IMGSZ,
            iou=NMS_IOU,
            max_det=10000,
        )
    )[0]
    if r0.boxes is None or len(r0.boxes) == 0:
        return []
    h, w = float(r0.orig_shape[0]), float(r0.orig_shape[1])
    xyxy = r0.boxes.xyxy.cpu().numpy()
    scores = r0.boxes.conf.cpu().numpy()
    out: list[tuple[float, float, float, float, float]] = []
    for (x1, y1, x2, y2), score in zip(xyxy, scores):
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        cx = ((x1 + x2) / 2) / w
        cy = ((y1 + y2) / 2) / h
        out.append((float(score), float(cx), float(cy), float(bw), float(bh)))
    return out


def match_pred_to_gt(
    preds: list[tuple[float, float, float, float, float]],
    gts: list[tuple[float, float, float, float]],
) -> list[int]:
    order = sorted(range(len(preds)), key=lambda i: preds[i][0], reverse=True)
    matched_gt: set[int] = set()
    assign = [-1] * len(preds)
    for i in order:
        _, cx, cy, w, h = preds[i]
        pred_xyxy = xywhn_to_xyxy((cx, cy, w, h))
        best_j, best_iou = -1, 0.0
        for j, gt in enumerate(gts):
            if j in matched_gt:
                continue
            score = _iou(pred_xyxy, xywhn_to_xyxy(gt))
            if score > best_iou:
                best_iou, best_j = score, j
        if best_j >= 0 and best_iou >= MATCH_IOU:
            matched_gt.add(best_j)
            assign[i] = best_j
    return assign


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_video_items(video: str, zip_path: Path, expected_frames: int) -> list[dict]:
    labels = load_yolo_labels_from_zip(zip_path)
    items: list[dict] = []
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["video"] != video:
                continue
            rel = Path(row["image"])
            stem = rel.stem
            path = FRAMES / rel
            if not path.is_file():
                raise SystemExit(f"Missing frame: {path}")
            if stem not in labels:
                raise SystemExit(f"Missing label for {stem} in {zip_path}")
            items.append(
                {
                    "path": path,
                    "stem": stem,
                    "boxes": labels[stem],
                    "timestamp_s": float(row["timestamp_s"]),
                    "frame_idx": int(row["frame_idx"]),
                    "video": video,
                }
            )
    items.sort(key=lambda x: x["timestamp_s"])
    if len(items) != expected_frames:
        raise SystemExit(
            f"{video}: expected {expected_frames} frames, found {len(items)}"
        )
    return items


def timeline_s(items: list[dict]) -> float:
    timestamps = [it["timestamp_s"] for it in items]
    span = max(timestamps) - min(timestamps)
    if span > 0:
        return span
    return len(items) / 30.0


def empty_band_stats() -> dict:
    return {
        "gt_boxes": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "detection_rate": None,
        "precision": None,
        "false_alarms_per_min": None,
        "time_to_first_detection_s": None,
    }


def score_band(
    model: YOLO,
    items: list[dict],
    *,
    target_band: str,
    timeline: float,
) -> dict:
    """Score one band on one clip; only GT/FP in target_band count."""
    stats = empty_band_stats()
    first_tp: float | None = None
    other_band_gt = 0

    for item in items:
        gts_all = [
            (float(b[1]), float(b[2]), float(b[3]), float(b[4])) for b in item["boxes"]
        ]
        gt_bands = [band_of(distance_m(g[3])) for g in gts_all]
        keep = [j for j, b in enumerate(gt_bands) if b == target_band]
        other_band_gt += sum(1 for b in gt_bands if b != target_band)
        gts = [gts_all[j] for j in keep]
        stats["gt_boxes"] += len(gts)

        preds = collect_preds(model, item["path"], conf=WORK_CONF)
        # Match against target-band GT only
        assign = match_pred_to_gt(preds, gts)
        matched = {j for j in assign if j >= 0}

        for j in range(len(gts)):
            if j in matched:
                stats["tp"] += 1
                ts = item["timestamp_s"]
                if first_tp is None or ts < first_tp:
                    first_tp = ts
            else:
                stats["fn"] += 1

        for i, pred in enumerate(preds):
            if assign[i] >= 0:
                continue
            _, _, _, _, ph = pred
            if band_of(distance_m(ph)) == target_band:
                stats["fp"] += 1

    tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
    stats["detection_rate"] = (tp / (tp + fn)) if (tp + fn) else None
    stats["precision"] = (tp / (tp + fp)) if (tp + fp) else None
    stats["false_alarms_per_min"] = (fp * 60.0 / timeline) if timeline > 0 else None
    stats["time_to_first_detection_s"] = first_tp
    stats["ignored_gt_other_bands_on_clip"] = other_band_gt
    return stats


def map50_split_sources(
    model: YOLO,
    near_items: list[dict],
    far_items: list[dict],
) -> tuple[float, int]:
    """mAP@0.50 on near-GT from eval + far-GT from eval_1."""
    stats_tp: list[np.ndarray] = []
    stats_conf: list[np.ndarray] = []
    stats_pred_cls: list[np.ndarray] = []
    n_gt = 0

    jobs = (
        (near_items, NEAR),
        (far_items, FAR),
    )
    for items, target_band in jobs:
        for item in items:
            gts_all = [
                (float(b[1]), float(b[2]), float(b[3]), float(b[4]))
                for b in item["boxes"]
            ]
            gts = [
                g
                for g in gts_all
                if band_of(distance_m(g[3])) == target_band
            ]
            n_gt += len(gts)
            preds = collect_preds(model, item["path"], conf=AP_CONF)
            if not preds:
                continue
            pred_xyxy = torch.tensor(
                [xywhn_to_xyxy((cx, cy, w, h)) for _, cx, cy, w, h in preds],
                dtype=torch.float32,
            )
            gt_xyxy = (
                torch.tensor([xywhn_to_xyxy(g) for g in gts], dtype=torch.float32)
                if gts
                else torch.zeros((0, 4))
            )
            confs = np.array([p[0] for p in preds], dtype=np.float64)
            order = np.argsort(-confs)
            matched: set[int] = set()
            tp_i = np.zeros((len(preds), 1), dtype=bool)
            for oi in order:
                if not gts:
                    break
                ious = box_iou(pred_xyxy[oi : oi + 1], gt_xyxy)[0].numpy()
                j = int(ious.argmax()) if len(ious) else -1
                if j >= 0 and ious[j] >= MATCH_IOU and j not in matched:
                    matched.add(j)
                    tp_i[oi, 0] = True
            stats_tp.append(tp_i)
            stats_conf.append(confs)
            stats_pred_cls.append(np.zeros(len(preds), dtype=int))

    if not stats_tp or n_gt == 0:
        return 0.0, n_gt
    tp = np.concatenate(stats_tp, axis=0)
    conf = np.concatenate(stats_conf, axis=0)
    pred_cls = np.concatenate(stats_pred_cls, axis=0)
    target_cls = np.zeros(n_gt, dtype=int)
    (_tp, _fp, _p, _r, _f1, ap, _uniq, *_rest) = ap_per_class(
        tp, conf, pred_cls, target_cls, plot=False, names={0: "vehicle"}
    )
    ap50 = float(ap[0, 0]) if ap.size else 0.0
    return ap50, n_gt


def summarize_distances(distances: list[float]) -> dict:
    """min / p25 / median / p75 / max in meters, plus band counts."""
    if not distances:
        return {
            "n": 0,
            "min_m": None,
            "p25_m": None,
            "median_m": None,
            "p75_m": None,
            "max_m": None,
            "band_counts": {NEAR: 0, FAR: 0, ">400": 0},
        }
    arr = np.asarray(distances, dtype=np.float64)
    qs = np.percentile(arr, [0, 25, 50, 75, 100])
    counts = {NEAR: 0, FAR: 0, ">400": 0}
    for d in arr:
        counts[band_of(float(d))] += 1
    return {
        "n": int(arr.size),
        "min_m": float(qs[0]),
        "p25_m": float(qs[1]),
        "median_m": float(qs[2]),
        "p75_m": float(qs[3]),
        "max_m": float(qs[4]),
        "band_counts": counts,
    }


def gt_distances(items: list[dict], *, band_filter: str | None = None) -> list[float]:
    out: list[float] = []
    for item in items:
        for b in item["boxes"]:
            d = distance_m(float(b[4]))
            if band_filter is None or band_of(d) == band_filter:
                out.append(d)
    return out


def pred_distances(model: YOLO, items: list[dict]) -> list[float]:
    out: list[float] = []
    for item in items:
        for pred in collect_preds(model, item["path"], conf=WORK_CONF):
            out.append(distance_m(pred[4]))
    return out


def band_data_block(band: str, items: list[dict]) -> dict:
    meta = BAND_SOURCES[band]
    ts = [it["timestamp_s"] for it in items]
    n_target = 0
    for item in items:
        for b in item["boxes"]:
            if band_of(distance_m(float(b[4]))) == band:
                n_target += 1
    return {
        "video": meta["video"],
        "source_url": meta["source_url"],
        "reviewed_zip": str(meta["zip"].relative_to(ROOT)),
        "frames": len(items),
        "gt_boxes_in_band": n_target,
        "sampling": meta["sampling"],
        "timestamp_s_span": {
            "min": min(ts),
            "max": max(ts),
            "timeline_s": timeline_s(items),
            "false_alarms_time_base": "FP * 60 / timeline_s on this clip's samples",
        },
    }


def main() -> None:
    for band, meta in BAND_SOURCES.items():
        if not meta["zip"].is_file():
            raise SystemExit(f"Missing reviewed zip for {band}: {meta['zip']}")

    near_items = load_video_items(
        BAND_SOURCES[NEAR]["video"],
        BAND_SOURCES[NEAR]["zip"],
        BAND_SOURCES[NEAR]["expected_frames"],
    )
    far_items = load_video_items(
        BAND_SOURCES[FAR]["video"],
        BAND_SOURCES[FAR]["zip"],
        BAND_SOURCES[FAR]["expected_frames"],
    )
    near_tl = timeline_s(near_items)
    far_tl = timeline_s(far_items)

    near_data = band_data_block(NEAR, near_items)
    far_data = band_data_block(FAR, far_items)
    if near_data["gt_boxes_in_band"] < 1 or far_data["gt_boxes_in_band"] < 1:
        raise SystemExit(
            f"Both bands need GT; near={near_data['gt_boxes_in_band']} "
            f"far={far_data['gt_boxes_in_band']}"
        )

    payload: dict = {
        "data": {
            "band_sources": {
                NEAR: near_data,
                FAR: far_data,
            },
            "both_bands_have_examples": True,
            "note": (
                "0-200 m metrics use eval.mp4 only; 200-400 m metrics use "
                "eval_1.mp4 only (GT outside the target band on that clip ignored). "
                "Inference runs on both clips; empty far-band op-point metrics mean "
                "0 predictions at conf 0.25 on eval_1, not a skipped run."
            ),
        },
        "assumptions": {
            "formula": "d = L / (h_norm * 2 * tan(FOV_v/2))",
            "L_m": L_M,
            "FOV_v_deg": FOV_V_DEG,
            "note": (
                "Approximate pinhole estimate from bbox height; clips are "
                "uncalibrated, not metrically labeled."
            ),
            "bands_m": {"near": "[0, 200]", "far": "(200, 400]"},
        },
        "distance_stats": {
            "unit": "meters",
            "gt": {
                "eval_all": summarize_distances(gt_distances(near_items)),
                "eval_near_band": summarize_distances(
                    gt_distances(near_items, band_filter=NEAR)
                ),
                "eval_1_all": summarize_distances(gt_distances(far_items)),
                "eval_1_far_band": summarize_distances(
                    gt_distances(far_items, band_filter=FAR)
                ),
            },
            "predictions_at_op_point": {},
        },
        "protocol": {
            "imgsz": IMGSZ,
            "op_point_conf": WORK_CONF,
            "ap_conf": AP_CONF,
            "nms_iou": NMS_IOU,
            "match_iou": MATCH_IOU,
            "device": device_str(),
        },
        "models": {},
    }

    for key, meta in MODELS.items():
        ckpt = meta["checkpoint"]
        if not ckpt.is_file():
            raise SystemExit(f"Missing checkpoint {key}: {ckpt}")
        print(f"Scoring {key} ← {ckpt}", flush=True)
        model = YOLO(str(ckpt))
        near_stats = score_band(
            model, near_items, target_band=NEAR, timeline=near_tl
        )
        far_stats = score_band(
            model, far_items, target_band=FAR, timeline=far_tl
        )
        ap50, n_gt = map50_split_sources(model, near_items, far_items)
        pred_near = summarize_distances(pred_distances(model, near_items))
        pred_far = summarize_distances(pred_distances(model, far_items))
        payload["distance_stats"]["predictions_at_op_point"][key] = {
            "eval": pred_near,
            "eval_1": pred_far,
        }
        payload["models"][key] = {
            "title": meta["title"],
            "checkpoint": str(ckpt.relative_to(ROOT)),
            "bands": {NEAR: near_stats, FAR: far_stats},
            "map50_both_bands_split_sources": ap50,
            "gt_boxes_both_bands": n_gt,
            "inference_note": (
                "Ran on eval and eval_1 at conf 0.25; "
                f"eval preds={pred_near['n']}, eval_1 preds={pred_far['n']}."
            ),
        }
        print(
            f"  {key} near DR={near_stats['detection_rate']} "
            f"P={near_stats['precision']} FA/min={near_stats['false_alarms_per_min']} "
            f"TTFD={near_stats['time_to_first_detection_s']}",
            flush=True,
        )
        print(
            f"  {key} far  DR={far_stats['detection_rate']} "
            f"P={far_stats['precision']} FA/min={far_stats['false_alarms_per_min']} "
            f"TTFD={far_stats['time_to_first_detection_s']}",
            flush=True,
        )
        print(f"  {key} mAP@0.50 (split sources)={ap50}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "distance_bands.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
