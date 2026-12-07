"""Shared box-matching helpers for YOLO evaluation scripts."""

from __future__ import annotations

IOU_MATCH = 0.50


def xywhn_to_xyxy(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    cx, cy, w, h = box
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def iou_xyxy(a, b) -> float:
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


def match_frame(
    preds: list[tuple[float, float, float, float, float]],
    gts: list[tuple[float, float, float, float]],
    iou_thr: float = IOU_MATCH,
) -> tuple[int, int, int]:
    """preds: (score, cx, cy, w, h); gts: (cx, cy, w, h). Returns TP, FP, FN."""
    order = sorted(range(len(preds)), key=lambda i: preds[i][0], reverse=True)
    matched_gt: set[int] = set()
    tp = 0
    for i in order:
        _, cx, cy, w, h = preds[i]
        pred_xyxy = xywhn_to_xyxy((cx, cy, w, h))
        best_j, best_iou = -1, 0.0
        for j, gt in enumerate(gts):
            if j in matched_gt:
                continue
            score = iou_xyxy(pred_xyxy, xywhn_to_xyxy(gt))
            if score > best_iou:
                best_iou, best_j = score, j
        if best_j >= 0 and best_iou >= iou_thr:
            matched_gt.add(best_j)
            tp += 1
    fp = len(preds) - tp
    fn = len(gts) - tp
    return tp, fp, fn
