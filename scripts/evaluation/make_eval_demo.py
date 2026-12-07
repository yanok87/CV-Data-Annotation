#!/usr/bin/env python3
"""Build eval submission demos: GT+pred overlays and a short C video.

Writes under artifacts/eval_demo/:
  overlays/*.jpg  — reviewed GT (green) + C preds (red), conf 0.25
  eval_c_demo.mp4 — C on eval.mp4 (downscaled, every 2nd frame)

  python scripts/evaluation/make_eval_demo.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
from detector.paths import PROJECT_ROOT

from detector.data import load_yolo_labels_from_zip
from detector.metrics import xywhn_to_xyxy
from detector.ultralytics_io import predict_opts


ROOT = PROJECT_ROOT
OUT = ROOT / "artifacts" / "eval_demo"
OVERLAYS = OUT / "overlays"
CKPT = ROOT / "runs" / "compare_abc_checkpoints" / "compact_from_B" / "weights" / "best.pt"
EVAL_ZIP = ROOT / "data" / "annotations" / "reviewed" / "cvat_eval_31_reviewed_yolo.zip"
FRAMES = ROOT / "data" / "frames"
MANIFEST = FRAMES / "manifest.csv"
EVAL_VIDEO = ROOT / "data" / "raw" / "eval.mp4"

IMGSZ = 1280
CONF = 0.25
NMS_IOU = 0.7
N_OVERLAYS = 6
VIDEO_SCALE = 0.35
VIDEO_STRIDE = 2  # keep every 2nd frame
GT_COLOR = (0, 200, 0)
PRED_COLOR = (0, 0, 255)


def draw_xywhn(
    img: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    color: tuple[int, int, int],
    label: str | None = None,
) -> None:
    h, w = img.shape[:2]
    for cx, cy, bw, bh in boxes:
        x1, y1, x2, y2 = xywhn_to_xyxy((cx, cy, bw, bh))
        p1 = (int(x1 * w), int(y1 * h))
        p2 = (int(x2 * w), int(y2 * h))
        cv2.rectangle(img, p1, p2, color, 2)
        if label:
            cv2.putText(
                img, label, (p1[0], max(12, p1[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )


def load_eval_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["video"] == "eval.mp4":
                rows.append(row)
    rows.sort(key=lambda r: float(r["timestamp_s"]))
    return rows


def make_overlays(model: YOLO) -> list[Path]:
    labels = load_yolo_labels_from_zip(EVAL_ZIP)
    rows = load_eval_rows()
    if len(rows) < N_OVERLAYS:
        raise SystemExit(f"Need ≥{N_OVERLAYS} eval frames, found {len(rows)}")
    # Spread across the clip
    idxs = [int(round(i * (len(rows) - 1) / (N_OVERLAYS - 1))) for i in range(N_OVERLAYS)]
    OVERLAYS.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for i, ri in enumerate(idxs):
        row = rows[ri]
        rel = Path(row["image"])
        path = FRAMES / rel
        stem = rel.stem
        img = cv2.imread(str(path))
        if img is None:
            raise SystemExit(f"Cannot read {path}")
        gts = []
        if stem in labels:
            for b in labels[stem]:
                gts.append((float(b[1]), float(b[2]), float(b[3]), float(b[4])))
        draw_xywhn(img, gts, GT_COLOR, "GT")

        r0 = model.predict(
            **predict_opts(source=str(path), conf=CONF, imgsz=IMGSZ, iou=NMS_IOU)
        )[0]
        preds = []
        if r0.boxes is not None and len(r0.boxes):
            H, W = float(r0.orig_shape[0]), float(r0.orig_shape[1])
            for (x1, y1, x2, y2) in r0.boxes.xyxy.cpu().numpy():
                bw = (x2 - x1) / W
                bh = (y2 - y1) / H
                cx = ((x1 + x2) / 2) / W
                cy = ((y1 + y2) / 2) / H
                preds.append((float(cx), float(cy), float(bw), float(bh)))
        draw_xywhn(img, preds, PRED_COLOR, "C")

        cv2.putText(
            img,
            f"C conf>={CONF}  GT=green  pred=red  t={row['timestamp_s']}s",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        out = OVERLAYS / f"overlay_{i:02d}_{stem}.jpg"
        cv2.imwrite(str(out), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        written.append(out)
        print(f"wrote {out}  gt={len(gts)} pred={len(preds)}", flush=True)
    return written


def make_video(model: YOLO) -> Path:
    if not EVAL_VIDEO.is_file():
        raise SystemExit(f"Missing {EVAL_VIDEO}")
    cap = cv2.VideoCapture(str(EVAL_VIDEO))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {EVAL_VIDEO}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w = max(2, int(w * VIDEO_SCALE) // 2 * 2)
    out_h = max(2, int(h * VIDEO_SCALE) // 2 * 2)
    out_fps = max(1.0, fps / VIDEO_STRIDE)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "eval_c_demo.mp4"
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        out_fps,
        (out_w, out_h),
    )
    idx = 0
    kept = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % VIDEO_STRIDE != 0:
                idx += 1
                continue
            r0 = model.predict(
                **predict_opts(source=frame, conf=CONF, imgsz=IMGSZ, iou=NMS_IOU)
            )[0]
            plotted = r0.plot()  # BGR with boxes
            small = cv2.resize(plotted, (out_w, out_h), interpolation=cv2.INTER_AREA)
            cv2.putText(
                small,
                f"C conf>={CONF}",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(small)
            kept += 1
            idx += 1
            if kept % 30 == 0:
                print(f"video frames written: {kept}", flush=True)
    finally:
        cap.release()
        writer.release()
    print(f"wrote {out_path} ({kept} frames @ {out_fps:.2f} fps)", flush=True)
    return out_path


def main() -> None:
    if not CKPT.is_file():
        raise SystemExit(f"Missing checkpoint {CKPT}")
    if not EVAL_ZIP.is_file():
        raise SystemExit(f"Missing {EVAL_ZIP}")
    print(f"Loading {CKPT}", flush=True)
    model = YOLO(str(CKPT))
    make_overlays(model)
    make_video(model)
    print(f"done → {OUT}", flush=True)


if __name__ == "__main__":
    main()
