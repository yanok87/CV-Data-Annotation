# Engineering Decision Log

This note explains the **why** behind the README: the choices I made, and what the numbers showed. Clip tables and the short submission story stay in [`README.md`](README.md). Scores come from [`runs/compare_abc_checkpoints/summary.json`](runs/compare_abc_checkpoints/summary.json) unless I say otherwise.

```bash
python scripts/evaluation/compare_abc_checkpoints.py
```

---

## 1. What the assignment forced

I needed a single-class **vehicle** detector that ships under **500,000** parameters, built only on the project’s aerial Pexels clips (no VisDrone-style ready datasets, no roadside CCTV). Autolabeling had no size limit, so I used a large YOLO11x for drafts and as a teacher. The compact family that fits the budget is **C / C_ft / C_aug at 438,250** params. The assignment also asks for near / far distance bands (0–200 m and 200–400 m), which pushed me to add a second holdout clip when `eval` alone had no far boxes — details in §7.

Configs used throughout: [`configs/inference_config.json`](configs/inference_config.json), [`configs/detector_config.json`](configs/detector_config.json), [`src/detector/yolo_vehicle_compact.yaml`](src/detector/yolo_vehicle_compact.yaml).

---

## 2. Data: clips, frames, and splits

I kept the assigned Pexels IDs with no swaps ([`data/sources.csv`](data/sources.csv)). Labeling every video frame was unrealistic for this timeline, so I sampled lightly and recorded everything in [`data/frames/manifest.csv`](data/frames/manifest.csv):

- train_a–d → 10 midpoint frames each;
- `eval` → about one frame per second (31 frames);
- `eval_1` → 10 midpoints (added later for the far band).

I split by **clip**, not by random frames, so the same road view does not leak across train and test: **train** = a/b/c (30 frames, 688 boxes), **val** = `train_d` (10 frames, 756 boxes), **test** = `eval` (31 frames, 83 boxes). That makes validation denser than train and the whole set very small — useful for iteration, weak for strong claims.

---

## 3. Labels: draft, then fix by hand

I started from YOLO11x COCO boxes (`conf=0.15`, `iou=0.45`, `imgsz=1280`), mapped car / motorcycle / bus / truck → `vehicle`, and corrected everything in CVAT (development 40 + eval 31 + eval_1 10 frames). Files live under [`data/annotations/`](data/annotations/).

Comparing initial vs reviewed boxes by IoU (not a CVAT click log) shows the main failure mode: the autolabeler **missed** cars in dense aerial scenes. Development went from 641 → 1444 boxes (about +868 / −65 / fixed 32). Eval went 17 → 83. Eval_1 went 71 → 322. So most of the human work was adding boxes, not deleting false alarms.

---

## 4. Models: A teaches, B adapts, C must fit the size cap

The story is linear:

1. **A** — official COCO YOLO11x (~57M). Strong baseline and autolabeler, but far too big to ship.
2. **B** — same YOLO11x fine-tuned on the 30 reviewed train frames so the teacher knows this aerial look. Best weights landed at **epoch 1** (a higher learning-rate run collapsed and was archived).
3. **C** — the submission model. Compact yaml under 500k, random init (YOLO11x weight tensors do not transfer into this shape), trained by hard distillation from B’s boxes on train_a/b/c at conf 0.25 (**280** teacher boxes). **438,250** params.
4. **C_ft** / **C_aug** — optional follow-ups: fine-tune C on reviewed GT, or on an Albumentations-expanded set (~3000 images), to see if the small net can recover. They are side experiments, not the official ship.

| ID | Role | Params | Checkpoint |
| --- | --- | ---: | --- |
| **A** | COCO YOLO11x baseline / autolabel | 56,966,176 | [`src/detector/yolo11x.pt`](src/detector/yolo11x.pt) |
| **B** | Fine-tuned teacher on reviewed train GT | 56,874,931 | [`.../yolo11x_vehicle_finetuned/weights/best.pt`](runs/compare_abc_checkpoints/yolo11x_vehicle_finetuned/weights/best.pt) |
| **C** | Compact student (ship) | **438,250** | [`.../compact_from_B/weights/best.pt`](runs/compare_abc_checkpoints/compact_from_B/weights/best.pt) |
| **C_ft** | Post-distill FT on reviewed GT | 438,250 | [`.../compact_from_B_ft/weights/best.pt`](runs/compare_abc_checkpoints/compact_from_B_ft/weights/best.pt) |
| **C_aug** | Post-distill FT on offline aug (~3000) | 438,250 | [`.../compact_from_B_aug/weights/best.pt`](runs/compare_abc_checkpoints/compact_from_B_aug/weights/best.pt) |

Architecture for the C family: [`yolo_vehicle_compact.yaml`](src/detector/yolo_vehicle_compact.yaml) (nano-scale, backbone through P4, Detect on P3+P4, one class). Shared train settings: AdamW, seed 42, `imgsz=1280`, geometric Ultralytics augs off. Entry: [`scripts/training/train_abc_models.py`](scripts/training/train_abc_models.py). Aug dataset: [`scripts/training/build_aug_dataset.py`](scripts/training/build_aug_dataset.py) → flips, small affine moves, color jitter, brightness/contrast (bbox-aware; empty-box retries dropped).

---

## 5. How I scored

One script does the comparison: [`scripts/evaluation/compare_abc_checkpoints.py`](scripts/evaluation/compare_abc_checkpoints.py). I look at reviewed `train_d` while tuning, and at `eval` only after the fact. AP@0.50 uses a low conf floor (0.001) with NMS 0.7. The working point for precision / recall is **conf 0.25**, matching boxes at IoU ≥ 0.50 (greedy by score). Model A still speaks COCO class ids; B and the C family use a single `vehicle` class. Checkpoint length and conf were chosen on train + `train_d` only.

---

## 6. What the numbers say

**Validation `train_d`** (10 frames, 756 GT)

| Model | AP@0.50 | P@0.25 | R@0.25 |
| --- | ---: | ---: | ---: |
| A | 0.5499 | 0.883 | 0.191 |
| B | 0.4419 | 0.793 | 0.202 |
| C | 0.0017 | 0.013 | 0.007 |
| C_ft | 0.0018 | 0.010 | 0.004 |
| C_aug | 0.0130 | 0.055 | 0.048 |

**Holdout `eval`** (31 frames, 83 GT)

| Model | AP@0.50 | P@0.25 | R@0.25 |
| --- | ---: | ---: | ---: |
| B | 0.0315 | 0.000 | 0.000 |
| C | 0.0009 | 0.006 | 0.012 |
| C_ft | 0.0084 | 0.046 | 0.060 |
| C_aug | 0.0006 | 0.004 | 0.012 |

On `train_d`, AP@0.50 drops from A→B (−0.108) and collapses from B→C (−0.440). C_ft barely moves C; C_aug gains about +0.011 over C on val. Reading that together: when size is unlimited, a big YOLO still works; under the 500k cap, **C is not a usable detector** on this data. Fine-tuning C on the same tiny GT (C_ft) helps a little on the holdout, barely on val. Expanding with offline aug (C_aug) makes val look better but does not help eval — aug reshuffles the same 30 frames; it does not add new scenes. B trailing A on val fits the early-stopped epoch-1 weights.

---

## 7. Distance bands

The assignment wants metrics in 0–200 m and 200–400 m. On aerial Pexels video I do not have surveyed camera height, so I use a **proxy** from box height: assume a 4.5 m object and a 60° vertical field of view, then `d = 4.5 / (h · 2 · tan(30°))`. Those “meters” only reflect how large the box is under that assumption — not real roadside range. Under that proxy, reviewed `eval` boxes sit mostly in the near band (83 GT); almost none were far. So I added `eval_1` and took its 19 in-band far boxes (of 322 reviewed). Script: [`scripts/evaluation/eval_distance_bands.py`](scripts/evaluation/eval_distance_bands.py); dump: [`distance_bands.json`](runs/compare_abc_checkpoints/distance_bands.json).

I report **detection rate** and **precision** only. False alarms / min and time to first detection need full-rate video timing; here labels are sparse frames (`eval` ≈ 1/s, `eval_1` 10 midpoints), so those two metrics are not meaningful.

| Model | Band (source) | Detection rate | Precision |
| --- | --- | ---: | ---: |
| C | 0–200 (`eval`) | 0.012 | 0.006 |
| C | 200–400 (`eval_1`) | 0.000 | — |
| C_ft | 0–200 (`eval`) | 0.060 | 0.056 |
| C_ft | 200–400 (`eval_1`) | 0.000 | — |

Inference ran on both clips. Far-column zeros mean **no boxes at conf 0.25** on `eval_1`, not a skipped run. Bonus mAP@0.50 over both band GT sets together (102 boxes, conf ≥ 0.001): C = 0.0006; C_ft = 0.0066.

---

## 8. Reproduce

```bash
python scripts/training/train_abc_models.py
python scripts/training/train_abc_models.py --only C_ft
python scripts/training/build_aug_dataset.py && python scripts/training/train_abc_models.py --only C_aug
python scripts/evaluation/compare_abc_checkpoints.py
python scripts/evaluation/eval_distance_bands.py
```
