# Engineering Decision Log

Concise record of non-obvious decisions and measured outcomes. Clip tables, setup, and submission narrative live in [`README.md`](README.md). Numbers from [`runs/compare_abc_checkpoints/summary.json`](runs/compare_abc_checkpoints/summary.json) unless noted.

```bash
python compare_abc_checkpoints.py
```

---

## 1. Constraints (met)

| Constraint | Outcome |
| --- | --- |
| Single class `vehicle` | Yes |
| Final detector &lt; 500k params | **C / C_ft / C_aug = 438,250** |
| Autolabel unconstrained | YOLO11x COCO (`yolo11x.pt`, 56.97M) |
| Project clips only | Five aerial Pexels clips; no stationary roadside CCTV ([`runs/clip_audit.json`](runs/clip_audit.json)) |
| Distance bands 0–200 / 200–400 m | Near=`eval`, far=`eval_1` (L=4.5 m, FOV_v=60 deg) — [`distance_bands.json`](runs/compare_abc_checkpoints/distance_bands.json) |

Configs: [`inference_config.json`](inference_config.json), [`detector_config.json`](detector_config.json), [`detector/yolo_vehicle_compact.yaml`](detector/yolo_vehicle_compact.yaml).

---

## 2. Data decisions

- **Sources:** assigned Pexels IDs; no substitutions ([`data/sources.csv`](data/sources.csv)).
- **Sampling:** train_a–d → 10 midpoint frames each; `eval` → 1 frame per occupied second (31); `eval_1` → 10 midpoints for distance bands. Manifest: [`data/frames/manifest.csv`](data/frames/manifest.csv).
- **Split (clip-based):** train a/b/c (30 / 688 GT), val `train_d` (10 / 756 GT), test `eval` (31 / 83 GT). Distance bands: near from `eval` (83 GT), far from `eval_1` (19 in-band of 322). Val denser than train; small N.
- **Eval caveat:** same 31 `eval` frames previously scored an earlier removed non-YOLO compact detector, then reused as A/B/C holdout. `eval_1` is a separate supplemental clip (Pexels 35988419).

---

## 3. Labels

- Autolabel: YOLO11x, `conf=0.15`, `iou=0.45`, `imgsz=1280`; COCO `{2,3,5,7}` → vehicle.
- Development 40 + eval 31 + eval_1 10 frames reviewed in CVAT. Paths under [`data/annotations/`](data/annotations/).
- Export-diff edits (IoU pairing, not CVAT action log): development 641 → 1444 boxes (est. +868 / −65 / fixed 32); eval 17 → 83; eval_1 autolabel 71 → reviewed 322. Main failure mode: missed vehicles in dense aerial frames.

---

## 4. Models

| ID | What | Init / labels | Params | Checkpoint |
| --- | --- | --- | ---: | --- |
| **A** | COCO YOLO11x | Official weights; no project FT | 56,966,176 | [`yolo11x.pt`](yolo11x.pt) |
| **B** | Fine-tuned YOLO11x | From A; reviewed GT 30 frames; `lr0=1e-4`; best epoch **1** (lr=1e-3 run collapsed, archived) | 56,874,931 | [`.../yolo11x_vehicle_finetuned/weights/best.pt`](runs/compare_abc_checkpoints/yolo11x_vehicle_finetuned/weights/best.pt) |
| **C** | Compact student (submission) | Random YAML; hard distill from B preds (`conf=0.25` → **280** boxes); **0** tensors from B | **438,250** | [`.../compact_from_B/weights/best.pt`](runs/compare_abc_checkpoints/compact_from_B/weights/best.pt) |
| **C_ft** | Post-distill FT | From C; reviewed GT 30 frames; `lr0=1e-4`; best epoch **24** | 438,250 | [`.../compact_from_B_ft/weights/best.pt`](runs/compare_abc_checkpoints/compact_from_B_ft/weights/best.pt) |
| **C_aug** | Post-distill FT + offline aug | From C; Albumentations 30→**3000**; `lr0=1e-4`; best epoch **25** | 438,250 | [`.../compact_from_B_aug/weights/best.pt`](runs/compare_abc_checkpoints/compact_from_B_aug/weights/best.pt) |

**Architecture (C family):** [`yolo_vehicle_compact.yaml`](detector/yolo_vehicle_compact.yaml) — scale `n`, backbone through P4, Detect P3+P4, `nc=1`.

**Shared train recipe:** AdamW, seed 42, `imgsz=1280`, geometric Ultralytics augs off. Entrypoint: [`train_abc_models.py`](train_abc_models.py). Aug dataset: [`build_aug_dataset.py`](build_aug_dataset.py) → [`runs/yolo_dataset_aug/`](runs/yolo_dataset_aug/).

**C_aug Albumentations pipeline** (offline, bbox-aware YOLO format; 30 originals + 99 augs each → 3000; val unaugmented). Online Ultralytics augs off during C_aug train (`hsv_v=0`):

| Transform | Settings |
| --- | --- |
| `HorizontalFlip` | `p=0.5` |
| `Affine` | translate ±5% xy; scale 0.9–1.1; rotate ±8°; `p=0.9` |
| `ColorJitter` | brightness/contrast/saturation 0.2; hue 0.05; `p=0.8` |
| `RandomBrightnessContrast` | `p=0.3` |
| `BboxParams` | `format=yolo`; `clip=True`; `min_visibility=0.3`; drop empty-box retries |

**Removed:** TinyVehicleDet (~400k); code/weights deleted after YOLO-only cleanup.

---

## 5. Evaluation protocol

One runner: [`compare_abc_checkpoints.py`](compare_abc_checkpoints.py).

| Item | Value |
| --- | --- |
| Splits | reviewed `train_d` / `eval` |
| AP@0.50 | `ap_per_class`, conf ≥ 0.001, NMS IoU 0.7, imgsz 1280 |
| Op-point | conf 0.25; match IoU ≥ 0.50; greedy 1:1 → TP/FP/FN, P, R |
| Classes | A: COCO ids [2,3,5,7]; others: `nc=1` vehicle |

---

## 6. Results (summary.json)

**train_d** (10 frames, 756 GT)

| Model | AP@0.50 | P@0.25 | R@0.25 |
| --- | ---: | ---: | ---: |
| A | 0.5499 | 0.883 | 0.191 |
| B | 0.4419 | 0.793 | 0.202 |
| C | 0.0017 | 0.013 | 0.007 |
| C_ft | 0.0018 | 0.010 | 0.004 |
| C_aug | 0.0130 | 0.055 | 0.048 |

**eval** (31 frames, 83 GT)

| Model | AP@0.50 | P@0.25 | R@0.25 |
| --- | ---: | ---: | ---: |
| B | 0.0315 | 0.000 | 0.000 |
| C | 0.0009 | 0.006 | 0.012 |
| C_ft | 0.0084 | 0.046 | 0.060 |
| C_aug | 0.0006 | 0.004 | 0.012 |

**Δ AP@0.50 (train_d):** B−A = −0.108; C−B = −0.440; C_ft−C ≈ 0; C_aug−C ≈ +0.011.

**Takeaways**

- Compact C (and follow-ups) are **not** usable detectors on this data.
- C_ft helps modestly on **eval**; barely on train_d.
- C_aug helps **train_d** but not eval (aug does not add new scenes).
- B underperforms A on train_d under this protocol; B’s selected weights are epoch 1.

### Distance bands (near=`eval`, far=`eval_1`)

- Script: [`eval_distance_bands.py`](eval_distance_bands.py); dump: [`distance_bands.json`](runs/compare_abc_checkpoints/distance_bands.json).
- Sources: 0–200 m from reviewed `eval` (83 GT); 200–400 m from reviewed `eval_1` (19 in-band GT).
- **Proxy only:** `d = 4.5 / (h * 2 * tan(30°))` from YOLO box height `h`. Min / median / max are stats over those per-box `d` values. Aerial clips invalidate true roadside range; ~20–194 m on `eval` means box heights ~0.20–0.02 under the assumed FOV/L, **not** surveyed meters.
- Inference ran on **both** clips. Far-column zeros mean **0 predictions** at conf 0.25 on `eval_1`, not a skipped run.
- **FA/min** and **TTFD** not reported: scoring uses sparse reviewed frames (`eval` ≈ 1 frame/s; `eval_1` 10 midpoints), not full-rate video, so those video-rate metrics are not meaningful. Detection rate and precision stay.

Proxy `d` stats:

| Set | n | min | median | max |
| --- | ---: | ---: | ---: | ---: |
| GT `eval` | 83 | 19.8 | 38.2 | 193.8 |
| GT `eval_1` all | 322 | 27.0 | 120.0 | 363.7 |
| GT `eval_1` far-only | 19 | 201.1 | 240.3 | 363.7 |
| C preds@0.25 `eval` / `eval_1` | 172 / 0 | 19.6 / — | 102.6 / — | 614.2 / — |
| C_ft preds@0.25 `eval` / `eval_1` | 108 / 0 | 15.9 / — | 51.4 / — | 604.6 / — |

| Model | Band (source) | Detection rate | Precision |
| --- | --- | ---: | ---: |
| C | 0–200 (`eval`) | 0.012 | 0.006 |
| C | 200–400 (`eval_1`) | 0.000 | — |
| C_ft | 0–200 (`eval`) | 0.060 | 0.056 |
| C_ft | 200–400 (`eval_1`) | 0.000 | — |

Bonus mAP@0.50 over both band GT sets (102 boxes, conf ≥ 0.001): C = 0.0006; C_ft = 0.0066.

---

## 7. Reproduce

```bash
python train_abc_models.py
python train_abc_models.py --only C_ft
python build_aug_dataset.py && python train_abc_models.py --only C_aug
python compare_abc_checkpoints.py
python eval_distance_bands.py
```
