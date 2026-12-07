# Road Traffic Detection

I built a small single-class **vehicle** detector for short Pexels traffic clips. Big YOLO models were only used to draft labels and as teachers. The model I **ship** is compact **C** (**438,250** parameters) — under the 500k limit. **There is no good final detector here:** C meets the size rule, but it is not usable in practice. On the held-out eval clip at conf 0.25 it almost never finds real cars correctly (recall ≈ 0.01) and mostly outputs false boxes.

Longer notes and side experiments: [Engineering Decision Log](ENGINEERING_DECISION_LOG.md).

## 1. Data

| Clip | Source | Size | FPS | Length (s) |
| --- | --- | --- | ---: | ---: |
| `train_a.mp4` | [Pexels 8968356](https://www.pexels.com/video/8968356/) | 1920×1080 | 29.97 | 19.2 |
| `train_b.mp4` | [Pexels 5382494](https://www.pexels.com/video/5382494/) | 3840×2160 | 24.00 | 31.3 |
| `train_c.mp4` | [Pexels 8457857](https://www.pexels.com/video/8457857/) | 3840×2160 | 23.98 | 16.9 |
| `train_d.mp4` | [Pexels 3405804](https://www.pexels.com/video/3405804/) | 3840×2160 | 29.97 | 24.5 |
| `eval.mp4` | [Pexels 32179597](https://www.pexels.com/video/32179597/) | 2160×3840 | 30.00 | 30.6 |
| `eval_1.mp4` | [Pexels 35988419](https://www.pexels.com/video/aerial-view-of-urban-traffic-on-busy-highway-35988419/) | 2160×3840 | 29.97 | 31.6 |

Lists: [`data/sources.csv`](data/sources.csv), [`data/video_metadata.csv`](data/video_metadata.csv). No clip swaps.

**How I sampled frames** ([`scripts/data_prep/extract_frames.py`](scripts/data_prep/extract_frames.py)): train clips — 10 midpoints each; `eval` — about one frame per second (31); `eval_1` — 10 midpoints (for the far distance band). See [`data/frames/manifest.csv`](data/frames/manifest.csv).

| Split | Clips | Frames | Reviewed boxes |
| --- | --- | ---: | ---: |
| Train | a, b, c | 30 | 688 |
| Validation | d | 10 | 756 |
| Test | eval | 31 | 83 |
| Distance near | eval | 31 | 83 |
| Distance far | eval_1 | 10 | 19 in-band (of 322) |

All clips are aerial / highway Pexels video. No VisDrone-style ready aerial datasets.

## 2. Labels

- One class: `vehicle`.
- Start from YOLO11x COCO boxes (`conf=0.15`, `imgsz=1280`), map car/motorcycle/bus/truck → vehicle, then fix in CVAT.
- Reviewed zips live under [`data/annotations/reviewed/`](data/annotations/reviewed/).

| Set | Initial | Reviewed | Added* | Removed* | Fixed* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development (40) | 641 | 1444 | 868 | 65 | 32 |
| Eval (31) | 17 | 83 | 66 | 0 | 0 |
| Eval_1 (10) | 71 | 322 | 262 | 11 | 5 |

\*Rough counts from pairing boxes by IoU (not a CVAT click log).

The autolabeler often **missed** cars in dense scenes (lots of adds). On `train_c` I also removed some false positives.

**Eval frames with reviewed GT (green) and C predictions (red):**

![eval overlay sample 1](artifacts/eval_demo/overlays/overlay_01_eval_000006000000.jpg)

![eval overlay sample 2](artifacts/eval_demo/overlays/overlay_03_eval_000018000000.jpg)

![eval overlay sample 3](artifacts/eval_demo/overlays/overlay_05_eval_000030000000.jpg)

## 3. Training

I trained five checkpoints on the same project data:

| Model | Role | Params |
| --- | --- | ---: |
| **A** | COCO YOLO11x, no project fine-tune — labeling / baseline | ~57M |
| **B** | YOLO11x fine-tuned on reviewed train GT — teacher for distillation | ~57M |
| **C** | Compact student (YOLO11n-scale yaml, backbone through P4, Detect on P3+P4), hard-distilled from B | **438,250** |
| **C_ft** | Optional post-distill fine-tune of C on reviewed GT | 438,250 |
| **C_aug** | Optional post-distill fine-tune of C on Albumentations-expanded GT (~3000 images) | 438,250 |

Recipes, epochs, and deltas: [Engineering Decision Log](ENGINEERING_DECISION_LOG.md).

**Validation `train_d`** (used while choosing settings; not the holdout):

| Model | Params | AP@0.50 | P @0.25 | R @0.25 |
| --- | ---: | ---: | ---: | ---: |
| A COCO YOLO11x | 56.97M | 0.5499 | 0.883 | 0.191 |
| B fine-tuned YOLO11x | 56.87M | 0.4419 | 0.793 | 0.202 |
| C compact (ship) | 0.44M | 0.0017 | 0.013 | 0.007 |
| C_ft (optional) | 0.44M | 0.0018 | 0.010 | 0.004 |
| C_aug (optional) | 0.44M | 0.0130 | 0.055 | 0.048 |

### Why I ship model C

The assignment needs a detector with **fewer than 500,000 parameters**. **A** and **B** are ~57M — useful for labeling and teaching, not for shipping. **C** is the A→B→C compact line that meets the size rule. I do **not** claim it is the most accurate network I tried: **C_ft** / **C_aug** can look a bit better on some splits, but they stay side experiments. Checkpoint, train length, and conf **0.25** were set using **train + validation `train_d` only**; `eval` / `eval_1` are for measuring after the fact.

Under the size cap, C fails as a real detector. Bigger YOLO still works much better when allowed. I ship C only because it is the required compact line — not because it works well.

| Item | Value |
| --- | --- |
| Architecture | [`src/detector/yolo_vehicle_compact.yaml`](src/detector/yolo_vehicle_compact.yaml) |
| Init | Random (nothing useful transferred from YOLO11x shapes) |
| Teacher | B hard boxes on train_a/b/c at conf 0.25 → 280 boxes |
| Params | **438,250** |
| Train settings | imgsz 1280, 40 epochs, batch 1, AdamW, seed 42 |
| Weights | [`artifacts/weights/compact_from_B_best.pt`](artifacts/weights/compact_from_B_best.pt) |

```bash
python3.11 -m venv .venv311 && source .venv311/bin/activate
pip install -r configs/requirements.txt
pip install -e .
python scripts/training/train_abc_models.py          # B then C
python scripts/evaluation/compare_abc_checkpoints.py
python scripts/evaluation/eval_distance_bands.py
python scripts/evaluation/make_eval_demo.py
```

Optional: `python scripts/training/train_abc_models.py --only C_ft` or build aug data then `--only C_aug`. Details in the decision log.

## 4. Evaluation setup

| Item | Setting |
| --- | --- |
| Val / test | `train_d` / `eval` (label + score only; not for picking the ship checkpoint) |
| Matching | IoU ≥ 0.50, greedy by score |
| AP@0.50 | conf ≥ 0.001, NMS 0.7, imgsz 1280 |
| Working point | conf 0.25 → precision / recall |
| Distance near | `eval` (83 boxes) |
| Distance far | `eval_1` (19 boxes); I added this clip because eval alone had no far band |
| Distance formula | proxy from box height: `d = 4.5 / (h * 2 * tan(30°))` — **not** real surveyed meters on aerial video |

## 5. Results

Full dump: [`runs/compare_abc_checkpoints/summary.json`](runs/compare_abc_checkpoints/summary.json).

**C on eval (conf 0.25):** AP@0.50 = 0.0009; TP = 1; FP = 171; FN = 82; P = 0.006; R = 0.012.

### Distance bands (conf 0.25)

Near = `eval`, far = `eval_1`. Full numbers: [`distance_bands.json`](runs/compare_abc_checkpoints/distance_bands.json).

**Model C**

| Metric | 0–200 m (`eval`) | 200–400 m (`eval_1`) |
| --- | --- | --- |
| Detection rate | 0.012 | 0.000 |
| Precision | 0.006 | — (0 preds) |

**Model C_ft** (optional)

| Metric | 0–200 m (`eval`) | 200–400 m (`eval_1`) |
| --- | --- | --- |
| Detection rate | 0.060 | 0.000 |
| Precision | 0.056 | — (0 preds) |

**False alarms / min** and **time to first detection** are not reported. Bands are scored on sparse reviewed frames (`eval` ≈ 1 frame/s; `eval_1` 10 midpoints), not full-rate video, so a true alarms/min rate and a continuous TTFD are not meaningful here. Detection rate and precision use the same sampled GT.

On `eval_1`, both C and C_ft output **zero** boxes at conf 0.25 (inference did run).

**Demo / weights:** [`artifacts/weights/compact_from_B_best.pt`](artifacts/weights/compact_from_B_best.pt); overlays above; local video [`artifacts/eval_demo/eval_c_demo.mp4`](artifacts/eval_demo/eval_c_demo.mp4); [Google Drive video](https://drive.google.com/file/d/17p_B77WaE7I1LXt2ovRrs0ONqgNlKlmh/view?usp=sharing).

## 6. What next

**Bottom line:** this project did **not** produce a usable vehicle detector under 500k params. Model C is what I ship for the size rule; it is not good enough to use.

- For **real meters** in the distance bands, film a roadside clip with known camera geometry. The current formula only guesses distance from box size on aerial video.
- To give the small model a real chance later: label more frames carefully, train a stronger teacher (B) before distilling, or start the compact net from better weights than random. Right now, at conf 0.25, C almost never finds cars correctly.

**AI help:** Cursor agents helped with scripts, wiring, cleanup, and drafting docs. Numbers come from runs saved as JSON/CSV, not invented by the model.

### Setup

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r configs/requirements.txt
pip install -e .
```

Python **3.11.15**; pins in [`configs/requirements.txt`](configs/requirements.txt). Fresh venv install was smoke-tested; full scoring still needs local frames, reviewed labels, and weights.
