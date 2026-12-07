"""Detect vehicles and write versioned YOLO 1.1 labels under data/annotations/initial/.

Preserves original images. Empty label files mean confirmed zero detections.

From the repository root (venv active):

  python scripts/data_prep/detect_vehicles.py --manifest data/frames/manifest.csv --split train --no-cvat-package
  python scripts/data_prep/detect_vehicles.py --manifest data/frames/manifest.csv --split eval --no-cvat-package
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import ultralytics
from ultralytics import YOLO

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
from detector.paths import PROJECT_ROOT
from detector.ultralytics_io import predict_opts

ROOT = PROJECT_ROOT
CONFIG_PATH = ROOT / "configs" / "inference_config.json"
INITIAL_DIR = ROOT / "data" / "annotations" / "initial"
RUNS_LOG_PATH = INITIAL_DIR / "autolabel_runs.json"
ANNOTATIONS_DIR = ROOT / "data" / "annotations"
LABELS_DIR = INITIAL_DIR / "labels"
CVAT_DIR = INITIAL_DIR / "cvat_yolo11"
REVIEW_STATUS_PATH = ANNOTATIONS_DIR / "review_status.csv"
SAMPLED_FRAMES_DIR = ROOT / "data" / "frames"
SAMPLED_MANIFEST = SAMPLED_FRAMES_DIR / "manifest.csv"

# Knobs that must stay identical across train/eval autolabel runs.
KNOB_KEYS = (
    "weights",
    "conf",
    "iou",
    "imgsz",
    "coco_vehicle_class_ids",
    "export_class_id",
    "export_class_name",
)

REVIEW_STATUS_FIELDS = [
    "image_key",
    "split",
    "status",
    "source_image",
    "initial_label",
]


def load_config() -> dict:
    if not CONFIG_PATH.is_file():
        raise SystemExit(f"Missing {CONFIG_PATH}")
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def resolve_device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def write_label_file(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def detect_image(model: YOLO, image: Path, device: str, config: dict) -> list[str]:
    results = model.predict(
        **predict_opts(
            source=str(image),
            classes=list(config["coco_vehicle_class_ids"]),
            conf=float(config["conf"]),
            iou=float(config["iou"]),
            imgsz=int(config["imgsz"]),
            device=device,
        )
    )
    lines: list[str] = []
    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        class_id = int(config["export_class_id"])
        for xywhn in boxes.xywhn.cpu().tolist():
            cx, cy, w, h = xywhn
            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def image_key_for(image: Path) -> str:
    resolved = image.resolve()
    data_root = (ROOT / "data").resolve()
    try:
        return resolved.relative_to(data_root).as_posix()
    except ValueError as exc:
        raise SystemExit(f"Image must be under data/: {image}") from exc


def label_path_for(image: Path) -> Path:
    return LABELS_DIR / Path(image_key_for(image)).with_suffix(".txt")


def infer_split(image: Path, frames_root: Path | None) -> str:
    key = image_key_for(image)
    if "/eval/" in f"/{key}" or key.startswith("frames/eval"):
        return "eval"
    if key.startswith("frames/train/") or "/train/" in f"/{key}":
        return "train"
    if frames_root is not None and "eval" in frames_root.as_posix():
        return "eval"
    return "train"


def load_review_status() -> dict[str, dict[str, str]]:
    if not REVIEW_STATUS_PATH.is_file():
        return {}
    with REVIEW_STATUS_PATH.open(encoding="utf-8", newline="") as handle:
        return {row["image_key"]: row for row in csv.DictReader(handle)}


def save_review_status(rows_by_key: dict[str, dict[str, str]]) -> None:
    REVIEW_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REVIEW_STATUS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_STATUS_FIELDS)
        writer.writeheader()
        for key in sorted(rows_by_key):
            writer.writerow(rows_by_key[key])


def upsert_pending(
    rows_by_key: dict[str, dict[str, str]],
    image: Path,
    label_path: Path,
    split: str,
) -> None:
    key = image_key_for(image)
    existing = rows_by_key.get(key)
    status = existing["status"] if existing and existing["status"] == "reviewed" else "pending"
    rows_by_key[key] = {
        "image_key": key,
        "split": split,
        "status": status,
        "source_image": image.as_posix(),
        "initial_label": label_path.as_posix(),
    }


def rebuild_cvat_package(processed: list[tuple[Path, Path]], config: dict) -> None:
    if CVAT_DIR.exists():
        shutil.rmtree(CVAT_DIR)
    obj_train = CVAT_DIR / "obj_train_data"
    obj_train.mkdir(parents=True)

    (CVAT_DIR / "obj.names").write_text(
        f"{config['export_class_name']}\n", encoding="utf-8"
    )
    (CVAT_DIR / "obj.data").write_text(
        "\n".join(
            [
                "classes = 1",
                "names = obj.names",
                "train = train.txt",
                "backup = backup/",
                "",
            ]
        ),
        encoding="utf-8",
    )

    train_lines: list[str] = []
    seen: set[str] = set()
    for image, label_path in processed:
        stem = image.stem
        if stem in seen:
            raise SystemExit(
                f"Duplicate image basename {image.name!r}; CVAT YOLO 1.1 needs unique names."
            )
        seen.add(stem)
        shutil.copy2(label_path, obj_train / f"{stem}.txt")
        train_lines.append(f"obj_train_data/{image.name}")

    (CVAT_DIR / "train.txt").write_text(
        "\n".join(train_lines) + ("\n" if train_lines else ""),
        encoding="utf-8",
    )


def list_images_from_manifest(
    manifest: Path, *, split: str | None = None
) -> tuple[Path, list[Path]]:
    if not manifest.is_file():
        raise SystemExit(f"Missing manifest: {manifest}")
    frames_root = manifest.parent
    images: list[Path] = []
    with manifest.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if split is not None and row.get("split") != split:
                continue
            path = frames_root / row["image"]
            if not path.is_file():
                raise SystemExit(f"Manifest image not found: {path}")
            images.append(path)
    if not images:
        raise SystemExit(f"No images listed in {manifest}" + (f" for split={split}" if split else ""))
    return frames_root, images


def load_runs_log() -> dict:
    if not RUNS_LOG_PATH.is_file():
        return {"runs": []}
    data = json.loads(RUNS_LOG_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
        raise SystemExit(f"Invalid runs log: {RUNS_LOG_PATH}")
    return data


def latest_run(split: str) -> dict | None:
    runs = [r for r in load_runs_log()["runs"] if r.get("split") == split]
    return runs[-1] if runs else None


def assert_matches_train_run(config: dict, device: str) -> None:
    """Eval runs must reuse the knobs from the recorded train autolabel."""
    recorded = latest_run("train")
    if recorded is None:
        return
    for key in KNOB_KEYS:
        expected = recorded.get(key)
        actual = config[key]
        if expected is not None and actual != expected:
            raise SystemExit(
                f"Config {key}={actual!r} does not match train run {expected!r} "
                f"in {RUNS_LOG_PATH}"
            )
    expected_ver = recorded.get("ultralytics_version")
    if expected_ver and expected_ver != ultralytics.__version__:
        raise SystemExit(
            f"ultralytics {ultralytics.__version__!r} does not match train run "
            f"{expected_ver!r} in {RUNS_LOG_PATH}"
        )
    if recorded.get("device") and recorded["device"] != device:
        print(
            f"Warning: device={device} (train run used {recorded['device']})",
            flush=True,
        )


def append_run_metadata(
    config: dict, device: str, weights_path: Path, *, split: str
) -> None:
    """Append one provenance record; does not replace inference_config.json."""
    RUNS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = load_runs_log()
    # Replace prior entry for the same split so the file stays a short audit trail.
    log["runs"] = [r for r in log["runs"] if r.get("split") != split]
    entry = {
        "split": split,
        "ultralytics_version": ultralytics.__version__,
        "weights_resolved": str(weights_path.resolve()),
        "device": device,
        **{k: config[k] for k in KNOB_KEYS},
    }
    log["runs"].append(entry)
    # Stable order: train then eval then any others.
    order = {"train": 0, "eval": 1}
    log["runs"].sort(key=lambda r: (order.get(r.get("split", ""), 99), r.get("split", "")))
    RUNS_LOG_PATH.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(
        f"Ultralytics {ultralytics.__version__}; weights={weights_path.resolve()}; "
        f"conf={config['conf']}; imgsz={config['imgsz']}; device={device}; "
        f"logged {split} → {RUNS_LOG_PATH}",
        flush=True,
    )


def run(
    images: list[Path],
    *,
    frames_root: Path | None,
    skip_existing: bool,
    rebuild_cvat: bool,
) -> None:
    config = load_config()

    device = resolve_device()
    model: YOLO | None = None
    status_rows = load_review_status()
    processed: list[tuple[Path, Path]] = []
    run_split: str | None = None

    for image in images:
        label_path = label_path_for(image)
        split = infer_split(image, frames_root)
        if run_split is None:
            run_split = split
        elif run_split != split:
            raise SystemExit(
                f"Mixed splits in one run ({run_split!r} vs {split!r}); "
                "pass --split or a single-split image list."
            )

        if skip_existing and label_path.is_file():
            lines_existing = [
                line
                for line in label_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            print(
                f"{image_key_for(image)}: skip-existing "
                f"({len(lines_existing)} vehicle(s))",
                flush=True,
            )
        else:
            if model is None:
                if split == "eval":
                    assert_matches_train_run(config, device)
                weights_path = Path(config["weights"])
                if not weights_path.is_absolute():
                    weights_path = ROOT / weights_path
                print(f"Loading {weights_path} on {device}", flush=True)
                try:
                    model = YOLO(str(weights_path))
                except Exception as exc:
                    raise SystemExit(
                        f"Failed to load weights {weights_path!r}: {exc}"
                    ) from exc
                weights_path = Path(
                    getattr(model, "ckpt_path", None) or weights_path
                )
                append_run_metadata(config, device, weights_path, split=split)
            try:
                lines = detect_image(model, image, device, config)
            except Exception as exc:
                raise SystemExit(
                    f"Inference failed on {image}: {exc}"
                ) from exc
            write_label_file(label_path, lines)
            print(f"{image_key_for(image)}: {len(lines)} vehicle(s)", flush=True)

        upsert_pending(status_rows, image, label_path, split)
        processed.append((image, label_path))

    save_review_status(status_rows)

    if rebuild_cvat:
        rebuild_cvat_package(processed, config)
        print(
            f"Wrote {len(processed)} label file(s) under {LABELS_DIR} "
            f"and CVAT YOLO 1.1 package under {CVAT_DIR}",
            flush=True,
        )
        print(
            "Zip for CVAT (files must be at zip root, not inside a subfolder): "
            f"(cd {CVAT_DIR} && zip -r ../cvat_yolo11.zip obj.data obj.names train.txt obj_train_data)",
            flush=True,
        )
    else:
        print(f"Wrote/updated {len(processed)} label file(s) under {LABELS_DIR}", flush=True)

    print(f"Review status: {REVIEW_STATUS_PATH}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run COCO-pretrained YOLO vehicle detection and export "
            "versioned CVAT YOLO 1.1 annotations under data/annotations/initial/."
        )
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--image",
        type=Path,
        help="Single JPG under data/ for a smoke test",
    )
    group.add_argument(
        "--manifest",
        type=Path,
        help="CSV with an 'image' column; paths are relative to the manifest directory",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Process every frame in data/frames/manifest.csv (sampled train+eval)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not overwrite label files that already exist under initial/labels/",
    )
    parser.add_argument(
        "--no-cvat-package",
        action="store_true",
        help="Skip rebuilding the CVAT YOLO 1.1 folder (labels + review_status only)",
    )
    parser.add_argument(
        "--split",
        choices=("train", "eval"),
        default=None,
        help="When using --manifest/--all, only process rows with this split",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames_root: Path | None
    if args.all:
        frames_root, images = list_images_from_manifest(
            SAMPLED_MANIFEST, split=args.split
        )
    elif args.manifest is not None:
        frames_root, images = list_images_from_manifest(
            args.manifest, split=args.split
        )
    else:
        image = args.image.expanduser()
        if not image.is_file():
            raise SystemExit(f"Image not found: {image}")
        images = [image]
        frames_root = None

    run(
        images,
        frames_root=frames_root,
        skip_existing=args.skip_existing,
        rebuild_cvat=not args.no_cvat_package,
    )


if __name__ == "__main__":
    main()
