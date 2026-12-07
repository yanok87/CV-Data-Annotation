"""From the repository root: python scripts/data_prep/extract_frames.py

Train clips: divide each video into 10 equal frame intervals and take the
middle frame of every interval (deterministic). Eval clips: first available
frame of each occupied second (unchanged rule).

When data/frames/ already exists, only train frames are restaged and swapped;
eval JPGs and eval manifest rows are preserved.
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
from detector.paths import PROJECT_ROOT


MANIFEST_FIELDS = ["image", "video", "split", "frame_idx", "timestamp_s"]
TRAIN_INTERVALS = 10


def midpoint_indices(n_frames: int, intervals: int = TRAIN_INTERVALS) -> list[int]:
    if n_frames < intervals:
        raise ValueError(f"Need at least {intervals} frames, got {n_frames}")
    indices: list[int] = []
    for i in range(intervals):
        start = i * n_frames // intervals
        end = (i + 1) * n_frames // intervals
        indices.append(start + (end - start) // 2)
    if len(set(indices)) != intervals:
        raise ValueError(f"Non-unique midpoint indices for N={n_frames}: {indices}")
    return indices


def extract_train_clip(source: Path, destination: Path, staging_root: Path) -> list[dict[str, str]]:
    destination.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {source}")

    n_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if n_frames <= 0 or fps <= 0:
        capture.release()
        raise ValueError(f"Invalid frame count/fps for {source}: N={n_frames}, fps={fps}")

    rows: list[dict[str, str]] = []
    try:
        for frame_idx in midpoint_indices(n_frames):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"Failed to read frame {frame_idx} from {source}")
            path = destination / f"{source.stem}_{frame_idx:09d}.jpg"
            if not cv2.imwrite(str(path), frame):
                raise ValueError(f"Failed to write {path}")
            rows.append(
                {
                    "image": path.relative_to(staging_root).as_posix(),
                    "video": source.name,
                    "split": "train",
                    "frame_idx": str(frame_idx),
                    "timestamp_s": f"{frame_idx / fps:.6f}",
                }
            )
    finally:
        capture.release()
    return rows


def extract_eval_clip(source: Path, destination: Path, staging_root: Path) -> list[dict[str, str]]:
    """First actual frame in each occupied second (legacy eval sampling)."""
    destination.mkdir(parents=True, exist_ok=True)
    filters = (
        "settb=1/1000000,setpts=PTS-STARTPTS,"
        "select='isnan(prev_t)+gt(floor(t),floor(prev_t))'"
    )
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(source),
            "-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough",
            "-enc_time_base", "1:1000000", "-frame_pts", "1", "-q:v", "2",
            str(destination / f"{source.stem}_%012d.jpg"),
        ],
        check=True,
    )
    frames = sorted(destination.glob("*.jpg"))
    if not frames:
        raise ValueError(f"No frames extracted from {source}")

    capture = cv2.VideoCapture(str(source))
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    capture.release()

    rows: list[dict[str, str]] = []
    for frame in frames:
        timestamp_us = int(frame.stem.rsplit("_", 1)[1])
        timestamp_s = timestamp_us / 1_000_000
        rows.append(
            {
                "image": frame.relative_to(staging_root).as_posix(),
                "video": source.name,
                "split": "eval",
                "frame_idx": str(int(round(timestamp_s * fps))),
                "timestamp_s": f"{timestamp_s:.6f}",
            }
        )
    return rows


def verify_train_staging(staging: Path, train_rows: list[dict[str, str]]) -> None:
    jpgs = sorted((staging / "train").rglob("*.jpg"))
    if len(jpgs) != 40:
        raise SystemExit(f"Expected 40 train JPGs in staging, found {len(jpgs)}")
    if len(train_rows) != 40:
        raise SystemExit(f"Expected 40 train manifest rows, found {len(train_rows)}")

    row_images = {row["image"] for row in train_rows}
    by_clip: dict[str, set[str]] = {}
    for jpg in jpgs:
        if cv2.imread(str(jpg)) is None:
            raise SystemExit(f"Unreadable JPG: {jpg}")
        rel = jpg.relative_to(staging).as_posix()
        if rel not in row_images:
            raise SystemExit(f"JPG missing from manifest: {rel}")
        by_clip.setdefault(jpg.parent.name, set()).add(jpg.stem.rsplit("_", 1)[1])

    expected = {"train_a", "train_b", "train_c", "train_d"}
    if set(by_clip) != expected:
        raise SystemExit(f"Unexpected train clips in staging: {sorted(by_clip)}")
    for clip, frames in by_clip.items():
        if len(frames) != 10:
            raise SystemExit(f"{clip}: expected 10 unique frame numbers, got {len(frames)}")

    for row in train_rows:
        if not (staging / row["image"]).is_file():
            raise SystemExit(f"Manifest image missing on disk: {staging / row['image']}")


def load_eval_rows(frames_root: Path) -> list[dict[str, str]]:
    """Preserve existing eval JPGs; rebuild manifest rows from disk + prior CSV."""
    eval_dir = frames_root / "eval"
    if not eval_dir.is_dir():
        return []

    old_by_image: dict[str, dict[str, str]] = {}
    manifest_path = frames_root / "manifest.csv"
    if manifest_path.is_file():
        with manifest_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("split") == "eval":
                    old_by_image[row["image"]] = row

    rows: list[dict[str, str]] = []
    for jpg in sorted(eval_dir.rglob("*.jpg")):
        rel = jpg.relative_to(frames_root).as_posix()
        old = old_by_image.get(rel, {})
        stem_tail = jpg.stem.rsplit("_", 1)[1]
        if old.get("timestamp_s"):
            timestamp_s = old["timestamp_s"]
        else:
            timestamp_s = f"{int(stem_tail) / 1_000_000:.6f}"
        if old.get("frame_idx"):
            frame_idx = old["frame_idx"]
        else:
            frame_idx = str(int(round(float(timestamp_s) * 30.0)))
        rows.append(
            {
                "image": rel,
                "video": old.get("video") or "eval.mp4",
                "split": "eval",
                "frame_idx": frame_idx,
                "timestamp_s": timestamp_s,
            }
        )
    return rows


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in MANIFEST_FIELDS})


def main() -> None:
    data = PROJECT_ROOT / "data"
    raw = data / "raw"
    output = data / "frames"

    with (data / "sources.csv").open(encoding="utf-8-sig", newline="") as source_list:
        clips = list(csv.DictReader(source_list))
    if not clips:
        raise SystemExit("No clips listed in data/sources.csv")

    train_clips = [c for c in clips if c["split"] == "train"]
    eval_clips = [c for c in clips if c["split"] == "eval"]
    if len(train_clips) != 4:
        raise SystemExit(f"Expected 4 train clips, found {len(train_clips)}")

    with TemporaryDirectory(dir=data, prefix=".frames_train_staging_") as temporary:
        staging = Path(temporary) / "frames"
        staging.mkdir()
        train_rows: list[dict[str, str]] = []
        for clip in train_clips:
            source = raw / clip["filename"]
            if not source.is_file():
                raise SystemExit(f"Missing video: {source}")
            dest = staging / "train" / source.stem
            rows = extract_train_clip(source, dest, staging)
            train_rows.extend(rows)
            print(f"{source.name}: {len(rows)} frames", flush=True)

        verify_train_staging(staging, train_rows)
        print("Staging verification OK: 40 readable JPGs, 10 unique frames/clip", flush=True)

        if output.exists():
            eval_rows = load_eval_rows(output)
            train_out = output / "train"
            if train_out.exists():
                shutil.rmtree(train_out)
            shutil.copytree(staging / "train", train_out)
            write_manifest(output / "manifest.csv", train_rows + eval_rows)
            print(
                f"Replaced train frames; preserved {len(eval_rows)} eval rows in manifest",
                flush=True,
            )
        else:
            all_rows = list(train_rows)
            for clip in eval_clips:
                source = raw / clip["filename"]
                if not source.is_file():
                    raise SystemExit(f"Missing video: {source}")
                dest = staging / "eval" / source.stem
                rows = extract_eval_clip(source, dest, staging)
                all_rows.extend(rows)
                print(f"{source.name}: {len(rows)} frames", flush=True)
            write_manifest(staging / "manifest.csv", all_rows)
            staging.rename(output)
            print(f"Wrote {output}", flush=True)

    for clip in ("train_a", "train_b", "train_c", "train_d"):
        n = len(list((output / "train" / clip).glob("*.jpg")))
        print(f"{clip}: {n} frames", flush=True)


if __name__ == "__main__":
    main()
