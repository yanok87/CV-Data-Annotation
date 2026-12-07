"""Run from the project root with Python 3.11 and FFmpeg on PATH.

  python scripts/data_prep/inspect_videos.py
"""

import csv
import json
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))
from detector.paths import PROJECT_ROOT


def inspect_video(path: Path) -> tuple[int, int, Fraction, float]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate,duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    if not streams:
        raise ValueError("No video stream")
    stream = streams[0]
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
         "-map", "0:v:0", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    return (stream["width"], stream["height"],
            Fraction(stream["avg_frame_rate"]), float(stream["duration"]))


def main() -> int:
    if not all(shutil.which(name) for name in ("ffmpeg", "ffprobe")):
        sys.exit("Install FFmpeg with ffprobe and make both available on PATH.")
    with (PROJECT_ROOT / "data" / "sources.csv").open(
        newline="", encoding="utf-8-sig"
    ) as source:
        clips = list(csv.DictReader(source))
    writer = csv.writer(sys.stdout)
    writer.writerow(["filename", "split", "width", "height", "avg_fps", "duration_s"])
    failed = False
    for clip in clips:
        filename = clip["filename"]
        try:
            width, height, fps, seconds = inspect_video(
                PROJECT_ROOT / "data" / "raw" / filename
            )
        except (ValueError, KeyError, ZeroDivisionError, subprocess.CalledProcessError) as exc:
            detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
            print(f"{filename}: {detail}", file=sys.stderr)
            failed = True
            continue
        writer.writerow([filename, clip["split"], width, height, f"{float(fps):.3f}", f"{seconds:.3f}"])
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
