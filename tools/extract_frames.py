"""Extract one frame every N seconds from match videos (for labeling). Audio is ignored.

  python tools/extract_frames.py                                 all videos in data/videos, 1 frame/s
  python tools/extract_frames.py data/videos/match1.mp4 --every 3
  python tools/extract_frames.py data/videos/match1.mp4 --start 10:00 --end 25:00
"""
import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov"}


def parse_time(text):
    """'90', '1:30' or '1:01:30' -> seconds."""
    sec = 0.0
    for part in text.split(":"):
        sec = sec * 60 + float(part)
    return sec


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}-{sec % 3600 // 60:02d}-{sec % 60:02d}"


def extract(video, out_root, every=1.0, start=0.0, end=None):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        print(f"Skipped (could not open): {video.name}")
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(round(start * fps))
    last = end * fps if end is not None else float("inf")
    if total > 0:
        last = min(last, total - 1)
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)

    out_dir = out_root / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    step = every * fps
    idx, next_idx, saved = first, float(first), 0
    print(f"{video.name}: {fps:.1f} FPS, {total / fps / 60:.1f} min -> 1 frame every {every:g} s")

    while idx <= last:
        if not cap.grab():  # grab() advances without converting the frame -> fast skipping
            break
        if idx >= next_idx:
            ok, frame = cap.retrieve()
            if ok:
                name = f"{video.stem}_{hms(idx / fps)}_f{idx:07d}.jpg"
                # imencode + write_bytes also works with Turkish characters in paths (cv2.imwrite does not)
                (out_dir / name).write_bytes(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
                saved += 1
            next_idx += step
        idx += 1
        if idx % int(fps * 60) == 0:
            print(f"\r  {idx / fps / 60:.0f} min processed, {saved} frames saved", end="", flush=True)

    cap.release()
    print(f"\r  done: {saved} frames -> {out_dir}")
    return saved


def main():
    ap = argparse.ArgumentParser(description="Extract frames from videos every N seconds")
    ap.add_argument("input", nargs="?", default=str(ROOT / "data" / "videos"), help="video file or folder")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between frames (default 1)")
    ap.add_argument("--start", default="0", help="start time: 90, 1:30 or 1:01:30")
    ap.add_argument("--end", help="end time, same format (default: video end)")
    ap.add_argument("--out", default=str(ROOT / "data" / "frames"), help="output folder")
    args = ap.parse_args()
    if args.every <= 0:
        ap.error("--every must be > 0")

    src = Path(args.input)
    videos = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXT) if src.is_dir() else [src]
    if not videos:
        raise SystemExit(f"No videos found in {src}")

    end = parse_time(args.end) if args.end else None
    total = sum(extract(v, Path(args.out), args.every, parse_time(args.start), end) for v in videos)
    print(f"Total: {total} frames from {len(videos)} video(s)")


if __name__ == "__main__":
    main()
