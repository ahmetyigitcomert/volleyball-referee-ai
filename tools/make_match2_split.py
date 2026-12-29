"""Split match 2 by clip into a test half and a training half, and extract new training frames.

  python tools/make_match2_split.py

- Clips are shuffled (seed 0) and split 50/50. Frames of one clip never end up in both halves.
- Already labelled frames of training clips move from match2_test to match2_train (labels kept).
- New frames are taken from training clips at random moments in the middle of the rally
  (20-90 % of the clip, at least 1 s away from frames we already have) into match2_new/images.
"""
import csv
import random
import re
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LBL = ROOT / "data" / "frames_label"
CLIP_DIR = ROOT / "data" / "clips" / "videoplayback (1)"
N_NEW = 120


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}-{sec % 3600 // 60:02d}-{sec % 60:02d}"


def main():
    rng = random.Random(0)
    clips = [r for r in csv.DictReader(open(CLIP_DIR / "segments.csv"))]
    order = clips[:]
    rng.shuffle(order)
    train_clips = {Path(r["clip"]).stem for r in order[:len(order) // 2]}

    test, train = LBL / "match2_test", LBL / "match2_train"
    for sub in ("images", "labels"):
        (train / sub).mkdir(parents=True, exist_ok=True)
    have = {}  # clip stem -> frame indices we already extracted
    moved = 0
    for img in sorted((test / "images").glob("*.jpg")):
        clip_stem, _, idx = img.stem.rsplit("_", 2)
        have.setdefault(clip_stem, []).append(int(idx[1:]))
        if clip_stem in train_clips:
            img.rename(train / "images" / img.name)
            (test / "labels" / f"{img.stem}.txt").rename(train / "labels" / f"{img.stem}.txt")
            moved += 1
    checked = (test / "checked.txt").read_text().splitlines()
    (train / "checked.txt").write_text("\n".join(n for n in checked if (train / "images" / n).exists()))
    (test / "checked.txt").write_text("")  # test half is re-checked with the motion view
    for cache in test.glob("*.cache"):
        cache.unlink()

    # new frames: one per training clip (longest clips first get a second one) until N_NEW
    new_dir = LBL / "match2_new" / "images"
    new_dir.mkdir(parents=True, exist_ok=True)
    cands = sorted((r for r in clips if Path(r["clip"]).stem in train_clips and float(r["duration_s"]) >= 2),
                   key=lambda r: -float(r["duration_s"]))
    plan = [r for r in cands][:N_NEW]
    plan += [r for r in cands if float(r["duration_s"]) >= 8][:N_NEW - len(plan)]
    saved = 0
    for r in plan:
        stem = Path(r["clip"]).stem
        cap = cv2.VideoCapture(str(CLIP_DIR / r["clip"]))
        fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        options = [i for i in range(int(total * 0.2), int(total * 0.9))
                   if all(abs(i - j) >= fps for j in have.get(stem, []))]
        if not options:
            cap.release()
            continue
        idx = rng.choice(options)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        cap.release()
        if ok:
            name = f"{stem}_{hms(idx / fps)}_f{idx:07d}.jpg"
            (new_dir / name).write_bytes(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            have.setdefault(stem, []).append(idx)
            saved += 1

    print(f"clips: {len(clips) - len(train_clips)} test / {len(train_clips)} train")
    print(f"labelled frames: {len(list((test / 'images').glob('*.jpg')))} stay in test, {moved} moved to train")
    print(f"new training frames: {saved} -> {new_dir}")


if __name__ == "__main__":
    main()
