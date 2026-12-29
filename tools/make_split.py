"""Split a new match by clip into a test half and a training half, and extract frames to label.

  python tools/make_split.py match3_italya_turkiye match3
  python tools/make_split.py match4_bauru_osasco match4 --n-test 100 --n-train 150

Same rules as match 2 (tools/make_match2_split.py):
- clips are shuffled (seed 0) and split 50/50; frames of one clip never end up in both halves.
- one frame per clip, at a random moment in the middle of the rally (20-90 % of the clip),
  from a random subset of n-test test clips and n-train training clips (clips >= 2 s).
Writes data/clips/<video>/split.csv (clip, half) and data/frames_label/<name>_test|_train/*.jpg;
then pre-label them with tools/prelabel.py and check them with tools/label_tool.py.
"""
import argparse
import csv
import random
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}-{sec % 3600 // 60:02d}-{sec % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="video stem = folder name in data/clips")
    ap.add_argument("name", help="prefix of the frames_label folders, e.g. match3")
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=150)
    args = ap.parse_args()

    rng = random.Random(0)
    clip_dir = ROOT / "data" / "clips" / args.video
    clips = list(csv.DictReader(open(clip_dir / "segments.csv", encoding="utf-8")))
    order = clips[:]
    rng.shuffle(order)
    half = {r["clip"]: ("train" if k < len(order) // 2 else "test") for k, r in enumerate(order)}
    with open(clip_dir / "split.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([("clip", "half"), *((r["clip"], half[r["clip"]]) for r in clips)])

    for part, n in (("test", args.n_test), ("train", args.n_train)):
        cands = [r for r in order if half[r["clip"]] == part and float(r["duration_s"]) >= 2]
        pick = sorted(rng.sample(cands, min(n, len(cands))), key=lambda r: r["clip"])
        out = ROOT / "data" / "frames_label" / f"{args.name}_{part}"
        out.mkdir(parents=True, exist_ok=True)
        for r in pick:
            cap = cv2.VideoCapture(str(clip_dir / r["clip"]))
            fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            idx = rng.randrange(int(total * 0.2), int(total * 0.9))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            cap.release()
            if ok:
                name = f"{Path(r['clip']).stem}_{hms(idx / fps)}_f{idx:07d}.jpg"
                (out / name).write_bytes(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        print(f"{part}: {sum(h == part for h in half.values())} clips, {len(pick)} frames -> {out}")


if __name__ == "__main__":
    main()
