"""Training frames around the floor contact, from TRAINING clips only (H4/H5: ball on the floor).

  python tools/make_contact_frames.py

The detector misses the ball when it is on the floor between the players' feet, and the training frames so far
were taken in the middle of the rally (ball mostly in the air). A rally clip ends shortly after the floor contact:
on match 2 (dev) the contact is 1.7-3.9 s before the clip end (median 2.25 s). So one frame per training clip
is taken at a random moment END_WIN seconds before the clip end.

Training clips: all of match 1; the training halves of matches 2-4 (match 2 split as in make_match2_split.py,
matches 3-4 from split.csv). Clips with a hand-marked contact in data/events.csv (test halves) are never used.
Writes data/frames_label/contact_<name>/*.jpg; then pre-label and check them:
  python tools/prelabel.py data/frames_label/contact_match1 --weights runs/ball5k_m1234b/weights/best.pt --conf 0.10
"""
import csv
import random
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "data" / "clips"
END_WIN = (1.5, 3.5)  # seconds before the clip end


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}-{sec % 3600 // 60:02d}-{sec % 60:02d}"


def train_clips():
    out = {"match1": [r["clip"] for r in csv.DictReader(open(CLIPS / "videoplayback" / "segments.csv"))]}
    rng = random.Random(0)  # same order as tools/make_match2_split.py
    order = list(csv.DictReader(open(CLIPS / "videoplayback (1)" / "segments.csv")))
    rng.shuffle(order)
    out["match2"] = sorted(r["clip"] for r in order[:len(order) // 2])
    for name, video in (("match3", "match3_italya_turkiye"), ("match4", "match4_bauru_osasco")):
        out[name] = [r["clip"] for r in csv.DictReader(open(CLIPS / video / "split.csv", encoding="utf-8"))
                     if r["half"] == "train"]
    return out


def main():
    events = {e["clip"] for e in csv.DictReader(open(ROOT / "data" / "events.csv", encoding="utf-8"))}
    video = {"match1": "videoplayback", "match2": "videoplayback (1)",
             "match3": "match3_italya_turkiye", "match4": "match4_bauru_osasco"}
    rng = random.Random(1)
    for name, clips in train_clips().items():
        assert not events & set(clips), f"{name}: test clip in the training list"
        out = ROOT / "data" / "frames_label" / f"contact_{name}"
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for clip in clips:
            cap = cv2.VideoCapture(str(CLIPS / video[name] / clip))
            fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            lo, hi = total - int(END_WIN[1] * fps), total - int(END_WIN[0] * fps)
            if lo < int(0.2 * total):  # clip too short for a rally that ends in it
                cap.release()
                continue
            idx = rng.randrange(lo, hi)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            cap.release()
            if ok:
                stem = Path(clip).stem
                (out / f"{stem}_{hms(idx / fps)}_f{idx:07d}.jpg").write_bytes(
                    cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
                n += 1
        print(f"{name}: {len(clips)} training clips, {n} frames -> {out}")


if __name__ == "__main__":
    main()
