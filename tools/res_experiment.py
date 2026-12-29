"""Controlled experiment: is the ball found better in matches 3-4 only because they are 1080p?

  python tools/res_experiment.py [run name, default ball5k_m1234c]

Matches 1-2 are 640x360 broadcasts at ~600 kb/s, matches 3-4 are 1920x1080 at ~3 Mb/s. The detector resizes
every frame to 640 px anyway, so the question is the source quality. The labelled test frames of matches 3-4
are scored (top-1, same rule as compare_models.py) in three versions:
  A  original 1080p frame
  B  resized to 640x360 (INTER_AREA), no compression           -> effect of resolution alone
  C  B, then H.264 at 600 kb/s like match 2: the 2 s before the frame are encoded as a video so that the
     inter-frame compression is the same as in a real broadcast  -> resolution + compression
Labels are normalised, so they fit all versions. Writes runs/res_experiment.csv.
"""
import csv
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SETS = {"match3_test": "match3_italya_turkiye", "match4_test": "match4_bauru_osasco"}
DIST, CONF, LEAD, KBPS = 10, 0.25, 60, 600


def h264(frames, fps):
    """Encode 640x360 frames at KBPS with x264 and return the decoded last frame."""
    tmp = ROOT / "runs" / "res_tmp.mp4"
    w = imageio_ffmpeg.write_frames(str(tmp), (640, 360), fps=fps, codec="libx264", pix_fmt_in="bgr24",
                                    quality=None, macro_block_size=1,
                                    output_params=["-b:v", f"{KBPS}k", "-maxrate", f"{KBPS}k",
                                                   "-bufsize", f"{2 * KBPS}k", "-preset", "medium"])
    w.send(None)
    for f in frames:
        w.send(f.tobytes())
    w.close()
    cap = cv2.VideoCapture(str(tmp))
    last = None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        last = f
    cap.release()
    return last


def versions(img_path, video):
    """A, B, C images for one labelled frame (None if the clip frame does not match the labelled image)."""
    stem, _, fpart = img_path.stem.rsplit("_", 2)
    idx = int(fpart[1:])
    cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / video / f"{stem}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    start = max(0, idx - LEAD)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(idx - start + 1):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    a = cv2.imread(str(img_path))
    if len(frames) != idx - start + 1 or np.abs(frames[-1].astype(int) - a).mean() > 4:
        return None
    small = [cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in frames]
    return a, small[-1], h264(small, fps)


def hit_row(model, img, label):
    r = model.predict(img, imgsz=640, conf=CONF, verbose=False)[0]
    h, w = img.shape[:2]
    t = label.split()
    gt = (float(t[1]) * w, float(t[2]) * h) if t else None
    p = r.boxes.xywh[int(r.boxes.conf.argmax()), :2].tolist() if len(r.boxes) else None
    hit = p is not None and gt is not None and (p[0] - gt[0]) ** 2 + (p[1] - gt[1]) ** 2 <= (DIST * h / 360) ** 2
    return hit, p is not None and not hit, gt is not None and not hit


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "ball5k_m1234c"
    model = YOLO(str(ROOT / "runs" / name / "weights" / "best.pt"))
    rows = []
    for s, video in SETS.items():
        acc = {v: [0, 0, 0] for v in "ABC"}
        skipped = 0
        for img in sorted((ROOT / "data" / "frames_label" / s / "images").glob("*.jpg")):
            vs = versions(img, video)
            if vs is None:
                skipped += 1
                continue
            label = (img.parent.parent / "labels" / f"{img.stem}.txt").read_text()
            for v, im in zip("ABC", vs):
                acc[v] = [x + y for x, y in zip(acc[v], hit_row(model, im, label))]
        for v, (tp, fp, fn) in acc.items():
            pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            f1 = 2 * pr * rc / max(pr + rc, 1e-9)
            rows.append((name, s, v, tp, fp, fn, round(pr, 3), round(rc, 3), round(f1, 3)))
            print(f"{s} {v}: TP {tp:3d} FP {fp:3d} FN {fn:3d}  P {pr:.2f} R {rc:.2f} F1 {f1:.2f}")
        print(f"{s}: {skipped} frames skipped (clip frame did not match the labelled image)")
    with open(ROOT / "runs" / "res_experiment.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("model", "test_set", "version", "TP", "FP", "FN", "P", "R", "F1"), *rows])
    (ROOT / "runs" / "res_tmp.mp4").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
