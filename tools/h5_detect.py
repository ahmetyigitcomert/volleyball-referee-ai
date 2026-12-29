"""H5 step 1: ball candidates in EVERY frame of the clips in data/events.csv, cached for trajectory work.

  python tools/h5_detect.py                         newest model (ball5k_m1234b) -> runs/h5/det
  python tools/h5_detect.py --weights runs/ball5k_m1234c/weights/best.pt --out det_m1234c

Per frame up to MAX_DET boxes with conf >= CONF (low on purpose: the trajectory step picks among them).
Writes runs/h5/det/<clip stem>.csv (frame, x, y, w, h, conf in px of the clip) and runs/h5/det/index.csv
(clip, video, n_frames, width, height). Clips already done are skipped.
"""
import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
CONF, MAX_DET, BATCH = 0.05, 5, 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs" / "ball5k_m1234b" / "weights" / "best.pt"))
    ap.add_argument("--out", default="det", help="folder in runs/h5")
    args = ap.parse_args()
    OUT = ROOT / "runs" / "h5" / args.out
    model = YOLO(args.weights)
    OUT.mkdir(parents=True, exist_ok=True)
    events = list(csv.DictReader(open(ROOT / "data" / "events.csv", encoding="utf-8")))
    index_path = OUT / "index.csv"
    index = {r["clip"]: r for r in csv.DictReader(open(index_path, encoding="utf-8"))} if index_path.exists() else {}

    for k, e in enumerate(events, 1):
        if e["clip"] in index:
            continue
        cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / Path(e["video"]).stem / e["clip"]))
        rows, batch, n = [], [], 0
        w = h = 0

        def run(frames, first):
            for i, r in enumerate(model.predict(frames, imgsz=640, conf=CONF, max_det=MAX_DET, verbose=False)):
                for (x, y, bw, bh), c in zip(r.boxes.xywh.tolist(), r.boxes.conf.tolist()):
                    rows.append((first + i, round(x, 1), round(y, 1), round(bw, 1), round(bh, 1), round(c, 3)))

        while True:
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]
            batch.append(f)
            n += 1
            if len(batch) == BATCH:
                run(batch, n - BATCH)
                batch = []
        if batch:
            run(batch, n - len(batch))
        cap.release()
        with open(OUT / f"{Path(e['clip']).stem}.csv", "w", newline="") as fh:
            csv.writer(fh).writerows([("frame", "x", "y", "w", "h", "conf"), *rows])
        index[e["clip"]] = {"clip": e["clip"], "video": Path(e["video"]).stem, "n_frames": n, "width": w, "height": h}
        with open(index_path, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, ["clip", "video", "n_frames", "width", "height"])
            wr.writeheader()
            wr.writerows(index.values())
        print(f"{k}/{len(events)} {e['clip']}: {n} frames, {len(rows)} boxes", flush=True)


if __name__ == "__main__":
    main()
