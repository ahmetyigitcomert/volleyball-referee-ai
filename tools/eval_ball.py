"""Compare ball detectors on a labeled frame set.

  python tools/eval_ball.py data/frames_label/match2_test/test.yaml runs/ball5k_yolo11s/weights/best.pt runs/ball5k_m12/weights/best.pt

Two scores per model:
- YOLO box metrics (precision, recall, mAP50, mAP50-95; IoU based)
- distance metric at conf 0.25: a detection is correct if its centre is within 10 px of a labelled ball
  (10 px at 360p; scaled with the frame height, e.g. 30 px at 1080p).
  IoU >= 0.5 is very strict for 6-10 px balls, and for IN/OUT only the ball position matters.
"""
import sys
from pathlib import Path

from ultralytics import YOLO

DIST, CONF = 10, 0.25  # DIST in px of a 360-px-high frame


def distance_scores(model, img_dir):
    tp = fp = fn = 0
    for img in sorted(Path(img_dir).glob("*.jpg")):
        lbl = Path(str(img.parent).replace("images", "labels")) / f"{img.stem}.txt"
        r = model.predict(str(img), imgsz=640, conf=CONF, verbose=False)[0]
        h, w = r.orig_shape
        dist = DIST * h / 360
        gt = [(float(l.split()[1]) * w, float(l.split()[2]) * h) for l in lbl.read_text().splitlines() if l.strip()]
        dets = [(x * w, y * h) for x, y in r.boxes.xywhn[:, :2].tolist()]
        used = set()
        for gx, gy in gt:
            j = next((k for k, (dx, dy) in enumerate(dets)
                      if k not in used and (dx - gx) ** 2 + (dy - gy) ** 2 <= dist ** 2), None)
            if j is None:
                fn += 1
            else:
                tp += 1
                used.add(j)
        fp += len(dets) - len(used)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return tp, fp, fn, p, r, 2 * p * r / max(p + r, 1e-9)


def main():
    data, weights = sys.argv[1], sys.argv[2:]
    cfg = dict(l.split(": ", 1) for l in Path(data).read_text().splitlines() if ": " in l)
    img_dir = Path(cfg["path"]) / cfg["val"]
    for wpath in weights:
        model = YOLO(wpath)
        m = model.val(data=data, imgsz=640, batch=16, device=0, workers=0, plots=False, verbose=False,
                      project="runs", name="eval_tmp", exist_ok=True)
        p, r = m.box.mp, m.box.mr
        tp, fp, fn, dp, dr, df = distance_scores(model, img_dir)
        name = f"{Path(wpath).parent.parent.name}/{Path(wpath).stem}"
        print(f"{name:>26} | IoU: P {p:.2f} R {r:.2f} F1 {2 * p * r / (p + r + 1e-9):.2f} mAP50 {m.box.map50:.2f}"
              f" | dist<={DIST}px: TP {tp} FP {fp} FN {fn} P {dp:.2f} R {dr:.2f} F1 {df:.2f}")


if __name__ == "__main__":
    main()
