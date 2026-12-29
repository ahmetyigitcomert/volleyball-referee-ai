"""Ball models on the test halves of all matches, same rule as H4: top-1 box per frame (conf >= 0.25),
correct if its centre is within 10 px of the labelled ball (10 px at 360p, scaled with the frame height).

  python tools/compare_models.py ball5k_m12 ball5k_m1234 ball5k_m1234b      (names of runs/<name>)
Writes runs/compare_models.csv.
"""
import csv
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SETS = ["match2_test", "match3_test", "match4_test"]
DIST, CONF = 10, 0.25


def score(model, folder):
    tp = fp = fn = 0
    for img in sorted((ROOT / "data" / "frames_label" / folder / "images").glob("*.jpg")):
        r = model.predict(str(img), imgsz=640, conf=CONF, verbose=False)[0]
        h, w = r.orig_shape
        t = (img.parent.parent / "labels" / f"{img.stem}.txt").read_text().split()
        gt = (float(t[1]) * w, float(t[2]) * h) if t else None
        p = r.boxes.xywh[int(r.boxes.conf.argmax()), :2].tolist() if len(r.boxes) else None
        hit = p is not None and gt is not None and (p[0] - gt[0]) ** 2 + (p[1] - gt[1]) ** 2 <= (DIST * h / 360) ** 2
        tp += hit
        fp += p is not None and not hit
        fn += gt is not None and not hit
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return tp, fp, fn, round(pr, 3), round(rc, 3), round(2 * pr * rc / max(pr + rc, 1e-9), 3)


def main():
    rows = []
    for name in sys.argv[1:]:
        model = YOLO(str(ROOT / "runs" / name / "weights" / "best.pt"))
        for s in SETS:
            rows.append((name, s, *score(model, s)))
            print("{:14} {:12} TP {:3d} FP {:3d} FN {:3d}  P {:.2f} R {:.2f} F1 {:.2f}".format(*rows[-1]))
    with open(ROOT / "runs" / "compare_models.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("model", "test_set", "TP", "FP", "FN", "precision", "recall", "F1"), *rows])


if __name__ == "__main__":
    main()
