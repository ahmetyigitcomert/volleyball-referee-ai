"""H3 evaluation on all labelled frames: detection rate, line alignment, speed.

  python tools/court_eval.py

Line alignment: 40 points on every visible side of the polygon; a point counts if a court-line pixel
(adaptive-threshold line mask) lies within 2 px. Writes runs/court/court_eval.csv (one row per frame).
"""
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.court import detect_court  # noqa: E402

SETS = {"orange": ["match1_train"], "beige": ["match2_train", "match2_test"]}


def alignment(img, res):
    white = cv2.dilate(res["lines_px"], np.ones((5, 5), np.uint8))
    h, w = white.shape
    poly, hits, total = res["polygon"], 0, 0
    for k, side in enumerate(["far", "right", "near", "left"]):
        if res["lines"][side] is None:
            continue
        a, b = poly[k], poly[(k + 1) % 4]
        for s in np.linspace(0.1, 0.9, 40):
            x, y = (a + s * (b - a)).round().astype(int)
            if 0 <= x < w and 0 <= y < h:
                total += 1
                hits += white[y, x] > 0
    return hits / max(total, 1)


def main():
    out = ROOT / "runs" / "court"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for court_colour, folders in SETS.items():
        files = [f for d in folders for f in sorted((ROOT / "data" / "frames_label" / d / "images").glob("*.jpg"))]
        found, scores, times, off = 0, [], [], 0
        for f in files:
            img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            t = time.perf_counter()
            res = detect_court(img, court_colour)
            times.append(time.perf_counter() - t)
            score = None
            if res is not None:
                found += 1
                off += res["lines"]["left"] is None or res["lines"]["right"] is None
                score = alignment(img, res)
                scores.append(score)
            rows.append({"court_colour": court_colour, "image": f.name, "found": res is not None,
                         "alignment": "" if score is None else f"{score:.3f}"})
        sc = np.array(scores)
        print(f"{court_colour}: {len(files)} frames, court found {found} ({100 * found / len(files):.1f} %), "
              f"one end line off-screen {off} | line alignment median {100 * np.median(sc):.0f} %, "
              f"mean {100 * sc.mean():.0f} %, below 80 %: {int((sc < 0.8).sum())} | {1000 * np.mean(times):.1f} ms/frame")
    with open(out / "court_eval.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
