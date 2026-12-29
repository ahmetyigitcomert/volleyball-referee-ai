"""Draw the detected court polygon on random frames of both matches (H3 check / report figure).

  python tools/court_demo.py                 12 frames per match -> runs/court/court_grid.jpg
  python tools/court_demo.py --n 30 --seed 3
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.court import detect_court  # noqa: E402

SOURCES = {"orange": ROOT / "data" / "frames_label" / "match1_train" / "images",
           "beige": ROOT / "data" / "frames_label" / "match2_test" / "images"}
SIDE_COLORS = {"far": (0, 255, 255), "near": (0, 255, 255), "left": (255, 0, 255), "right": (255, 0, 255)}


def draw(frame, res):
    out = frame.copy()
    if res is None:
        cv2.putText(out, "NO COURT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        return out
    overlay = out.copy()
    cv2.fillPoly(overlay, [res["polygon"].round().astype(np.int32)], (0, 255, 0))
    out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)
    cv2.polylines(out, [res["polygon"].round().astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
    for name, c in res["corners"].items():
        if c is not None:
            cv2.circle(out, tuple(np.int32(c.round())), 3, (0, 0, 255), -1)
    missing = [k for k in ("left", "right") if res["lines"][k] is None]
    if missing:
        cv2.putText(out, "off-screen: " + ",".join(missing), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out_dir = ROOT / "runs" / "court"
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles, found = [], {}
    for court_colour, folder in SOURCES.items():
        files = rng.sample(sorted(folder.glob("*.jpg")), args.n)
        found[court_colour] = 0
        for f in files:
            frame = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            res = detect_court(frame, court_colour)
            found[court_colour] += res is not None
            tiles.append(draw(frame, res))
    rows = [np.hstack(tiles[i:i + args.cols]) for i in range(0, len(tiles), args.cols)]
    grid = np.vstack(rows)
    cv2.imencode(".jpg", grid)[1].tofile(str(out_dir / "court_grid.jpg"))
    for v, k in found.items():
        print(f"{v}: court found in {k}/{args.n} frames")
    print(f"-> {out_dir / 'court_grid.jpg'}")


if __name__ == "__main__":
    main()
