"""Person boxes at the push frames, for the feet-level test of the automatic mode (pipeline/trajectory.at_feet).

  python tools/h5_persons.py      experiment on match 2: ball height inside the player box, floor vs other pushes

A single camera cannot measure the ball's height, but a player's box gives the floor level at that depth:
at a floor contact the bottom of the ball is near the feet (bottom of the box) of a player at the ball's
position, at a player touch it is at arm / hand height (higher up in the box) or above it.
Persons are found with the pretrained COCO YOLO11s (class 0 = person) only at the frames of the pushes, and
cached in runs/h5/persons.json (boxes in 360p px). Result of the experiment on match 2 (17.12): 77 % of the
floor pushes are at feet level or have no player over them, against 41 % of the other pushes.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import trajectory as tr  # noqa: E402

CACHE = ROOT / "runs" / "h5" / "persons.json"
_model = None


def persons_at(path, frames):
    """{frame: [[x1, y1, x2, y2], ...]} (360p px) of the players in the given frames of a video."""
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(str(ROOT / "yolo11s.pt"))
    out = {}
    cap = cv2.VideoCapture(str(path))
    for k in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        boxes = []
        if ok:
            r = _model.predict(f, imgsz=960, conf=0.3, classes=[0], verbose=False)[0]
            s = 360 / f.shape[0]
            boxes = [[round(v * s, 1) for v in b] for b in r.boxes.xyxy.tolist()]
        out[k] = boxes
    cap.release()
    return out


def attach_persons(items):
    """it["persons"] = {frame: [[x1, y1, x2, y2], ...]} (360p px) for every push frame of every clip."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    changed = False
    for it in items:
        have = cache.setdefault(it["clip"], {})
        frames = sorted({e["frame"] for e in tr.impulses(it["x"], it["y"])})
        todo = [k for k in frames if str(k) not in have]
        if todo:
            path = ROOT / "data" / "clips" / it["video"] / it["clip"]
            have.update({str(k): v for k, v in persons_at(path, todo).items()})
            changed = True
        it["persons"] = {int(k): v for k, v in have.items()}
    if changed:
        CACHE.write_text(json.dumps(cache))


def main():
    from tools.eval_h5 import DEV, load
    items = load(DEV)
    attach_persons(items)
    feats = {"floor": [], "other": []}
    for it in items:
        for e in tr.impulses(it["x"], it["y"]):
            r = tr.ball_in_box(*e["point"], it["persons"][e["frame"]])
            floor = it["frame"] is not None and abs(e["frame"] - it["frame"]) <= 5
            feats["floor" if floor else "other"].append(r)
    bins = [-np.inf, 0, 0.3, 0.6, 0.8, 0.9, 1.0, 1.1, np.inf]
    names = ["above", "0-.3", ".3-.6", ".6-.8", ".8-.9", ".9-1", "1-1.1", ">1.1"]
    for g, v in feats.items():
        none = sum(r is None for r in v)
        h = np.histogram([r for r in v if r is not None], bins)[0]
        print(f"{g:5s} pushes {len(v):4d} | no player over the ball: {none} ({none / len(v):.0%}) | "
              + "  ".join(f"{n}:{c}" for n, c in zip(names, h)))


if __name__ == "__main__":
    main()
