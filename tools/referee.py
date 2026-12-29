"""The whole system on one rally clip: ball detection -> trajectory -> contact -> court -> IN / OUT / BELIRSIZ.

  python tools/referee.py <clip.mp4>                           challenge mode, orange court
  python tools/referee.py <clip.mp4> --mode auto --court-colour beige

The clip must start before the ball's last fall and end on the broadcast cut after the point (the contact is
searched 1.5-3.5 s before the clip end, pipeline/trajectory.END_WIN). Steps:
 1. ball candidates in every frame with the fine-tuned YOLO11s (same settings as tools/h5_detect.py)
 2. automatic mode only: player boxes at the push frames (feet-level test, tools/h5_persons.py)
 3. pipeline/decision.judge
Prints the decision and writes the annotated contact frame to runs/referee/<clip>_<mode>.jpg
(green = court boundary, red circle = ball, the ball point is the bottom of the ball).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import decision as dm  # noqa: E402
from pipeline import trajectory as tr  # noqa: E402
from pipeline.court import COURT_COLOURS  # noqa: E402
from tools.h5_detect import BATCH, CONF, MAX_DET  # noqa: E402
from tools.h5_persons import persons_at  # noqa: E402

OUT = ROOT / "runs" / "referee"


def detect(model, path):
    """Ball candidates {frame: [(x, y, w, h, conf), ...]} (clip px), frame count, height, fps."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cands, batch, n, h = {}, [], 0, 0
    while True:
        ok, f = cap.read()
        if ok:
            h = f.shape[0]
            batch.append(f)
            n += 1
        if batch and (len(batch) == BATCH or not ok):
            for i, r in enumerate(model.predict(batch, imgsz=640, conf=CONF, max_det=MAX_DET, verbose=False)):
                for (x, y, bw, bh), c in zip(r.boxes.xywh.tolist(), r.boxes.conf.tolist()):
                    cands.setdefault(n - len(batch) + i, []).append(
                        (round(x, 1), round(y, 1), round(bw, 1), round(bh, 1), round(c, 3)))
            batch = []
        if not ok:
            break
    cap.release()
    return cands, n, h, fps


def reader(path):
    def read(k):
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        cap.release()
        return f if ok else None
    return read


def draw(img, res):
    s = res["scale"]
    h = img.shape[0]
    t = max(2, round(2 / s))  # line width: 2 px at 360p
    if res["court"] is not None:
        cv2.polylines(img, [np.int32(res["court"]["polygon"])], True, (0, 200, 0), t)
    if res["point"] is not None and not np.isnan(res["point"][1]):
        px, py = res["point"][0] / s, res["point"][1] / s
        r = (res["diam"] or dm.DIAM0) / 2 / s
        cv2.circle(img, (int(px), int(py - r)), max(int(r), 4), (0, 0, 255), t)
        cv2.drawMarker(img, (int(px), int(py)), (0, 255, 255), cv2.MARKER_CROSS, int(h / 40), t)
    lines = [res["decision"]]
    if res["dist"] is not None:
        lines.append(f"d {res['dist']:+.1f}  d_rule {res['d_rule']:+.1f}  band {res['band']:.1f} px (360p)")
    wmax = max(cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, h / (400 if i == 0 else 900),
                               max(int(h / (400 if i == 0 else 900) * 2), 1))[0][0] for i, txt in enumerate(lines))
    cv2.rectangle(img, (0, 0), (wmax + int(h / 18), int(h * (0.04 + 0.06 * len(lines)))), (0, 0, 0), -1)
    for i, txt in enumerate(lines):
        org, sc = (int(h / 36), int(h * (0.08 + 0.06 * i))), h / (400 if i == 0 else 900)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), max(int(sc * 2), 1), cv2.LINE_AA)
    return img


WEIGHTS = ROOT / "runs" / "ball5k_m1234c" / "weights" / "best.pt"


def analyse(path, court_colour, mode, model, det=None):
    """Steps 2-3 on the ball candidates det = detect(model, path) (computed when None).
    Returns (judge result, det); det can be passed again for another mode of the same clip."""
    det = det or detect(model, path)
    cands, n, height, fps = det
    persons = None
    if mode == "auto":
        x, y, _ = tr.linked(cands, n, height)
        persons = persons_at(path, sorted({e["frame"] for e in tr.impulses(x, y)}))
    return dm.judge(cands, n, height, fps, reader(path), court_colour, mode, persons), det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--mode", choices=["challenge", "auto"], default="challenge")
    ap.add_argument("--court-colour", choices=list(COURT_COLOURS), default="orange")
    ap.add_argument("--weights", default=str(WEIGHTS))
    args = ap.parse_args()
    from ultralytics import YOLO

    path = Path(args.clip)
    res, (_, n, _, fps) = analyse(path, args.court_colour, args.mode, YOLO(args.weights))

    print(f"{path.name}: {n} frames, {fps:.1f} fps, mode {args.mode}")
    if n < tr.END_WIN[1] * fps:
        print(f"  WARNING: clip shorter than {tr.END_WIN[1]} s, the contact window is cut (is it a rally end?)")
    print(f"  decision: {res['decision']}")
    if res["frame"] is not None:
        print(f"  contact frame {res['frame']} ({res['frame'] / fps:.2f} s, {(n - res['frame']) / fps:.2f} s before the end)")
    if res["dist"] is not None:
        print(f"  distance to the line d {res['dist']:+.1f} px, with the ball radius d_rule {res['d_rule']:+.1f} px, "
              f"BELIRSIZ band {res['band']:.1f} px (360p; > 0 = inside)")
    img = reader(path)(res["frame"]) if res["frame"] is not None else None
    if img is not None:
        OUT.mkdir(parents=True, exist_ok=True)
        out = OUT / f"{path.stem}_{args.mode}.jpg"
        cv2.imwrite(str(out), draw(img, res))
        print(f"  image: {out}")


if __name__ == "__main__":
    main()
