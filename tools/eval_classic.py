"""H4 - classical ball detector vs. CNN, scored with the same distance metric as tools/eval_ball.py.

  python tools/eval_classic.py tune   # threshold search on TRAIN frames (match1_train + match2_train)
  python tools/eval_classic.py test   # one run on the match-2 test half: ablation + CNN, writes runs/classic/

Every method returns at most one ball per frame (the ball is unique), the CNN included (top-1 box,
conf >= 0.25). A detection is correct (TP) if its centre is within 10 px of the labelled ball;
a detection elsewhere is FP, a missed ball FN.
"""
import csv
import itertools
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import ball_classic as bc  # noqa: E402
from pipeline.court import detect_court, inside  # noqa: E402

LABELS = ROOT / "data" / "frames_label"
CLIPS = ROOT / "data" / "clips"
SETS = {"train": ["match1_train", "match2_train"], "test": ["match2_test"]}
COURT_COLOUR = {"match1_train": "orange", "match2_train": "beige", "match2_test": "beige"}
DIST, CONF = 10, 0.25
OUT = ROOT / "runs" / "classic"


def load(split):
    """[(name, court_colour, cur, a, b, ball or None)]; frames come from the clip so a/b are GAP frames away."""
    items = []
    for src in SETS[split]:
        for img in sorted((LABELS / src / "images").glob("*.jpg")):
            lines = [l for l in (LABELS / src / "labels" / f"{img.stem}.txt").read_text().splitlines() if l.strip()]
            clip_stem, _, idx = img.stem.rsplit("_", 2)
            idx = int(idx[1:])
            cap = cv2.VideoCapture(str(CLIPS / clip_stem.rsplit("_clip", 1)[0] / f"{clip_stem}.mp4"))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            g = bc.GAP
            # frames on both sides; at a clip edge use two frames on the inner side instead
            refs = [idx - g, idx + g] if g <= idx < n - g else ([idx + g, idx + 2 * g] if idx < g else [idx - g, idx - 2 * g])
            frames = {}
            for k in sorted({idx, *refs}):
                cap.set(cv2.CAP_PROP_POS_FRAMES, k)
                ok, f = cap.read()
                frames[k] = f if ok else None
            if any(frames[k] is None for k in (idx, *refs)):
                print("skip (unreadable):", img.name)
                continue
            cur = frames[idx]
            h, w = cur.shape[:2]
            ball = None
            if lines:
                _, x, y, _, _ = map(float, lines[0].split())
                ball = (x * w, y * h)
            items.append((img.name, COURT_COLOUR[src], cur, frames[refs[0]], frames[refs[1]], ball))
    return items


def score(preds, items):
    tp = fp = fn = 0
    for p, it in zip(preds, items):
        ball = it[5]
        hit = p is not None and ball is not None and (p[0] - ball[0]) ** 2 + (p[1] - ball[1]) ** 2 <= DIST ** 2
        tp += hit
        fp += p is not None and not hit
        fn += ball is not None and not hit
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return tp, fp, fn, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)


def court_filters(items, margin):
    """Per frame: function (x, y) -> True unless the point is more than `margin` px outside the court polygon."""
    out = []
    for _, court_colour, cur, *_ in items:
        res = detect_court(cur, court_colour)
        out.append(None if res is None else (lambda poly: lambda x, y: inside(poly, x, y) >= -margin)(res["polygon"]))
    return out


def run(items, courts=None, **kw):
    preds, ms = [], []
    for i, (_, _, cur, a, b, _) in enumerate(items):
        t = time.perf_counter()
        preds.append(bc.detect(cur, a, b, court=None if courts is None else courts[i], **kw))
        ms.append((time.perf_counter() - t) * 1000)
    return preds, float(np.median(ms))


def tune():
    items = load("train")
    balls = sum(it[5] is not None for it in items)
    print(f"train frames {len(items)}, balls {balls}")
    # where are the labelled balls relative to the court polygon? (decides the court-filter margin)
    d = []
    for _, court_colour, cur, _, _, ball in items:
        res = detect_court(cur, court_colour)
        if ball is not None and res is not None:
            d.append(inside(res["polygon"], *ball))
    d = np.array(d)
    print("ball signed distance to court polygon (px, + inside): pct 1/5/10/50:",
          np.percentile(d, [1, 5, 10, 50]).round(0), f" outside: {np.mean(d < 0):.2f}")
    grid = {"diff_t": [15, 25, 40], "lo": [(5, 60, 90), (10, 60, 90), (5, 90, 110), (10, 90, 110)],
            "area_ref": [25, 40, 60], "max_moving": [0.10, 0.20]}
    rows = []
    for vals in itertools.product(*grid.values()):
        kw = dict(zip(grid, vals))
        tp, fp, fn, p, r, f1 = score(run(items, **kw)[0], items)
        rows.append((f1, p, r, tp, fp, fn, kw))
    rows.sort(key=lambda x: -x[0])
    for f1, p, r, tp, fp, fn, kw in rows[:10]:
        print(f"F1 {f1:.3f} P {p:.2f} R {r:.2f} TP {tp} FP {fp} FN {fn}  {kw}")
    best = rows[0][6]
    for margin in (20, 40, 80, 150):
        tp, fp, fn, p, r, f1 = score(run(items, court_filters(items, margin), **best)[0], items)
        print(f"court margin {margin:>3}: F1 {f1:.3f} P {p:.2f} R {r:.2f} TP {tp} FP {fp} FN {fn}")


def cnn(items, weights=ROOT / "runs" / "ball5k_m12" / "weights" / "best.pt"):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    model.predict(items[0][2], imgsz=640, conf=CONF, verbose=False)  # warm-up (CUDA init)
    preds, ms = [], []
    for _, _, cur, *_ in items:
        t = time.perf_counter()
        r = model.predict(cur, imgsz=640, conf=CONF, verbose=False)[0]
        ms.append((time.perf_counter() - t) * 1000)
        if len(r.boxes):
            x, y = r.boxes.xywh[r.boxes.conf.argmax(), :2].tolist()
            preds.append((x, y))
        else:
            preds.append(None)
    return preds, float(np.median(ms))


def test():
    items = load("test")
    print(f"test frames {len(items)}, balls {sum(it[5] is not None for it in items)}")
    courts = court_filters(items, COURT_MARGIN)
    methods = {
        "1 motion only (3-frame diff)": dict(use_colour=False, use_shape=False),
        "2 colour only (HSV)": dict(use_motion=False, use_shape=False),
        "3 motion + colour": dict(use_shape=False),
        "4 + morphology + shape filters": dict(),
        "5 + court polygon": dict(courts=courts),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    rows, all_preds = [], {}
    for name, kw in methods.items():
        preds, ms = run(items, **kw)
        all_preds[name] = preds
        rows.append((name, *score(preds, items), ms))
    preds, ms = cnn(items)
    all_preds["CNN (YOLO11s ball5k_m12)"] = preds
    rows.append(("CNN (YOLO11s ball5k_m12)", *score(preds, items), ms))
    with open(OUT / "compare.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "TP", "FP", "FN", "precision", "recall", "F1", "ms_per_frame"])
        for name, tp, fp, fn, p, r, f1, ms in rows:
            wr.writerow([name, tp, fp, fn, f"{p:.3f}", f"{r:.3f}", f"{f1:.3f}", f"{ms:.1f}"])
            print(f"{name:<32} TP {tp:>3} FP {fp:>3} FN {fn:>3}  P {p:.2f} R {r:.2f} F1 {f1:.2f}  {ms:5.1f} ms")
    with open(OUT / "per_frame.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        names = list(all_preds)
        wr.writerow(["image", "ball_x", "ball_y"] + [f"{n}_{c}" for n in names for c in ("x", "y")])
        for i, it in enumerate(items):
            ball = it[5] or ("", "")
            row = [it[0], *(f"{v:.1f}" if v != "" else "" for v in ball)]
            for n in names:
                p = all_preds[n][i]
                row += [f"{p[0]:.1f}", f"{p[1]:.1f}"] if p else ["", ""]
            wr.writerow(row)
    figures(items, all_preds["4 + morphology + shape filters"], all_preds["CNN (YOLO11s ball5k_m12)"])


def label(img, text):
    cv2.rectangle(img, (0, 0), (len(text) * 9 + 8, 20), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def figures(items, classic, cnn_preds):
    """steps.jpg: the pipeline on one test frame; examples.jpg: green = label, red = classical, blue = CNN."""
    hits = [i for i, (p, it) in enumerate(zip(classic, items))
            if p and it[5] and (p[0] - it[5][0]) ** 2 + (p[1] - it[5][1]) ** 2 <= DIST ** 2]
    _, _, cur, a, b, ball = items[hits[0]]
    mov = bc.motion_mask(cur, a, b)
    col = bc.colour_mask(cur)
    cl = bc.clean(mov & col)
    cand = cur.copy()
    for c in bc.blobs(cl):
        cv2.circle(cand, (int(c["x"]), int(c["y"])), 8, (0, 0, 255) if bc.keep(c) else (128, 128, 128), 1)
    p = classic[hits[0]]
    cv2.circle(cand, (int(p[0]), int(p[1])), 12, (0, 255, 0), 2)
    gray = lambda m: cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    tiles = [label(cur.copy(), "1 frame t"), label(gray(mov), "2 3-frame difference (t-2, t, t+2)"),
             label(gray(col), "3 HSV colour mask"), label(gray(mov & col), "4 motion AND colour"),
             label(gray(cl), "5 closing 3x3"), label(cand, "6 blobs: red pass filters, green chosen")]
    cv2.imwrite(str(OUT / "steps.jpg"), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, 6, 2)]))

    picks = [i for i, it in enumerate(items) if it[5]][::7][:6]
    tiles = []
    for i in picks:
        img = items[i][2].copy()
        bx, by = map(int, items[i][5])
        cv2.circle(img, (bx, by), 14, (0, 255, 0), 2)
        for pr, colour in ((classic[i], (0, 0, 255)), (cnn_preds[i], (255, 128, 0))):
            if pr:
                cv2.drawMarker(img, (int(pr[0]), int(pr[1])), colour, cv2.MARKER_TILTED_CROSS, 14, 2)
        tiles.append(img)
    cv2.imwrite(str(OUT / "examples.jpg"), np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, 6, 2)]))


COURT_MARGIN = 80  # tune: the ball is outside the polygon in 94 % of train frames (in the air), so any margin hurts

if __name__ == "__main__":
    {"tune": tune, "test": test}[sys.argv[1]]()
