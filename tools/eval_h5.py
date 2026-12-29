"""H5 evaluation: automatic floor-contact frame vs. the hand-marked one in data/events.csv, then IN/OUT end to end.

  python tools/eval_h5.py dev     # parameter search on match 2 only (78 contacts + its no-contact clips)
  python tools/eval_h5.py test    # chosen parameters, once on matches 3 and 4 (match 2 reported too)
  set H5_DET=det first to use the candidates of the older model ball5k_m1234b (default runs/h5/det_m1234c)

Needs the cached candidates of tools/h5_detect.py. Contact metrics on clips with a marked contact
(IN/OUT/BELIRSIZ): found rate, |frame error| <= 2 / <= 5, median error; on NO_CONTACT clips: false contacts.
IN/OUT end to end (IN/OUT clips): ball point = trajectory point at the found frame (also filled frames),
court polygon of that frame, BELIRSIZ within BAND px (360p) of the boundary. Writes runs/h5/<mode>.csv.
"""
import csv
import itertools
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import trajectory as tr  # noqa: E402
from pipeline.court import detect_court, inside  # noqa: E402
from tools.h5_persons import attach_persons  # noqa: E402

DET = ROOT / "runs" / "h5" / os.environ.get("H5_DET", "det_m1234c")
COURT_COLOUR = {"videoplayback": "orange", "videoplayback (1)": "beige",
                "match3_italya_turkiye": "orange", "match4_bauru_osasco": "orange"}
DEV, TEST = {"videoplayback (1)"}, {"match3_italya_turkiye", "match4_bauru_osasco"}
BAND = 3


def load(videos):
    index = {r["clip"]: r for r in csv.DictReader(open(DET / "index.csv", encoding="utf-8"))}
    items = []
    for e in csv.DictReader(open(ROOT / "data" / "events.csv", encoding="utf-8")):
        v = Path(e["video"]).stem
        if v not in videos or e["clip"] not in index:
            continue
        cands = {}
        for r in csv.DictReader(open(DET / f"{Path(e['clip']).stem}.csv")):
            cands.setdefault(int(r["frame"]), []).append(tuple(float(r[k]) for k in ("x", "y", "w", "h", "conf")))
        ix = index[e["clip"]]
        it = {"video": v, "clip": e["clip"], "truth": e["decision"],
              "frame": int(e["contact_frame"]) if e["contact_frame"] else None,
              "cands": cands, "n": int(ix["n_frames"]), "height": int(ix["height"])}
        it["x"], it["y"], it["scale"] = tr.linked(cands, it["n"], it["height"])  # independent of contact params
        cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / v / e["clip"]))
        it["fps"] = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        items.append(it)
    attach_persons(items)  # person boxes at the push frames (feet-level test of the automatic mode)
    return items


def contact_scores(items, mode="auto"):
    errs, found, n_marked, false_c, n_none = [], 0, 0, 0, 0
    for it in items:
        c = (tr.contact(it["x"], it["y"], it["fps"], it["persons"]) if mode == "auto"
             else tr.lowest_point(it["x"], it["y"], it["fps"]))[0]
        if it["frame"] is None:
            n_none += 1
            false_c += c is not None
        else:
            n_marked += 1
            if c is not None:
                found += 1
                errs.append(c - it["frame"])
    a = np.abs(errs) if errs else np.array([np.inf])
    return {"marked": n_marked, "found": found, "within2": int(np.sum(a <= 2)), "within5": int(np.sum(a <= 5)),
            "median_abs": float(np.median(a)), "no_contact": n_none, "false_contact": false_c,
            "right": int(np.sum(a <= 5)) + n_none - false_c}


def fmt(s):
    m = max(s["marked"], 1)
    return (f"found {s['found']}/{s['marked']}  |err|<=2: {s['within2']} ({s['within2'] / m:.0%})  "
            f"<=5: {s['within5']} ({s['within5'] / m:.0%})  median |err| {s['median_abs']:.1f}  "
            f"false contact {s['false_contact']}/{s['no_contact']}")


def dev():
    items = load(DEV)
    grid = {"K": [4, 6, 8], "DV_MIN": [1.5, 2.5, 4.0], "VIN_MIN": [0.5, 1.5], "RISE_MAX": [30, 50, 80],
            "PICK": ["first", "strongest", "last"], "GAP_MAX": [10, 20]}
    rows = []
    for vals in itertools.product(*grid.values()):
        for k, v in zip(grid, vals):
            setattr(tr, k, v)
        s = contact_scores(items)
        rows.append((s["right"], s["within5"], s["within2"], dict(zip(grid, vals)), s))
    rows.sort(key=lambda r: r[:3], reverse=True)
    for r in rows[:8]:
        print(r[3], "->", f"right {r[0]}/{len(items)} ", fmt(r[4]))


def contact_court(it, mode):
    """(status, frame, ball point in 360p px, court dict of that frame, scale); status None when all were found."""
    t = tr.track(it["cands"], it["n"], it["height"], it["fps"], it["persons"])
    k = {"auto": t["contact"], "challenge": t["challenge"], "marked": it["frame"]}[mode]
    if k is None:
        return "NO_CONTACT", None, None, None, t["scale"]
    bx, by = {"auto": t["point"], "challenge": t["challenge_point"], "marked": (t["x"][k], t["y"][k])}[mode]
    if np.isnan(by):
        return "NO_BALL", k, None, None, t["scale"]
    cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / it["video"] / it["clip"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, frame = cap.read()
    cap.release()
    court = detect_court(frame, COURT_COLOUR[it["video"]]) if ok else None
    return ("NO_COURT" if court is None else None), k, (bx, by), court, t["scale"]


def decide_all(items, mode="auto"):
    """IN/OUT/BELIRSIZ/NO_BALL/NO_CONTACT per IN/OUT clip, from the trajectory point at the contact frame.
    mode: auto | challenge | marked (hand-marked frame = upper bound)."""
    out = []
    for it in items:
        if it["truth"] not in ("IN", "OUT"):
            continue
        status, _, pt, court, s = contact_court(it, mode)
        if status:
            out.append((it, status, None))
            continue
        d = inside(court["polygon"], pt[0] / s, pt[1] / s) * s
        out.append((it, "BELIRSIZ" if abs(d) <= BAND else ("IN" if d > 0 else "OUT"), round(d, 1)))
    return out


def summary(dec, label):
    n = len(dec)
    ok = sum(d == it["truth"] for it, d, _ in dec)
    decided = [(it, d) for it, d, _ in dec if d in ("IN", "OUT")]
    print(f"  {label}: correct {ok}/{n} = {ok / max(n, 1):.2f}   among decided "
          f"{sum(d == it['truth'] for it, d in decided)}/{len(decided)}")
    for t in ("IN", "OUT"):
        sub = [d for it, d, _ in dec if it["truth"] == t]
        print(f"    truth {t:<3} ({len(sub)}):",
              {k: sub.count(k) for k in ("IN", "OUT", "BELIRSIZ", "NO_BALL", "NO_CONTACT", "NO_COURT")})


def test():
    rows = []
    for name, videos in (("match2 (dev)", DEV), ("match3", {"match3_italya_turkiye"}),
                         ("match4", {"match4_bauru_osasco"}), ("match3+4 (test)", TEST)):
        items = load(videos)
        print(f"\n===== {name}")
        print(f"contact, automatic mode: {fmt(contact_scores(items))}")
        print(f"contact, challenge mode: {fmt(contact_scores(items, 'challenge'))}")
        res = {m: decide_all(items, m) for m in ("marked", "challenge", "auto")}
        summary(res["marked"], f"IN/OUT, hand-marked frame + trajectory point (band {BAND})")
        summary(res["challenge"], f"IN/OUT, CHALLENGE mode (band {BAND})")
        summary(res["auto"], f"IN/OUT, AUTOMATIC mode (band {BAND})")
        if name in ("match2 (dev)", "match3+4 (test)"):
            for m in ("challenge", "auto"):
                for it, d, dist in res[m]:
                    t = tr.track(it["cands"], it["n"], it["height"], it["fps"], it["persons"])
                    rows.append((name, m, it["clip"], it["truth"], it["frame"],
                                 t["challenge" if m == "challenge" else "contact"], d, dist))
    with open(DET.parent / f"test_{DET.name}.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([("set", "mode", "clip", "truth", "true_frame", "found_frame", "decision", "dist"),
                                  *rows])


if __name__ == "__main__":
    {"dev": dev, "test": test}[sys.argv[1]]()
