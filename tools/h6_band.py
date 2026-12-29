"""H6 - IN/OUT/BELIRSIZ decision: the "ball touches the line" rule and the BELIRSIZ band.

  python tools/h6_band.py dev     # match 2 only: records, coverage-accuracy curves, choice of the band
  python tools/h6_band.py test    # chosen band, once on matches 3+4 (only after the user approves)

d = signed distance of the ball point (bottom of the ball) to the court boundary, 360p px, > 0 inside.
The boundary is the outer edge of the lines (H3). Rule: the ball is IN when any part of it touches the line,
so a ball whose contact point is up to one radius outside the line is still IN: d_rule = d + R * diameter,
R = 0.5 (not tuned). The decision is BELIRSIZ when |d_rule| <= b. Compared variants:
  1. fixed band, without the rule:  d,      b = C
  2. rule + fixed band:             d_rule, b = C
  3. rule + adaptive band:          d_rule, b = C + A * diameter + S * speed
     diameter = ball box size at the contact (360p px), speed = image speed of the ball around the contact
     (px/frame; one frame of contact error moves the point by about this much).
Coverage = decided (IN/OUT) / all IN/OUT clips, accuracy = correct / decided.
Target (a): the widest coverage with accuracy >= TARGET on match 2. Writes runs/h6/.
"""
import csv
import itertools
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import decision as dm  # noqa: E402
from tools import eval_h5 as ev  # noqa: E402

OUT = ROOT / "runs" / "h6"
MODES = ("challenge", "auto", "marked")
R = dm.R  # ball radius = half the box size: a ball touching the line is IN
TARGET = 0.90
GRID = {"C": np.arange(0, 21, 1.0), "A": [0, 0.25, 0.5, 0.75, 1.0], "S": [0, 0.25, 0.5, 1.0, 1.5, 2.0]}


def features(it, k):
    """Ball diameter and image speed (360p px) around frame k."""
    return dm.ball_features(it["cands"], it["x"], it["y"], k, it["height"])


def nearest_line(poly, pt):
    """Court line closest to the ball: near (bottom end line), far (top end line), side, or frame
    (a polygon edge that is only the picture border)."""
    w, h = 640.0, 360.0  # every clip is 16:9
    best, name = np.inf, ""
    cy = poly[:, 1].mean()
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        ab, ap = b - a, np.asarray(pt) - a
        t = np.clip(ap @ ab / max(ab @ ab, 1e-9), 0, 1)
        dist = np.hypot(*(ap - t * ab))
        if dist < best:
            border = (max(a[0], b[0]) < 2 or min(a[0], b[0]) > w - 2 or max(a[1], b[1]) < 2
                      or min(a[1], b[1]) > h - 2)  # the edge runs along one side of the picture
            name = ("frame" if border else "side" if abs(ab[1]) > abs(ab[0])
                    else "near" if (a[1] + b[1]) / 2 > cy else "far")
            best = dist
    return name


def records(videos, tag):
    path = OUT / f"records_{tag}.csv"
    if path.exists():
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        for r in rows:
            for k in ("dist", "diam", "speed", "bx", "by"):
                r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
        return rows
    items = [it for it in ev.load(videos) if it["truth"] in ("IN", "OUT")]
    rows = []
    for mode in MODES:
        for it in items:
            status, k, pt, court, s = ev.contact_court(it, mode)
            r = {"mode": mode, "clip": it["clip"], "truth": it["truth"], "status": status or "OK",
                 "true_frame": it["frame"], "frame": k, "dist": np.nan, "diam": np.nan, "speed": np.nan,
                 "line": "", "bx": "", "by": "", "polygon": ""}
            if not status:
                poly = court["polygon"].reshape(-1, 2) * s
                r.update(dist=round(float(ev.inside(poly, *pt)), 2), line=nearest_line(poly, pt),
                         bx=round(pt[0], 2), by=round(pt[1], 2), polygon=json.dumps(np.round(poly, 2).tolist()))
                r["diam"], r["speed"] = features(it, k)
            rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def arrays(rows, mode):
    sub = [r for r in rows if r["mode"] == mode]
    d = np.array([r["dist"] for r in sub])
    truth_in = np.array([r["truth"] == "IN" for r in sub])
    diam = np.array([r["diam"] for r in sub])
    diam = np.where(np.isnan(diam), np.nanmedian(diam), diam)
    speed = np.array([r["speed"] for r in sub])
    speed = np.where(np.isnan(speed), np.nanmedian(speed), speed)
    return d, truth_in, diam, speed


def score(d, truth_in, band):
    """d NaN (no contact / no ball / no court) is never decided."""
    decided = ~np.isnan(d) & (np.abs(np.nan_to_num(d)) > band)
    correct = decided & ((d > 0) == truth_in)
    n = len(d)
    return decided.sum() / n, correct.sum() / max(decided.sum(), 1), int(correct.sum()), int(decided.sum()), n


def fixed_curve(d, truth_in):
    return [(c, *score(d, truth_in, c)) for c in GRID["C"]]


def adaptive_curve(d, truth_in, diam, speed):
    return [((c, a, s), *score(d, truth_in, c + a * diam + s * speed))
            for c, a, s in itertools.product(*GRID.values())]


def best(curve, target=TARGET):
    """Widest coverage with accuracy >= target; ties: fewer and smaller parameters."""
    ok = [r for r in curve if r[2] >= target]
    if not ok:
        return None
    return max(ok, key=lambda r: (r[1], r[2], -np.sum(np.atleast_1d(r[0]))))


def frontier(curve):
    """Best accuracy reachable at each coverage (upper staircase), for plotting."""
    pts = sorted({(round(r[1], 4), round(r[2], 4)) for r in curve}, reverse=True)
    out, top = [], -1
    for cov, acc in pts:
        if acc > top:
            out.append((cov, acc))
            top = acc
    return sorted(out)


def variants(d, truth_in, diam, speed):
    """(name, curve) of the three compared decision rules."""
    dr = d + R * diam
    return [("sabit bant", fixed_curve(d, truth_in)), ("kural + sabit bant", fixed_curve(dr, truth_in)),
            ("kural + değişken bant (en iyi)", adaptive_curve(dr, truth_in, diam, speed))]


CHOSEN = dm.BAND  # (C, A, S), chosen on match 2 (dev); the system uses them from pipeline/decision.py
# the other two variants at their match-2 choice, for the comparison on the test matches: (rule?, C)
COMPARE = {"challenge": {"sabit bant": (False, 18.0), "kural + sabit bant": (True, 5.0)},
           "auto": {"sabit bant": (False, 19.0), "kural + sabit bant": (True, 9.0)}}


def decide(rows, mode, params, shift=(0.0, 0.0)):
    """Rule + band with the given params; the court polygon can be moved by shift px (robustness test)."""
    c, a, s = params
    d, truth_in, diam, speed = arrays(rows, mode)
    if shift != (0.0, 0.0):
        sub = [r for r in rows if r["mode"] == mode]
        d = np.array([ev.inside(np.float32(np.array(json.loads(r["polygon"])) + shift), r["bx"], r["by"])
                      if r["status"] == "OK" else np.nan for r in sub])
    return score(d + R * diam, truth_in, c + a * diam + s * speed)


def shift_test(rows, mode, params):
    base = decide(rows, mode, params)
    print(f"  court shift test, {mode} {params}: no shift coverage {base[3]}/{base[4]} accuracy {base[1]:.2f}")
    for m in (1, 2, 3):
        res = [decide(rows, mode, params, (m * np.cos(t), m * np.sin(t))) for t in np.arange(8) * np.pi / 4]
        acc, cov = [r[1] for r in res], [r[0] for r in res]
        print(f"    {m} px in 8 directions: accuracy {min(acc):.2f}-{max(acc):.2f}, coverage {min(cov):.2f}-{max(cov):.2f}")


def dev():
    rows = records(ev.DEV, "dev")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, mode in zip(axes, MODES):
        d, truth_in, diam, speed = arrays(rows, mode)
        n = len(d)
        print(f"\n===== match 2, {mode} mode ({n} IN/OUT contacts; never decidable: {int(np.isnan(d).sum())})")
        print(f"  ball diameter median {np.median(diam):.1f} px (IQR {np.percentile(diam, 25):.1f}-"
              f"{np.percentile(diam, 75):.1f}), speed median {np.median(speed):.1f} px/frame")
        for name, curve in variants(d, truth_in, diam, speed):
            b = best(curve)
            print(f"  {name:<22}" + (f"accuracy {TARGET:.0%} not reachable" if b is None else
                  f"params {np.round(b[0], 2)} -> coverage {b[4]}/{n} = {b[1]:.2f}, accuracy {b[3]}/{b[4]} = {b[2]:.2f}"))
            fr = frontier(curve) if "değişken" in name else [(r[1], r[2]) for r in curve]
            ax.plot(*zip(*fr), "-" if "değişken" in name else "o-", ms=3, label=name)
        sub = [r for r in rows if r["mode"] == mode]
        for line in ("near", "far", "side"):
            m = np.array([r["line"] == line for r in sub])
            for name, dd in (("d", d), ("d_rule", d + R * diam)):
                wrong = m & ~np.isnan(dd) & ((dd > 0) != truth_in)
                print(f"    {line:<4} ({m.sum():2d}) {name:<6} wrong at band 0: IN->OUT {int((wrong & truth_in).sum())}, "
                      f"OUT->IN {int((wrong & ~truth_in).sum())}")
        ax.axhline(TARGET, color="0.6", ls=":", lw=1)
        ax.set_xlabel("kapsama (karar verilen / tüm IN-OUT)")
        ax.set_ylabel("doğruluk (karar verilenlerde)")
        ax.set_title({"challenge": "itiraz modu", "auto": "otomatik mod", "marked": "elle işaretli temas (üst sınır)"}[mode])
        ax.set_xlim(0, 1)
        ax.set_ylim(0.6, 1.01)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left", fontsize=9)
    for mode, params in CHOSEN.items():
        shift_test(rows, mode, params)
    fig.tight_layout()
    fig.savefig(OUT / "curve_dev.png", dpi=110)
    print(f"\nfigure: {OUT / 'curve_dev.png'}")


def test():
    """Once, after the user approves: matches 3+4 with the parameters fixed on match 2."""
    rows = records(ev.TEST, "test")
    for mode in ("challenge", "auto", "marked"):
        d, truth_in, diam, speed = arrays(rows, mode)
        n = len(d)
        print(f"\n===== matches 3+4, {mode} mode ({n} IN/OUT contacts; never decidable: {int(np.isnan(d).sum())})")
        for c in (0, 3):
            cov, acc, ok, dec, _ = score(d, truth_in, c)
            print(f"  H5 decision, fixed band {c} px: coverage {dec}/{n} = {cov:.2f}, accuracy {ok}/{dec} = {acc:.2f}")
        for name, (rule, c) in COMPARE.get(mode, {}).items():
            cov, acc, ok, dec, _ = score(d + (R * diam if rule else 0), truth_in, c)
            print(f"  {name:<20} C {c:4.1f}: coverage {dec}/{n} = {cov:.2f}, accuracy {ok}/{dec} = {acc:.2f}")
        if mode in CHOSEN:
            cov, acc, ok, dec, _ = decide(rows, mode, CHOSEN[mode])
            print(f"  CHOSEN {CHOSEN[mode]}: coverage {dec}/{n} = {cov:.2f}, accuracy {ok}/{dec} = {acc:.2f}")
            shift_test(rows, mode, CHOSEN[mode])


if __name__ == "__main__":
    {"dev": dev, "test": test}[sys.argv[1]]()
