"""H5 review figures for the dev match (match 2 only): height curves and contact frames.

  python tools/h5_plots.py

runs/h5/review/curves_XX.png  12 clips per page: bottom-of-ball height (360p px, up = higher in the image) over
                              frames. grey = all CNN candidates, blue = linked + smoothed track, orange = filled
                              gap, green line = hand-marked contact, red dashed = automatic contact,
                              triangles = detected pushes (filled red = passes the bounce test inside the
                              time window, grey = rejected); light grey band = time window before the clip end.
runs/h5/review/frames_XX.png  clips whose automatic contact is missing or > 5 frames off: hand-marked frame (left)
                              and automatic frame (right) with the track point and the court polygon.
runs/h5/review/dev.csv        per clip: truth, marked frame, automatic frame, error.
"""
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import trajectory as tr  # noqa: E402
from pipeline.court import detect_court  # noqa: E402
from tools.eval_h5 import DET, DEV, COURT_COLOUR, contact_scores, fmt, load  # noqa: E402

OUT = ROOT / "runs" / "h5" / ("review" if DET.name == "det" else f"review_{DET.name}")


def short(clip):
    return clip.split("_clip")[1].split("_")[0]


def curves(items, tracks):
    for p in range(0, len(items), 12):
        fig, axes = plt.subplots(4, 3, figsize=(15, 13))
        for ax, it, t in zip(axes.flat, items[p:p + 12], tracks[p:p + 12]):
            s = t["scale"]
            for f, boxes in it["cands"].items():
                for x, y, w, h, c in boxes:
                    ax.plot(f, (y + h / 2) * s, ".", color="0.75", ms=3)
            y = t["y"]
            ax.plot(np.where(t["filled"], np.nan, y), "-", color="tab:blue", lw=1.5)
            ax.plot(np.where(t["filled"], y, np.nan), "-", color="tab:orange", lw=2)
            for e in t["events"]:
                ok = tr.is_bounce(e) and tr.in_window(e, it["n"], it["fps"]) and tr.at_feet(e, it["persons"])
                ax.plot(e["frame"], e["point"][1], "v", ms=9, mfc="tab:red" if ok else "none",
                        mec="tab:red" if ok else "0.4", mew=1.5)
            if it["frame"] is not None:
                ax.axvline(it["frame"], color="tab:green", lw=2)
            if t["contact"] is not None:
                ax.axvline(t["contact"], color="tab:red", ls="--", lw=2)
            err = "" if it["frame"] is None or t["contact"] is None else f"  err {t['contact'] - it['frame']:+d}"
            ax.set_title(f"clip {short(it['clip'])}  {it['truth']}{err}", fontsize=10)
            ax.axvspan(it["n"] - tr.END_WIN[1] * it["fps"], it["n"] - tr.END_WIN[0] * it["fps"], color="0.92", zorder=0)
            ax.set_ylim(360, 0)
            ax.set_xlim(0, it["n"])
            ax.tick_params(labelsize=7)
        for ax in axes.flat[len(items[p:p + 12]):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(OUT / f"curves_{p // 12 + 1:02d}.png", dpi=70)
        plt.close(fig)


def frame_at(it, k, t, point=None):
    cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / it["video"] / it["clip"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    cap.release()
    if not ok:
        return np.zeros((360, 640, 3), np.uint8)
    court = detect_court(f, COURT_COLOUR[it["video"]])
    if court is not None:
        cv2.polylines(f, [np.int32(court["polygon"])], True, (0, 255, 0), 1)
    px, py = point if point is not None else (t["x"][k], t["y"][k])
    if not np.isnan(py):
        cv2.circle(f, (int(px / t["scale"]), int(py / t["scale"])), 8, (0, 0, 255), 2)
    return cv2.resize(f, (640, 360))


def frames(bad, tracks_by_clip):
    for p in range(0, len(bad), 6):
        rows = []
        for it in bad[p:p + 6]:
            t = tracks_by_clip[it["clip"]]
            left = frame_at(it, it["frame"], t)
            right = frame_at(it, t["contact"], t, t["point"]) if t["contact"] is not None else np.zeros_like(left)
            for img, txt in ((left, f"{short(it['clip'])} {it['truth']} marked {it['frame']}"),
                             (right, f"auto {t['contact']}")):
                cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            rows.append(np.hstack([left, right]))
        cv2.imwrite(str(OUT / f"frames_{p // 6 + 1:02d}.png"), np.vstack(rows), [cv2.IMWRITE_PNG_COMPRESSION, 3])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = load(DEV)
    print("contact:", fmt(contact_scores(items)))
    tracks = [tr.track(it["cands"], it["n"], it["height"], it["fps"], it["persons"]) for it in items]
    curves(items, tracks)
    by_clip = {it["clip"]: t for it, t in zip(items, tracks)}
    bad = [it for it, t in zip(items, tracks) if it["frame"] is not None
           and (t["contact"] is None or abs(t["contact"] - it["frame"]) > 5)]
    frames(bad, by_clip)
    with open(OUT / "dev.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(("clip", "truth", "marked", "auto", "error"))
        for it, t in zip(items, tracks):
            e = None if it["frame"] is None or t["contact"] is None else t["contact"] - it["frame"]
            w.writerow((it["clip"], it["truth"], it["frame"], t["contact"], e))
    print(f"{len(items)} clips, {len(bad)} with missing / >5-frame contact -> {OUT}")


if __name__ == "__main__":
    main()
