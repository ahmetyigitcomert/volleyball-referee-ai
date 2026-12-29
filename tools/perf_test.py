"""H7 - performance tests: how long a decision and the cutting of a match take on this computer.

  python tools/perf_test.py start                 opening the panel and the first decision
  python tools/perf_test.py clips                 decision time on 30 evenly spaced clips of every match
  python tools/perf_test.py cut <match video>     cutting time on the graphics card and on the CPU
Speed only: nothing here looks at whether a decision is right. Close the panel first, it shares the card.
Output: runs/perf/clips.csv (one row per clip), summary.csv, start.csv, cut.csv
"""
import csv
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from panel import guess_colour  # noqa: E402
from tools import court_view_clips as cutter  # noqa: E402
from tools import referee as rf  # noqa: E402

OUT = ROOT / "runs" / "perf"
N = 30


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def timed(fn, *args):
    t = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t


def decode(path):
    cap = cv2.VideoCapture(str(path))
    while cap.read()[0]:
        pass
    cap.release()


def start():
    """Waiting times before the first decision; the libraries load when the panel opens, the model on the first clip."""
    from ultralytics import YOLO
    clip = sorted((ROOT / "data" / "clips").glob("*/*.mp4"))[0]
    _, t_open = timed(lambda: subprocess.run([sys.executable, "-c", "import panel"], cwd=ROOT, check=True))
    (_, det), t_first = timed(lambda: rf.analyse(clip, "orange", "challenge", YOLO(str(rf.WEIGHTS))))
    model = YOLO(str(rf.WEIGHTS))
    rf.analyse(clip, "orange", "challenge", model)
    _, t_again = timed(rf.analyse, clip, "orange", "challenge", model)
    write("start.csv", [{"panel_open_s": round(t_open, 2), "first_clip_s": round(t_first, 2),
                         "same_clip_later_s": round(t_again, 2), "clip_s": round(det[1] / det[3], 2)}])


def clips():
    from ultralytics import YOLO
    folders = [d for d in sorted((ROOT / "data" / "clips").iterdir()) if d.is_dir()]
    picked = {d.name: (lambda c: [c[i] for i in np.linspace(0, len(c) - 1, N).astype(int)])(sorted(d.glob("*.mp4")))
              for d in folders}

    model = YOLO(str(rf.WEIGHTS))
    rf.analyse(picked[folders[0].name][0], "orange", "auto", model)  # warm-up: first use of both models is not timed

    rows = []
    for video, paths in picked.items():
        colour = guess_colour(paths)[0] or "orange"
        for p in paths:
            _, t_dec = timed(decode, p)
            det, t_det = timed(rf.detect, model, p)
            _, t_ch = timed(rf.analyse, p, colour, "challenge", model, det)
            _, t_auto = timed(rf.analyse, p, colour, "auto", model, det)
            _, n, h, fps = det
            rows.append({"video": video, "clip": p.name, "court_colour": colour, "height": h, "frames": n, "clip_s": round(n / fps, 2),
                         "decode_s": round(t_dec, 3), "detect_s": round(t_det, 3), "challenge_s": round(t_ch, 3),
                         "auto_s": round(t_auto, 3)})
        print(video, "done", flush=True)
    write("clips.csv", rows)

    summary = []
    for video in [*picked, "all"]:
        r = [x for x in rows if video in (x["video"], "all")]
        total = np.array([x["detect_s"] + x["challenge_s"] for x in r])
        summary.append({
            "video": video, "clips": len(r), "height": "/".join(str(h) for h in sorted({x["height"] for x in r})),
            "mean_clip_s": round(np.mean([x["clip_s"] for x in r]), 1),
            "detect_fps": round(sum(x["frames"] for x in r) / sum(x["detect_s"] for x in r)),
            "detect_s": round(np.mean([x["detect_s"] for x in r]), 2),
            "decode_s": round(np.mean([x["decode_s"] for x in r]), 2),
            "challenge_s": round(np.mean([x["challenge_s"] for x in r]), 2),
            "auto_s": round(np.mean([x["auto_s"] for x in r]), 2),
            "total_mean_s": round(total.mean(), 2), "total_median_s": round(float(np.median(total)), 2),
            "total_max_s": round(total.max(), 2)})
    write("summary.csv", summary)
    for x in summary:
        print(x)


def cut(video):
    rows = []
    for name, kit in (("GPU", cutter.GPU), ("CPU", cutter.CPU)):
        if name == "GPU" and cutter.pick_kit(video) is not cutter.GPU:
            print("no usable graphics card for this video")
            continue
        cutter.pick_kit = lambda _path, kit=kit: kit
        with tempfile.TemporaryDirectory() as tmp:
            out, t = timed(cutter.process, video, Path(tmp))
            made = list(out.glob("*.mp4"))
            rows.append({"video": video.name, "on": name, "clips": len(made), "seconds": round(t, 1),
                         "size_mb": round(sum(p.stat().st_size for p in made) / 1e6)})
        print(rows[-1], flush=True)
    write("cut.csv", rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["start"]:
        start()
    elif sys.argv[1:] == ["clips"]:
        clips()
    elif len(sys.argv) == 3 and sys.argv[1] == "cut":
        cut(Path(sys.argv[2]))
    else:
        sys.exit(__doc__)
