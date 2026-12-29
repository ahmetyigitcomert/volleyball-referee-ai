"""Measure capture FPS per resolution and preprocessing cost per mode; writes a CSV to logs/."""
import csv
import time

from camera import preprocess as pp
from camera.camera_app import ROOT, open_source, stamp

RESOLUTIONS = [(640, 480), (1280, 720), (1920, 1080)]


def run(source=0, frames=120):
    rows = []
    for w, h in RESOLUTIONS:
        cap = open_source(source, w, h)
        if not cap.isOpened():
            print(f"{w}x{h}: could not open source")
            continue
        for _ in range(10):  # warm-up, first frames are slow
            cap.read()

        n, frame = 0, None
        t0 = time.perf_counter()
        for _ in range(frames):
            ok, f = cap.read()
            if not ok:
                break
            frame, n = f, n + 1
        capture_fps = n / (time.perf_counter() - t0)
        cap.release()
        if frame is None:
            print(f"{w}x{h}: no frames")
            continue

        row = {"requested": f"{w}x{h}",
               "actual": f"{frame.shape[1]}x{frame.shape[0]}",
               "capture_fps": round(capture_fps, 1)}
        for mode in pp.MODES[1:]:
            t0 = time.perf_counter()
            for _ in range(50):
                pp.apply(frame, mode)
            row[f"{mode}_ms"] = round((time.perf_counter() - t0) / 50 * 1000, 2)
        rows.append(row)
        print(row)

    if rows:
        path = ROOT / "logs" / f"fps_test_{stamp()}.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: logs/{path.name}")
