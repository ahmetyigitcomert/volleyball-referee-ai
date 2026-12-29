"""Live camera / video viewer with FPS, preprocessing modes, snapshots and recording."""
import time
from datetime import datetime
from pathlib import Path

import cv2

from camera import preprocess as pp

ROOT = Path(__file__).resolve().parent.parent
SNAP_DIR = ROOT / "snapshots"
REC_DIR = ROOT / "recordings"

HELP = """Keys:
  0-5  mode: 0 raw, 1 gray, 2 gamma, 3 histeq, 4 gauss, 5 median
  + -  change gamma
  S    snapshot (raw + processed)
  C    comparison grid of all modes
  R    start / stop video recording (raw frames)
  Q    quit"""


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def open_source(source, width=None, height=None):
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)  # DirectShow opens webcams faster on Windows
        if width and height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        cap = cv2.VideoCapture(source)
    return cap


def run(source=0, width=None, height=None, gamma=1.5):
    cap = open_source(source, width, height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0:  # webcams often report 0 or -1
        src_fps = 30.0
    delay = 1 if isinstance(source, int) else max(1, int(1000 / src_fps))  # play files at real speed
    mode, writer, fps = 0, None, 0.0
    prev = time.perf_counter()
    print(HELP)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out = pp.apply(frame, pp.MODES[mode], gamma)
        if writer:
            writer.write(frame)

        now = time.perf_counter()
        inst = 1.0 / max(now - prev, 1e-6)
        fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst  # smoothed FPS
        prev = now

        view = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if out.ndim == 2 else out.copy()
        info = f"FPS {fps:.1f} | {frame.shape[1]}x{frame.shape[0]} | {pp.MODES[mode]} | gamma {gamma:.1f}"
        cv2.putText(view, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if writer:
            cv2.putText(view, "REC", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow("Volleyball Referee AI", view)

        key = cv2.waitKey(delay) & 0xFF
        if key in (ord("q"), 27):
            break
        elif ord("0") <= key <= ord("5"):
            mode = key - ord("0")
        elif key in (ord("+"), ord("=")):
            gamma = min(gamma + 0.1, 3.0)
        elif key == ord("-"):
            gamma = max(gamma - 0.1, 0.1)
        elif key == ord("s"):
            t = stamp()
            cv2.imwrite(str(SNAP_DIR / f"{t}_raw.png"), frame)
            if mode != 0:
                cv2.imwrite(str(SNAP_DIR / f"{t}_{pp.MODES[mode]}.png"), out)
            print(f"Snapshot saved: snapshots/{t}_*.png")
        elif key == ord("c"):
            path = SNAP_DIR / f"{stamp()}_grid.png"
            cv2.imwrite(str(path), pp.comparison_grid(frame, gamma))
            print(f"Comparison grid saved: {path.name}")
        elif key == ord("r"):
            if writer:
                writer.release()
                writer = None
                print("Recording stopped")
            else:
                path = REC_DIR / f"{stamp()}.mp4"
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
                print(f"Recording: recordings/{path.name}")

    if writer:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()
