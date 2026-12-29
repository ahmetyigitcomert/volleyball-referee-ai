"""Minimal ball labeling tool (OpenCV). Reads/writes YOLO labels made by tools/prelabel.py.

  python tools/label_tool.py data/frames_label/match1_train

Mouse: left-drag = draw ball box (replaces the old one), right-click = delete box
Keys : D / Space / Right = next     A / Left = previous     X = delete box
       P = play/stop the +-8 neighbouring frames from the clip (a moving ball is easy to spot)
       F = jump to first unchecked   Q / Esc = quit (everything is saved as you go)
A magnifier in the corner shows the area under the mouse 4x enlarged.
A frame with no box is saved as an empty label file (no ball visible).
Checked frames are listed in <folder>/checked.txt, so you can stop and continue later.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

VIEW_W = 1280  # window width: 640x360 frames are shown 2x, 1920x1080 frames 2/3x
RIGHT, LEFT = 2555904, 2424832  # arrow keys from cv2.waitKeyEx on Windows
CLIPS = Path(__file__).resolve().parent.parent / "data" / "clips"
NEIGHBOURS = 8  # frames before/after shown by P
MAG_SRC, MAG_OUT = 60, 240  # magnifier: 60x60 px of the window picture -> 240x240 (4x)


def load_neighbours(img_path):
    """Frames around this one from its source clip. Name: <clip stem>_<hh-mm-ss>_f<index>.jpg"""
    clip_stem, _, idx = img_path.stem.rsplit("_", 2)
    clip = CLIPS / clip_stem.rsplit("_clip", 1)[0] / f"{clip_stem}.mp4"
    cap = cv2.VideoCapture(str(clip))
    first = max(0, int(idx[1:]) - NEIGHBOURS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames = []
    for k in range(2 * NEIGHBOURS + 1):
        ok, f = cap.read()
        if not ok:
            break
        frames.append((first + k - int(idx[1:]), f))
    cap.release()
    return frames


def read_box(path):
    t = path.read_text().split() if path.exists() else []
    return tuple(map(float, t[1:5])) if t else None


def write_box(path, box):
    path.write_text(f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n" if box else "")


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/frames_label/match1_train")
    images = sorted((folder / "images").glob("*.jpg"))
    lbl_dir = folder / "labels"
    lbl_dir.mkdir(exist_ok=True)
    checked_file = folder / "checked.txt"
    checked = set(checked_file.read_text().splitlines()) if checked_file.exists() else set()  # names may contain spaces
    if not images:
        raise SystemExit(f"No images in {folder / 'images'}")

    state = {"box": None, "drag": None, "cur": None, "mouse": None, "play": False}
    VW, VH = VIEW_W, 720  # size of the window picture (set again for every frame)

    def on_mouse(event, x, y, flags, _):
        state["mouse"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drag"], state["cur"] = (x, y), (x, y)
            state["play"] = False  # boxes are drawn on the labelled frame itself
        elif event == cv2.EVENT_MOUSEMOVE and state["drag"]:
            state["cur"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["drag"]:
            (x1, y1), (x2, y2) = state["drag"], (x, y)
            state["drag"] = None
            if abs(x2 - x1) >= 3 and abs(y2 - y1) >= 3:  # ignore accidental clicks
                x1, x2 = sorted((max(0, x1), min(VW, x2)))
                y1, y2 = sorted((max(0, y1), min(VH, y2)))
                state["box"] = ((x1 + x2) / 2 / VW, (y1 + y2) / 2 / VH,
                                (x2 - x1) / VW, (y2 - y1) / VH)
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["box"] = None

    win = "Ball labeling (D next, A back, X delete, P play, Q quit)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    def first_unchecked():
        return next((i for i, p in enumerate(images) if p.name not in checked), len(images) - 1)

    i = first_unchecked()
    while True:
        img_path = images[i]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        frame = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
        H, W = frame.shape[:2]
        VW, VH = VIEW_W, round(H * VIEW_W / W)
        state["box"] = read_box(lbl_path)
        start_box = state["box"]
        state["play"], neighbours, tick = False, None, 0

        while True:
            shown, offset = frame, 0
            if state["play"]:
                if neighbours is None:
                    neighbours = load_neighbours(img_path)
                if neighbours:
                    offset, shown = neighbours[(tick // 4) % len(neighbours)]  # ~8 fps slow motion
                    tick += 1
            view = cv2.resize(shown, (VW, VH), interpolation=cv2.INTER_NEAREST if VW >= W else cv2.INTER_AREA)
            if state["box"]:
                x, y, w, h = state["box"]
                p1 = (int((x - w / 2) * VW), int((y - h / 2) * VH))
                p2 = (int((x + w / 2) * VW), int((y + h / 2) * VH))
                cv2.rectangle(view, p1, p2, (0, 255, 0), 1)
                cv2.circle(view, ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2), max(p2[0] - p1[0], 20), (0, 255, 0), 1)
            if state["drag"]:
                cv2.rectangle(view, state["drag"], state["cur"], (0, 255, 255), 1)
            if state["mouse"] and not state["drag"]:  # magnifier in the corner away from the mouse
                mx, my = state["mouse"]
                pad = cv2.copyMakeBorder(view, MAG_SRC, MAG_SRC, MAG_SRC, MAG_SRC, cv2.BORDER_CONSTANT)
                mag = cv2.resize(pad[my + MAG_SRC // 2:my + MAG_SRC * 3 // 2, mx + MAG_SRC // 2:mx + MAG_SRC * 3 // 2],
                                 (MAG_OUT, MAG_OUT), interpolation=cv2.INTER_NEAREST)
                c = MAG_OUT // 2
                cv2.line(mag, (c - 12, c), (c - 4, c), (0, 0, 255), 1)
                cv2.line(mag, (c + 4, c), (c + 12, c), (0, 0, 255), 1)
                cv2.line(mag, (c, c - 12), (c, c - 4), (0, 0, 255), 1)
                cv2.line(mag, (c, c + 4), (c, c + 12), (0, 0, 255), 1)
                vx = 10 if mx > VW // 2 else VW - MAG_OUT - 10
                vy = VH - MAG_OUT - 10
                view[vy:vy + MAG_OUT, vx:vx + MAG_OUT] = mag
                cv2.rectangle(view, (vx, vy), (vx + MAG_OUT, vy + MAG_OUT), (255, 255, 255), 1)
            status = (f"{i + 1}/{len(images)}  checked {len(checked)}  "
                      f"{'BALL' if state['box'] else 'NO BALL'}  {'(checked)' if img_path.name in checked else ''}")
            if state["play"]:
                status += f"  PLAY {offset:+d}" + ("  <- labelled frame" if offset == 0 else "")
            cv2.rectangle(view, (0, 0), (len(status) * 11 + 10, 30), (0, 0, 0), -1)
            cv2.putText(view, status, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(win, view)

            key = cv2.waitKeyEx(30)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                key = ord("q")  # window closed with the X button
            if key in (ord("x"), ord("X")):
                state["box"] = None
            elif key in (ord("p"), ord("P")):
                state["play"], tick = not state["play"], 0
            elif key in (ord("d"), ord("D"), ord(" "), RIGHT, ord("a"), ord("A"), LEFT,
                         ord("f"), ord("F"), ord("q"), ord("Q"), 27):
                break

        if state["box"] != start_box or not lbl_path.exists():
            write_box(lbl_path, state["box"])
        if key in (ord("d"), ord("D"), ord(" "), RIGHT):
            checked.add(img_path.name)  # moving forward marks the frame as checked
        checked_file.write_text("\n".join(sorted(checked)))

        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("a"), ord("A"), LEFT):
            i = max(0, i - 1)
        elif key in (ord("f"), ord("F")):
            i = first_unchecked()
        else:
            if i == len(images) - 1:
                print("Last frame reached.")
            i = min(len(images) - 1, i + 1)

    cv2.destroyAllWindows()
    print(f"{len(checked)}/{len(images)} frames checked. Labels: {lbl_dir}")


if __name__ == "__main__":
    main()
