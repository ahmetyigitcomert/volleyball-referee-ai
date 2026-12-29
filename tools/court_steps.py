"""H3 report figure: every step of the court detection on one frame per match, plus a comparison of
white-line masks (HSV threshold vs Otsu vs adaptive threshold on the V channel) and Canny edges.

  python tools/court_steps.py            -> runs/court/steps_orange.jpg, steps_beige.jpg
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from court_demo import draw  # noqa: E402
from pipeline.court import COURT_COLOURS, detect_court  # noqa: E402

FRAMES = {"orange": ROOT / "data/frames_label/match1_train/images/videoplayback_clip0057_00-28-31_00-00-06_f0000150.jpg",
          "beige": ROOT / "data/frames_label/match2_test/images/videoplayback (1)_clip0115_01-04-40_00-00-00_f0000000.jpg"}


def label(img, text):
    img = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = img.copy()
    cv2.rectangle(img, (0, 0), (len(text) * 12 + 12, 30), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return img


def main():
    out = ROOT / "runs" / "court"
    out.mkdir(parents=True, exist_ok=True)
    for court_colour, path in FRAMES.items():
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        blur = cv2.GaussianBlur(img, (3, 3), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        raw = np.zeros(img.shape[:2], np.uint8)
        for lo, hi in COURT_COLOURS[court_colour]:
            raw |= cv2.inRange(hsv, lo, hi)
        res = detect_court(img, court_colour)

        lines = img.copy()
        for side, ln in res["lines"].items():
            if ln is not None:
                p, d = ln
                a, b = (p - 900 * d).astype(int), (p + 900 * d).astype(int)
                cv2.line(lines, tuple(a), tuple(b), (0, 255, 255) if side in ("far", "near") else (255, 0, 255), 1)

        v = hsv[:, :, 2]
        white_hsv = cv2.inRange(hsv, (0, 0, 170), (179, 70, 255))  # global threshold on S and V
        otsu_t, otsu = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        canny = cv2.Canny(cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY), 50, 150)

        tiles = [label(img, "1 original"), label(raw, "2 HSV court colour mask"),
                 label(res["mask"], "3 opening + closing"), label(res["court"], "4 court component (solidity)"),
                 label(lines, "5 robust line fit, snapped to white"), label(draw(img, res), "6 court polygon"),
                 label(white_hsv, "a white: HSV (S<70, V>170)"), label(otsu, f"b white: Otsu on V (T={otsu_t:.0f})"),
                 label(res["lines_px"], "c lines: adaptive on low S (21x21, C=-20) + V>150 (used)"),
                 label(canny, "d Canny (50/150)")]
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 2)
        grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imencode(".jpg", grid)[1].tofile(str(out / f"steps_{court_colour}.jpg"))
        print(f"-> {out / f'steps_{court_colour}.jpg'}")


if __name__ == "__main__":
    main()
