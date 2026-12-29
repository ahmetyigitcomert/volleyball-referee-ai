"""Live demo of H5 + IN/OUT: automatic mode and challenge mode side by side.

  python tools/h5_demo.py                         match 2, clips 0021 0099 0163
  python tools/h5_demo.py 0001 0137               other clip numbers of match 2
  python tools/h5_demo.py --match 4 0011 0024     match 3 or 4 (test matches: only watched, nothing is tuned)

Plays the clip with the court polygon, the ball and its trail. At every push the player boxes are drawn
(white) and the push is labelled "at feet" (may be a floor contact) or "player touch" (feet-level test).
The bar at the bottom is the clip timeline: grey = time window before the clip end, green = hand-marked
contact, red = automatic mode, purple = automatic mode without the feet-level test, orange = challenge.
Around the contacts the video slows down. At the end both decisions are shown next to each other.
Keys: space = pause, n = next clip, r = replay, q / Esc = quit.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import trajectory as tr  # noqa: E402
from pipeline.court import detect_court, inside  # noqa: E402
from tools.eval_h5 import BAND, COURT_COLOUR, load  # noqa: E402

VIDEOS = {2: "videoplayback (1)", 3: "match3_italya_turkiye", 4: "match4_bauru_osasco"}

W, H, BAR = 1280, 720, 70
GREEN, RED, ORANGE, GREY, WHITE, YELLOW = (0, 200, 0), (0, 0, 255), (0, 140, 255), (90, 90, 90), (255, 255, 255), (0, 255, 255)
PURPLE, CYAN = (200, 60, 200), (255, 200, 0)
WIN = "H5 demo - automatic vs challenge mode"


def read(it, k):
    cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / it["video"] / it["clip"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def decide(it, k, point, scale):
    """Decision and the annotated frame at contact frame k."""
    f = read(it, k)
    court = detect_court(f, COURT_COLOUR[it["video"]])
    if court is None:
        return "NO_COURT", f
    d = inside(court["polygon"], point[0] / scale, point[1] / scale) * scale
    cv2.polylines(f, [np.int32(court["polygon"])], True, GREEN, 2)
    cv2.circle(f, (int(point[0] / scale), int(point[1] / scale)), int(f.shape[0] / 36), RED, 2)
    return ("BELIRSIZ" if abs(d) <= BAND else ("IN" if d > 0 else "OUT")), f


def text(img, s, org, color=WHITE, scale=0.7):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def bar(it, t, k, old):
    b = np.full((BAR, W, 3), 30, np.uint8)
    x = lambda f: int(f / max(it["n"] - 1, 1) * (W - 1))
    lo, hi = it["n"] - tr.END_WIN[1] * it["fps"], it["n"] - tr.END_WIN[0] * it["fps"]
    cv2.rectangle(b, (x(lo), 8), (x(hi), 40), GREY, -1)
    for f, c, y0, y1 in ((old, PURPLE, 4, 24), (it["frame"], GREEN, 4, 44), (t["contact"], RED, 4, 44),
                         (t["challenge"], ORANGE, 4, 44)):
        if f is not None:
            cv2.line(b, (x(f), y0), (x(f), y1), c, 3)
    cv2.line(b, (x(k), 0), (x(k), 48), WHITE, 1)
    text(b, "grey: time window  green: hand-marked  red: AUTOMATIC  purple (short): automatic without feet test  "
            "orange: CHALLENGE", (8, 64), WHITE, 0.45)
    return b


def summary(it, t, dec_auto, dec_ch):
    canvas = np.zeros((H // 2 + 150, W, 3), np.uint8)
    for i, (title, d, f, k, c) in enumerate((("AUTOMATIC mode", *dec_auto, t["contact"], RED),
                                             ("CHALLENGE mode", *dec_ch, t["challenge"], ORANGE))):
        x0 = i * W // 2
        if f is not None:
            canvas[60:60 + H // 2, x0:x0 + W // 2] = cv2.resize(f, (W // 2, H // 2))
        text(canvas, f"{title}: {'no contact found -> no decision' if k is None else f'frame {k} -> {d}'}",
             (x0 + 10, 40), c, 0.65)
    ok = lambda d: "correct" if d == it["truth"] else "WRONG"
    if it["frame"] is None:  # rally without floor contact
        auto = "correct (silent)" if t["contact"] is None else "WRONG (false contact)"
        text(canvas, f"truth: NO floor contact   automatic: {auto}   challenge: not used here "
                     f"(it assumes a floor contact)", (10, H // 2 + 100), WHITE, 0.65)
    else:
        text(canvas, f"truth: {it['truth']} (hand-marked contact frame {it['frame']})   automatic: "
                     f"{ok(dec_auto[0]) if t['contact'] is not None else 'silent'}   challenge: {ok(dec_ch[0])}",
             (10, H // 2 + 100), WHITE, 0.65)
    text(canvas, "n = next clip   r = replay   q = quit", (10, H // 2 + 135), GREY, 0.55)
    return canvas


def play(it, match):
    t = tr.track(it["cands"], it["n"], it["height"], it["fps"], it["persons"])
    s = t["scale"]
    dec_auto = decide(it, t["contact"], t["point"], s) if t["contact"] is not None else ("-", None)
    dec_ch = decide(it, t["challenge"], t["challenge_point"], s) if t["challenge"] is not None else ("-", None)
    x0, y0, _ = tr.linked(it["cands"], it["n"], it["height"])
    old = tr.contact(x0, y0, it["fps"])[0]  # automatic mode without the feet-level test, for comparison
    marks = [f for f in (it["frame"], t["contact"], t["challenge"], old) if f is not None]
    cap = cv2.VideoCapture(str(ROOT / "data" / "clips" / it["video"] / it["clip"]))
    k, paused = 0, False
    while True:
        if not paused:
            ok, f = cap.read()
            if not ok:
                break
            court = detect_court(f, COURT_COLOUR[it["video"]])
            view = cv2.resize(f, (W, H))
            z = H / 360  # 360p px -> view px
            if court is not None:
                cv2.polylines(view, [np.int32(court["polygon"] * W / f.shape[1])], True, GREEN, 2)
            trail = [(int(t["x"][j] * z), int(t["y"][j] * z)) for j in range(max(0, k - 25), k + 1)
                     if not np.isnan(t["y"][j])]
            for a, b in zip(trail[:-1], trail[1:]):
                cv2.line(view, a, b, YELLOW, 2)
            if not np.isnan(t["y"][k]):
                cv2.circle(view, (int(t["x"][k] * z), int(t["y"][k] * z)), 12, YELLOW, 2)
            for e in t["events"]:  # pushes: player boxes and the feet-level test
                if abs(k - e["frame"]) <= 4:
                    for x1, y1, x2, y2 in it["persons"].get(e["frame"], []):
                        cv2.rectangle(view, (int(x1 * z), int(y1 * z)), (int(x2 * z), int(y2 * z)), WHITE, 1)
                    feet = tr.at_feet(e, it["persons"])
                    q = (int(e["point"][0] * z), int(e["point"][1] * z))
                    cv2.drawMarker(view, q, CYAN if feet else PURPLE, cv2.MARKER_TRIANGLE_DOWN, 22, 3)
                    text(view, "push: at feet" if feet else "push: player touch", (q[0] + 15, q[1] + 30),
                         CYAN if feet else PURPLE, 0.6)
            for f0, c, label, p in ((t["contact"], RED, "AUTOMATIC contact", t["point"]),
                                    (t["challenge"], ORANGE, "CHALLENGE contact", t["challenge_point"])):
                if f0 is not None and k >= f0:
                    cv2.circle(view, (int(p[0] * z), int(p[1] * z)), 16, c, 3)
                    if k - f0 < 20:
                        text(view, label, (int(p[0] * z) + 20, int(p[1] * z) - 20), c)
            text(view, f"match {match} clip {it['clip'].split('_clip')[1][:4]}   frame {k}/{it['n'] - 1}   "
                       f"truth: {it['truth']}", (15, 35))
            frame = np.vstack([view, bar(it, t, k, old)])
            slow = any(abs(k - m) <= 12 for m in marks)
            k += 1
        cv2.imshow(WIN, frame)
        key = cv2.waitKey(int(1000 / it["fps"]) * (4 if slow else 1)) & 0xFF
        if key == ord(" "):
            paused = not paused
        elif key in (ord("q"), 27):
            return "q"
        elif key in (ord("n"), ord("r")):
            return chr(key)
    cap.release()
    cv2.imshow(WIN, summary(it, t, dec_auto, dec_ch))
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            return "q"
        if key in (ord("n"), ord("r"), ord(" ")):
            return "n" if key == ord(" ") else chr(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*", default=["0021", "0099", "0163"], help="clip numbers")
    ap.add_argument("--match", type=int, default=2, choices=sorted(VIDEOS))
    args = ap.parse_args()
    wanted = args.clips
    print(f"loading match {args.match} ...")
    items = {it["clip"].split("_clip")[1][:4]: it for it in load({VIDEOS[args.match]})}
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    i = 0
    while i < len(wanted):
        key = play(items[wanted[i]], args.match)
        if key == "q":
            break
        i += key == "n"
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
