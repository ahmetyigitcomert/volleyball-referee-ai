"""IN/OUT reference table tool: mark the frame where the ball touches the floor and the decision.

  python tools/event_tool.py                                      match-2 test half -> data/events.csv
  python tools/event_tool.py match3_test match4_test              test halves of matches 3 and 4
  python tools/event_tool.py match1_train match2_train --out data/events_train.csv

Shows the clips of the given data/frames_label folders (default match2_test), one by one.
Keys: Space = play/pause    D / Right = 1 frame forward    A / Left = 1 frame back (while paused)
      W / S = faster / slower    R = restart clip
      I = IN, O = OUT, B = BELIRSIZ (unclear): saves the CURRENT frame as the floor contact -> next clip
      N = no floor contact visible in this clip -> next clip
      Q / Esc = quit (saved after every clip; next start continues with the first unmarked clip)
Writes data/events.csv: video, clip, contact_frame, contact_time_s (in the full match video), decision.
"""
import argparse
import csv
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "data" / "clips"
FIELDS = ["video", "clip", "contact_frame", "contact_time_s", "decision"]
RIGHT, LEFT = 2555904, 2424832
VIEW_W = 1280  # window width: 640x360 clips are shown 2x, 1080p clips 2/3x


def main():
    ap = argparse.ArgumentParser(description="Mark floor contact frame and IN/OUT decision per clip")
    ap.add_argument("folders", nargs="*", default=["match2_test"], help="folders in data/frames_label")
    ap.add_argument("--out", default=str(ROOT / "data" / "events.csv"))
    args = ap.parse_args()
    OUT = Path(args.out)
    test_clips = sorted({p.name.rsplit("_", 2)[0] for f in args.folders
                         for p in (ROOT / "data" / "frames_label" / f / "images").glob("*.jpg")})
    video_of = lambda clip: clip.rsplit("_clip", 1)[0]  # <video stem>_clipNNNN_<hh-mm-ss>
    starts = {r["clip"]: float(r["start_s"]) for v in {video_of(c) for c in test_clips}
              for r in csv.DictReader(open(CLIPS / v / "segments.csv"))}
    rows = list(csv.DictReader(open(OUT, newline=""))) if OUT.exists() else []
    done = {r["clip"] for r in rows} & {f"{c}.mp4" for c in test_clips}

    def save():
        with open(OUT, "w", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS)
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["clip"]))

    win = "IN/OUT (Space play, A/D step, I/O/B decide, N no contact, Q quit)"
    cv2.namedWindow(win)
    todo = [c for c in test_clips if f"{c}.mp4" not in done]
    for clip in todo:
        cap = cv2.VideoCapture(str(CLIPS / video_of(clip) / f"{clip}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        size = (VIEW_W, round(h * VIEW_W / w)) if w else None
        interp = cv2.INTER_NEAREST if w <= VIEW_W else cv2.INTER_AREA
        frames = []  # kept as JPEG bytes at window size: a long 1080p clip would not fit in memory raw
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.imencode(".jpg", cv2.resize(f, size, interpolation=interp),
                                       [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
        cap.release()
        if not frames:
            continue

        i, playing, speed, decision = 0, True, 0.5, None
        while decision is None:
            view = cv2.imdecode(frames[i], cv2.IMREAD_COLOR)
            n_marked = sum(r["decision"] != "NO_CONTACT" for r in rows if r["clip"] in done)
            status = (f"clip {len(done) + 1}/{len(test_clips)}  frame {i}/{len(frames) - 1}  "
                      f"speed x{speed:g}  {'PLAY' if playing else 'PAUSE'}  marked {n_marked}")
            cv2.rectangle(view, (0, 0), (len(status) * 11 + 10, 30), (0, 0, 0), -1)
            cv2.putText(view, status, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow(win, view)

            key = cv2.waitKeyEx(max(1, int(1000 / fps / speed)) if playing else 30)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                key = ord("q")
            advance = playing  # the frame on screen is the one a decision key refers to
            if key in (ord(" "),):
                playing = not playing
            elif key in (ord("d"), ord("D"), RIGHT):
                playing, i = False, min(len(frames) - 1, i + 1)
            elif key in (ord("a"), ord("A"), LEFT):
                playing, i = False, max(0, i - 1)
            elif key in (ord("w"), ord("W")):
                speed = min(2.0, speed * 2)
            elif key in (ord("s"), ord("S")):
                speed = max(0.125, speed / 2)
            elif key in (ord("r"), ord("R")):
                i, playing = 0, True
            elif key in (ord("i"), ord("I"), ord("o"), ord("O"), ord("b"), ord("B"), ord("n"), ord("N")):
                decision = {"i": "IN", "o": "OUT", "b": "BELIRSIZ", "n": "NO_CONTACT"}[chr(key).lower()]
            elif key in (ord("q"), ord("Q"), 27):
                cv2.destroyAllWindows()
                print(f"Saved {len(rows)} clips to {OUT}")
                return
            if advance and playing and decision is None:
                if i < len(frames) - 1:
                    i += 1
                else:
                    playing = False  # stop on the last frame

        contact = "" if decision == "NO_CONTACT" else i
        rows.append({"video": f"{video_of(clip)}.mp4", "clip": f"{clip}.mp4", "contact_frame": contact,
                     "contact_time_s": "" if contact == "" else f"{starts[f'{clip}.mp4'] + i / fps:.2f}",
                     "decision": decision})
        done.add(f"{clip}.mp4")
        save()

    cv2.destroyAllWindows()
    print(f"All {len(test_clips)} clips done. {OUT}")


if __name__ == "__main__":
    main()
