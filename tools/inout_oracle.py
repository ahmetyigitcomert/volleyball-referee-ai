"""Preliminary IN/OUT accuracy with the contact frame taken from data/events.csv (marked by hand).

  python tools/inout_oracle.py                                   newest ball model (ball5k_m1234)
  python tools/inout_oracle.py --weights runs/ball5k_m12/weights/best.pt

This skips H5 (finding the contact frame automatically), so it is an UPPER BOUND: how good the
decision is when the timing is right. Per marked contact:
  ball  = CNN top-1 box (conf >= 0.25) in the contact frame; if none, the nearest frame within +-WINDOW
  point = bottom centre of the box (where the ball touches the floor)
  court = H3 polygon of that frame (outer edge of the lines, so a ball on the line is IN)
  IN if the point is inside, OUT if outside, BELIRSIZ if within BAND px of the boundary.
Distances are in px of a 360-px-high frame (the 640x360 videos), so a band means the same in 1080p.
Clips marked BELIRSIZ by hand are left out (no ground truth).
Writes runs/inout_oracle/<model>/results.csv and one picture per wrong / undecided case.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.court import detect_court, inside  # noqa: E402

CLIPS = ROOT / "data" / "clips"
CONF, WINDOW, BANDS = 0.25, 2, (0, 3, 6)
# floor colour of each match (pipeline/court.py COURT_COLOURS): matches 1, 3 and 4 have a two-tone orange
# court with a blue/turquoise free zone, match 2 a beige court
COURT_COLOUR = {"videoplayback": "orange", "videoplayback (1)": "beige",
                "match3_italya_turkiye": "orange", "match4_bauru_osasco": "orange"}


def read(cap, k):
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    return f if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs" / "ball5k_m1234" / "weights" / "best.pt"))
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    OUT = ROOT / "runs" / "inout_oracle" / Path(args.weights).parent.parent.name
    OUT.mkdir(parents=True, exist_ok=True)
    events = [e for e in csv.DictReader(open(ROOT / "data" / "events.csv", encoding="utf-8"))
              if e["decision"] in ("IN", "OUT")]
    rows = []
    for e in events:
        cap = cv2.VideoCapture(str(CLIPS / Path(e["video"]).stem / e["clip"]))
        k0 = int(e["contact_frame"])
        ball, frame, used = None, None, None
        for dk in sorted(range(-WINDOW, WINDOW + 1), key=abs):  # 0, -1, 1, -2, 2
            f = read(cap, k0 + dk)
            if f is None:
                continue
            r = model.predict(f, imgsz=640, conf=CONF, verbose=False)[0]
            if len(r.boxes):
                x, y, w, h = r.boxes.xywh[r.boxes.conf.argmax()].tolist()
                ball, frame, used = (x, y + h / 2), f, dk
                break
        frame = frame if frame is not None else read(cap, k0)
        court = detect_court(frame, COURT_COLOUR[Path(e["video"]).stem])
        d = None if ball is None or court is None else inside(court["polygon"], *ball) * 360 / frame.shape[0]
        rows.append({"video": Path(e["video"]).stem, "clip": e["clip"], "frame": k0, "truth": e["decision"],
                     "offset": used,
                     "ball_x": None if ball is None else round(ball[0], 1),
                     "ball_y": None if ball is None else round(ball[1], 1),
                     "court": court is not None, "dist": None if d is None else round(d, 1)})
        rows[-1]["_img"], rows[-1]["_court"] = frame, court

    def decide(r, band):
        if r["ball_x"] is None:
            return "NO_BALL"
        if not r["court"]:
            return "NO_COURT"
        return "BELIRSIZ" if abs(r["dist"]) <= band else ("IN" if r["dist"] > 0 else "OUT")

    for video in ["all", *sorted({r["video"] for r in rows})]:
        group = [r for r in rows if video in ("all", r["video"])]
        print(f"\n===== {video}")
        for band in BANDS:
            dec = [decide(r, band) for r in group]
            n = len(group)
            correct = sum(d == r["truth"] for d, r in zip(dec, group))
            decided = [(d, r) for d, r in zip(dec, group) if d in ("IN", "OUT")]
            print(f"band {band} px: correct {correct}/{n} = {correct / n:.2f}   "
                  f"among decided: {sum(d == r['truth'] for d, r in decided)}/{len(decided)}")
            for t in ("IN", "OUT"):
                sub = [d for d, r in zip(dec, group) if r["truth"] == t]
                print(f"  truth {t:<3} ({len(sub)}):",
                      {k: sub.count(k) for k in ("IN", "OUT", "BELIRSIZ", "NO_BALL", "NO_COURT")})

    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        keys = [k for k in rows[0] if not k.startswith("_")]
        wr = csv.DictWriter(f, fieldnames=keys + [f"decision_band{b}" for b in BANDS])
        wr.writeheader()
        for r in rows:
            wr.writerow({**{k: r[k] for k in keys}, **{f"decision_band{b}": decide(r, b) for b in BANDS}})

    for r in rows:  # pictures of every case that is not correct at band 3
        dec = decide(r, 3)
        if dec == r["truth"]:
            continue
        img = r["_img"].copy()
        if r["_court"] is not None:
            cv2.polylines(img, [r["_court"]["polygon"].astype(int).reshape(-1, 1, 2)], True, (0, 255, 0), 1)
        if r["ball_x"] is not None:
            cv2.circle(img, (int(r["ball_x"]), int(r["ball_y"])), img.shape[0] // 36, (0, 0, 255), 2)
        txt = f"truth {r['truth']}  pred {dec}  dist {r['dist']}"
        cv2.rectangle(img, (0, 0), (len(txt) * 9 + 8, 20), (0, 0, 0), -1)
        cv2.putText(img, txt, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(OUT / f"{dec}_{Path(r['clip']).stem}.jpg"), img)


if __name__ == "__main__":
    main()
