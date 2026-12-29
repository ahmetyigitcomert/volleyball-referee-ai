"""Pre-label frames with the trained ball detector, in YOLOv8 format for Roboflow upload.

  python tools/prelabel.py data/frames_label/match1_train
  python tools/prelabel.py data/frames_label/match2_test --max-y 0.85
  python tools/prelabel.py data/frames_label/match4_test --ignore 0.22 0.09 0.25 0.20   (scoreboard serve dot)

Moves the .jpg files into <folder>/images, writes <folder>/labels/*.txt and <folder>/data.yaml,
and saves <folder>/prelabel_summary.csv (best confidence per frame, empty = no ball found).
Only the most confident box is kept: there is one ball in play.
"""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description="Pre-label frames with the ball detector")
    ap.add_argument("folder", help="folder with .jpg frames")
    ap.add_argument("--weights", default=str(ROOT / "runs" / "ball5k_yolo11s" / "weights" / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.25, help="minimum confidence (default 0.25)")
    ap.add_argument("--max-y", type=float, default=1.0,
                    help="ignore boxes whose centre is below this fraction of the height (e.g. 0.85 = score overlay)")
    ap.add_argument("--ignore", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                    help="ignore boxes whose centre is in this region (fractions of width/height)")
    args = ap.parse_args()

    folder = Path(args.folder)
    img_dir, lbl_dir = folder / "images", folder / "labels"
    img_dir.mkdir(exist_ok=True)
    lbl_dir.mkdir(exist_ok=True)
    for f in folder.glob("*.jpg"):
        f.rename(img_dir / f.name)

    model = YOLO(args.weights)
    rows = []
    for img in sorted(img_dir.glob("*.jpg")):
        boxes = model.predict(str(img), imgsz=640, conf=args.conf, verbose=False)[0].boxes
        boxes = boxes[boxes.xywhn[:, 1] <= args.max_y]
        if args.ignore:
            x1, y1, x2, y2 = args.ignore
            c = boxes.xywhn[:, :2]
            boxes = boxes[~((c[:, 0] >= x1) & (c[:, 0] <= x2) & (c[:, 1] >= y1) & (c[:, 1] <= y2))]
        label = ""
        conf = ""
        if len(boxes):
            i = int(boxes.conf.argmax())
            x, y, w, h = boxes.xywhn[i].tolist()
            label = f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n"
            conf = f"{float(boxes.conf[i]):.3f}"
        (lbl_dir / f"{img.stem}.txt").write_text(label)  # empty file = no ball (null image)
        rows.append((img.name, conf))

    (folder / "data.yaml").write_text("nc: 1\nnames: ['ball']\ntrain: images\nval: images\n")
    with open(folder / "prelabel_summary.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("image", "conf"), *rows])

    found = [float(c) for _, c in rows if c]
    print(f"{folder.name}: {len(rows)} frames, ball found in {len(found)} "
          f"({100 * len(found) / max(len(rows), 1):.0f}%)"
          + (f", mean conf {sum(found) / len(found):.2f}" if found else ""))


if __name__ == "__main__":
    main()
