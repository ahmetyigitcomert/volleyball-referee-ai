"""Fine-tune YOLO on the ball dataset (GPU). Early stopping: stops if val mAP does not improve for `patience` epochs.

  python tools/train_yolo.py                     full training (100 epochs max, patience 20)
  python tools/train_yolo.py --epochs 1          quick check
Results: runs/<name>/  (weights/best.pt, results.csv, curves)
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "dataset" / "ball5k" / "data.yaml"))
    ap.add_argument("--model", default="yolo11s.pt", help="pretrained COCO weights to start from")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="ball5k_yolo11s")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, patience=args.patience, imgsz=args.imgsz,
                batch=args.batch, device=0, workers=4, seed=0, project=str(ROOT / "runs"),
                name=args.name, exist_ok=True)
    # Final scores on the held-out test split (15%)
    best = YOLO(str(ROOT / "runs" / args.name / "weights" / "best.pt"))
    best.val(data=args.data, split="test", project=str(ROOT / "runs"), name=f"{args.name}_test", exist_ok=True)


if __name__ == "__main__":  # required on Windows for multi-worker data loading
    main()
