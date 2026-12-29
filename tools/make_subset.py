"""Pick N random images from the Roboflow dataset and split them 70/15/15 into a YOLO dataset.

Frames from the same source video are kept in the same split, so near-identical
consecutive frames cannot leak from train into val/test.

  python tools/make_subset.py              5000 images -> data/dataset/ball5k
  python tools/make_subset.py --n 10000    10000 images -> data/dataset/ball10k
"""
import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "dataset" / "roboflow"
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def group_key(image):
    """'HAIWAIIvsLONGBEACH_mp4-123_jpg.rf.abc.jpg' -> 'HAIWAIIvsLONGBEACH' (same video = same group).
    Names without a video prefix (e.g. '12_jpg.rf.abc.jpg') are their own group."""
    base = re.sub(r"\.rf\.[0-9a-f]+$", "", image.stem)
    m = re.match(r"[A-Za-z]{3,}[A-Za-z0-9]*", base)
    return m.group(0) if m else image.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pool = sorted(p for s in ("train", "valid", "test") for p in (SRC / s / "images").iterdir())
    rng = random.Random(args.seed)
    chosen = rng.sample(pool, min(args.n, len(pool)))

    groups = defaultdict(list)
    for img in chosen:
        groups[group_key(img)].append(img)
    # Biggest groups first, each goes to the split that is furthest below its target size.
    order = sorted(groups.values(), key=lambda g: (-len(g), g[0].name))
    target = {s: r * len(chosen) for s, r in RATIOS.items()}
    splits = {s: [] for s in RATIOS}
    for g in order:
        s = max(RATIOS, key=lambda k: target[k] - len(splits[k]))
        splits[s].extend(g)

    out = ROOT / "data" / "dataset" / f"ball{args.n // 1000}k"
    if out.exists():
        shutil.rmtree(out)
    for s, imgs in splits.items():
        (out / s / "images").mkdir(parents=True)
        (out / s / "labels").mkdir(parents=True)
        for img in imgs:
            shutil.copy2(img, out / s / "images" / img.name)
            label = img.parent.parent / "labels" / f"{img.stem}.txt"
            shutil.copy2(label, out / s / "labels" / label.name)

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: train/images\nval: val/images\ntest: test/images\n"
        f"nc: 1\nnames: ['ball']\n", encoding="utf-8")

    for s, imgs in splits.items():
        empty = sum(1 for i in imgs
                    if not (i.parent.parent / "labels" / f"{i.stem}.txt").read_text().strip())
        print(f"{s:5s}: {len(imgs):5d} images ({len(imgs) / len(chosen):.0%}), {empty} without ball")
    print(f"Groups: {len(groups)}  ->  {out}")


if __name__ == "__main__":
    main()
