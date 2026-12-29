"""Build the fine-tuning set: ball5k train + our own labelled match frames.

  python tools/make_finetune_set.py                                  match1 + match2 -> data/dataset/ball5k_m12
  python tools/make_finetune_set.py --sources match1_train --out ball5k_m1 --val-ball5k   (first run, 06.12)

Own frames are split by clip (frames of one clip never end up in both train and val), 80/20.
They are repeated --repeat times in the train list so a few hundred frames are not drowned by
~3500 ball5k images. By default val holds only our own frames, so early stopping follows our videos.
"""
import argparse
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def clip_of(p):
    return p.name.rsplit("_", 2)[0]  # <video>_clipNNNN_<hh-mm-ss>


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["match1_train", "match2_train"],
                    help="folders in data/frames_label")
    ap.add_argument("--out", default="ball5k_m12")
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--val-ball5k", action="store_true", help="also put ball5k val images in val")
    args = ap.parse_args()

    ball5k = ROOT / "data" / "dataset" / "ball5k"
    images = lambda split: sorted((ball5k / split / "images").glob("*.*"))
    own_train, own_val = [], []
    for src in args.sources:
        frames = sorted((ROOT / "data" / "frames_label" / src / "images").glob("*.jpg"))
        clips = sorted({clip_of(p) for p in frames})
        random.Random(0).shuffle(clips)
        val_clips = set(clips[:round(len(clips) * args.val_frac)])
        tr = [p for p in frames if clip_of(p) not in val_clips]
        va = [p for p in frames if clip_of(p) in val_clips]
        own_train += tr
        own_val += va
        print(f"{src}: {len(clips)} clips -> train {len(tr)} frames, val {len(va)} frames ({len(val_clips)} clips)")

    out = ROOT / "data" / "dataset" / args.out
    out.mkdir(parents=True, exist_ok=True)
    write = lambda name, files: (out / name).write_text("\n".join(p.as_posix() for p in files) + "\n")
    write("train.txt", images("train") + own_train * args.repeat)
    write("val.txt", (images("val") if args.val_ball5k else []) + own_val)
    write("val_own.txt", own_val)
    write("test.txt", images("test"))
    (out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
                                   "nc: 1\nnames: ['ball']\n")
    print(f"train list: {len(images('train'))} ball5k + {len(own_train)} x {args.repeat} own frames")
    print(f"val list: {len(images('val')) if args.val_ball5k else 0} ball5k + {len(own_val)} own frames")


if __name__ == "__main__":
    main()
