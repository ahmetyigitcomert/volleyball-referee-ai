"""Keep only the main-camera (whole court) parts of match videos and save them as silent clips.

Each frame's HSV color histogram (3x3 grid, H-S) is compared with a reference main-camera frame
(cv2.compareHist, correlation). Runs of frames above the threshold become clips.
Decoding, scaling and encoding run on the NVIDIA card (ffmpeg NVDEC / NVENC); without a usable card the same
steps run on the CPU.

  python tools/court_view_clips.py                        all videos in data/videos
  python tools/court_view_clips.py "data/videos/x.mp4" --threshold 0.75 --ref 12:30
Output: data/clips/<video>/  (clips, segments.csv, reference.jpg)
"""
import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov"}
GRID = 3
SCORE_EVERY = 2  # score every 2nd frame (enough to find shot cuts)
SMALL_W, SMALL_H = 192, 108
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
# ffmpeg arguments: decoder, filter to the small frame, clip encoder, clips written at the same time.
# The card only halves the picture: scaling further there shifts the colours and changes which parts are kept.
AREA = f"scale={SMALL_W}:{SMALL_H}:flags=area+accurate_rnd+full_chroma_int"
GPU = {"dec": ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"],
       "small": f"scale_cuda=iw/2:ih/2:interp_algo=bilinear,hwdownload,format=nv12,{AREA}",
       # p1 / cq 23: same SSIM to the source as the CPU setting (0.982)
       "enc": ["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", "23", "-b:v", "0"], "jobs": 3}
CPU = {"dec": [], "small": AREA, "enc": ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast"], "jobs": 1}


def descriptor(frame):
    small = cv2.resize(frame, (SMALL_W, SMALL_H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    hists = []
    for i in range(GRID):
        for j in range(GRID):
            cell = hsv[i * h // GRID:(i + 1) * h // GRID, j * w // GRID:(j + 1) * w // GRID]
            hist = cv2.calcHist([cell], [0, 1], None, [16, 8], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            hists.append(hist)
    return hists


def similarity(a, b):
    return float(np.mean([cv2.compareHist(x, y, cv2.HISTCMP_CORREL) for x, y in zip(a, b)]))


def parse_time(text):
    sec = 0.0
    for part in text.split(":"):
        sec = sec * 60 + float(part)
    return sec


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}-{sec % 3600 // 60:02d}-{sec % 60:02d}"


def pick_kit(path):
    """GPU if the card can decode, scale and encode this video (tried on 5 frames), else CPU."""
    test = [FFMPEG, "-v", "error", "-nostdin", *GPU["dec"], "-i", str(path), "-map", "0:v:0", "-frames:v", "5",
            "-vf", f"scale_cuda={SMALL_W}:{SMALL_H}", *GPU["enc"], "-f", "null", "-"]
    return GPU if subprocess.run(test, capture_output=True).returncode == 0 else CPU


def small_frames(path, fps, kit):
    """All frames as small BGR images at a constant rate: frame k is the picture at k / fps s."""
    p = subprocess.Popen([FFMPEG, "-v", "error", "-nostdin", *kit["dec"], "-i", str(path), "-map", "0:v:0",
                          "-vf", kit["small"], "-fps_mode", "cfr", "-r", str(fps), "-pix_fmt", "bgr24",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    size = SMALL_W * SMALL_H * 3
    while len(buf := p.stdout.read(size)) == size:
        yield np.frombuffer(buf, np.uint8).reshape(SMALL_H, SMALL_W, 3)
    if p.wait():
        raise RuntimeError(f"ffmpeg could not read {path.name}")


def write_clip(path, out, s, e, fps, kit):
    """Frames s..e (incl.) as a silent clip; -ss half a frame early so that frame s is the first one kept."""
    subprocess.run([FFMPEG, "-v", "error", "-nostdin", "-y", *kit["dec"], "-ss", f"{max(s - 0.5, 0) / fps:.4f}",
                    "-i", str(path), "-map", "0:v:0", "-vf", "setpts=PTS-STARTPTS", "-fps_mode", "cfr",
                    "-r", str(fps), "-frames:v", str(e - s + 1), *kit["enc"], str(out)], check=True)


def pick_reference(descs, fps):
    """Main camera is the most frequent view: take the 1-per-second sample with the most similar neighbours."""
    step = int(round(fps))
    secs = [i for i in descs if i % step == 0]
    rng = np.random.default_rng(0)
    sample = [secs[i] for i in rng.choice(len(secs), min(400, len(secs)), replace=False)]
    density = [sum(similarity(descs[a], descs[b]) > 0.8 for b in sample) for a in sample]
    return sample[int(np.argmax(density))]


def segments_from(scores, fps, threshold, min_len, max_gap):
    frames = np.array(sorted(scores))
    good = np.array([scores[f] >= threshold for f in frames])
    segs, start = [], None
    for f, g in zip(frames, good):
        if g and start is None:
            start = f
        if not g and start is not None:
            segs.append([start, prev])
            start = None
        prev = f
    if start is not None:
        segs.append([start, prev])
    merged = []
    for s in segs:  # bridge short dips (e.g. a player passing close to the camera)
        if merged and (s[0] - merged[-1][1]) / fps <= max_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    trim = 3  # drop a few frames at each end to skip cut/transition frames
    return [(s + trim, e - trim) for s, e in merged if (e - s) / fps >= min_len]


def process(path, out_root, threshold=0.8, ref_time=None, min_len=2.0, max_gap=0.4, log=print):
    """Cut one video; returns the clip folder (None if the video cannot be opened). log(text): progress."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        log(f"Skipped (could not open): {path.name}")
        return None
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    kit = pick_kit(path)
    on = "GPU" if kit is GPU else "CPU"
    descs, step = {}, int(round(fps))
    for k, small in enumerate(small_frames(path, fps, kit)):
        if k % SCORE_EVERY == 0 or k % step == 0:
            descs[k] = descriptor(small)
        if k % int(fps * 60) == 0:
            log(f"{path.name}: 1/2 reading the video ({on}), {k / max(n_frames, 1):.0%}")
    total_min = k / fps / 60
    ref_idx = int(parse_time(ref_time) * fps) if ref_time else pick_reference(descs, fps)
    log(f"{path.name}: reference frame at {hms(ref_idx / fps)}")
    ref = descs[min(descs, key=lambda k: abs(k - ref_idx))]
    scores = {k: similarity(ref, d) for k, d in descs.items() if k % SCORE_EVERY == 0}
    segs = segments_from(scores, fps, threshold, min_len, max_gap)

    out_dir = out_root / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx)
    cv2.imencode(".jpg", cap.read()[1])[1].tofile(str(out_dir / "reference.jpg"))
    cap.release()
    names = [f"{path.stem}_clip{n:04d}_{hms(s / fps)}.mp4" for n, (s, e) in enumerate(segs, 1)]
    with ThreadPoolExecutor(kit["jobs"]) as pool:
        jobs = [pool.submit(write_clip, path, out_dir / name, s, e, fps, kit) for name, (s, e) in zip(names, segs)]
        for n, job in enumerate(jobs, 1):
            job.result()
            log(f"{path.name}: 2/2 writing clips ({on}), {n}/{len(segs)}")
    rows = []
    for name, (s, e) in zip(names, segs):
        mean = np.mean([v for f, v in scores.items() if s <= f <= e])
        rows.append([name, round(s / fps, 2), round(e / fps, 2), round((e - s) / fps, 2), round(float(mean), 3)])

    with open(out_dir / "segments.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["clip", "start_s", "end_s", "duration_s", "mean_score"])
        wr.writerows(rows)
    kept = sum(r[3] for r in rows)
    log(f"  {len(rows)} clips, {kept / 60:.1f} min kept of {total_min:.1f} min -> {out_dir}")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description="Cut main-camera (court view) parts of videos into clips")
    ap.add_argument("input", nargs="?", default=str(ROOT / "data" / "videos"))
    ap.add_argument("--threshold", type=float, default=0.8, help="similarity to reference (default 0.8)")
    ap.add_argument("--ref", help="time of a main-camera frame to use as reference, e.g. 12:30 (default: auto)")
    ap.add_argument("--min-len", type=float, default=2.0, help="shortest clip in seconds (default 2)")
    ap.add_argument("--max-gap", type=float, default=0.4, help="bridge dips shorter than this, seconds")
    ap.add_argument("--out", default=str(ROOT / "data" / "clips"))
    args = ap.parse_args()

    src = Path(args.input)
    videos = sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXT) if src.is_dir() else [src]
    for v in videos:
        process(v, Path(args.out), args.threshold, args.ref, args.min_len, args.max_gap)


if __name__ == "__main__":
    main()
