"""H4 - classical ball detection (no learning), built only from course methods.

    moving   = three-frame difference: |cur - a| > DIFF_T  AND  |cur - b| > DIFF_T
               (a, b are frames GAP away; AND keeps only where the ball is NOW, not where it was)
    coloured = HSV range of the ball (yellow/orange), measured on labelled TRAIN frames
    mask     = moving AND coloured -> closing (morphology)
    blobs    = connected components -> area / aspect / circularity filters
    ball     = remaining blob whose area is closest to a typical ball blob, or None

GAP is 2, not 1: the broadcast videos repeat frames, and with a 1-frame gap ~19 % of
labelled balls showed no motion at all (with 2 frames: ~1 %).
Closing only (no opening): the moving+coloured part of a 6-14 px ball is thin, and a 3x3
opening erased it in ~60 % of train frames.
"""
import math

import cv2
import numpy as np

GAP = 2
DIFF_T = 25                                  # grey-level change that counts as motion
HSV_LO, HSV_HI = (10, 90, 110), (35, 255, 255)  # ball pixels on train frames: H 6-30; H>=10 drops red jerseys/skin
MIN_AREA, MAX_AREA = 12, 250                 # blob pixels (ball boxes 47-154 px^2, blob is smaller; blur stretches it)
MAX_ASPECT = 2.5                             # long side / short side
MIN_CIRC = 0.45                              # 4*pi*area / perimeter^2 (1 = perfect disc)
MAX_MOVING = 0.20                            # more of the frame moving than this = camera pan, motion is unreliable
# DIFF_T, HSV_LO, AREA_REF, MAX_MOVING: grid search on train frames (tools/eval_classic.py tune)
AREA_REF = 40                                # typical ball blob area (px) used to rank candidates
KERNEL = np.ones((3, 3), np.uint8)


def motion_mask(cur, a, b, diff_t=DIFF_T):
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.int16) for f in (cur, a, b)]
    return ((np.abs(g[0] - g[1]) > diff_t) & (np.abs(g[0] - g[2]) > diff_t)).astype(np.uint8) * 255


def colour_mask(cur, lo=HSV_LO, hi=HSV_HI):
    return cv2.inRange(cv2.cvtColor(cur, cv2.COLOR_BGR2HSV), lo, hi)


def clean(mask):
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)


def blobs(mask):
    """Connected components with the measurements the filters need."""
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = cv2.arcLength(max(cnts, key=len), True) + math.pi  # +pi: pixel-centre contours are short by ~one pixel all round
        out.append({"x": float(cents[i][0]), "y": float(cents[i][1]), "area": int(area),
                    "aspect": max(w, h) / max(min(w, h), 1), "circ": min(4 * math.pi * area / per ** 2, 1.0)})
    return out


def keep(b, min_area=MIN_AREA, max_area=MAX_AREA, max_aspect=MAX_ASPECT, min_circ=MIN_CIRC):
    return min_area <= b["area"] <= max_area and b["aspect"] <= max_aspect and b["circ"] >= min_circ


def detect(cur, a, b, use_motion=True, use_colour=True, use_shape=True, court=None, **kw):
    """Ball centre (x, y) in `cur`, or None.

    a, b: frames GAP before/after cur (or two later frames at the clip start).
    court: optional function (x, y) -> bool; candidates where it is False are dropped.
    kw: overrides for the thresholds above (used by the tuning script).
    """
    p = dict(diff_t=DIFF_T, lo=HSV_LO, hi=HSV_HI, min_area=MIN_AREA, max_area=MAX_AREA,
             max_aspect=MAX_ASPECT, min_circ=MIN_CIRC, max_moving=MAX_MOVING, area_ref=AREA_REF) | kw
    mask = np.full(cur.shape[:2], 255, np.uint8)
    if use_motion:
        mov = motion_mask(cur, a, b, p["diff_t"])
        if np.count_nonzero(mov) / mov.size <= p["max_moving"]:  # skip motion during camera pans
            mask &= mov
    if use_colour:
        mask &= colour_mask(cur, p["lo"], p["hi"])
    mask = clean(mask)
    cands = blobs(mask)
    if use_shape:
        cands = [c for c in cands if keep(c, p["min_area"], p["max_area"], p["max_aspect"], p["min_circ"])]
    if court is not None:
        cands = [c for c in cands if court(c["x"], c["y"])]
    if not cands:
        return None
    best = min(cands, key=lambda c: abs(math.log(c["area"] / p["area_ref"])))
    return best["x"], best["y"]
