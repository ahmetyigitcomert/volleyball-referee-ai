"""H5 - ball trajectory through a clip and the floor-contact frame.

Input: per frame the CNN candidate boxes (several per frame, low confidence threshold).
All distances are in px of a 360-px-high frame (scale = 360 / frame height), like the rest of the project.
y is the bottom of the ball and grows downwards (falling ball: dy > 0).

Steps (course topics in brackets):
 1. linking: per frame the candidate closest to the position predicted from the last two accepted points
    (constant velocity) is accepted if it lies within GATE px per elapsed frame; after a long gap the track
    is re-acquired only by a confident box (conf >= SEED)
 2. outliers: a point far from the line through its two neighbours is dropped (one-frame jumps to a logo)
 3. impulses: at every point, and across every gap of at most GAP_MAX frames, a line is fitted to the K frames
    before and the K frames after [least-squares line fit]. The difference of the two slopes is the change of
    velocity. Gravity changes dy smoothly, so a sudden drop of dy by at least DV_MIN px/frame is an upward
    push: a floor bounce or a player touch. Across a gap the contact frame is where the two lines meet.
    Perspective does not matter here: a bounce towards the camera may still go down in the image, but its dy
    still drops suddenly.
 4. floor or player: a floor bounce comes after a real fall (incoming dy >= VIN_MIN), the ball then rises
    little (at most RISE_MAX px within RISE_WIN frames; a pass, dig or set sends it much higher) and it keeps
    its horizontal direction. Feet level (if person boxes are given, tools/h5_persons.py): the ball must be at
    the feet of the player over it (r >= FEET_R, 0 = head, 1 = feet) or have no player over it; at a player
    touch it is at arm or hand height. Of the impulses that pass, PICK chooses the floor contact.
    Two modes: AUTOMATIC (steps above; may answer "no contact") and CHALLENGE (a team asked for a review of a
    rally that ended on the floor: the lowest ball point in the window, see lowest_point).
    Broadcast assumption: after the point the director cuts away from the main camera, so the floor contact is
    END_WIN seconds before the clip end (match 2: 1.7-3.9 s, median 2.25 s). Only impulses in that window count.
    This holds for broadcast clips only, not for a fixed court-side camera.
 5. for display: gaps up to MAX_FILL frames filled linearly, median filter on x and y [median filter, 1-D]
"""
import numpy as np

SEED, GATE, MAX_LOST = 0.40, 25.0, 8      # re-acquire conf, px per frame, frames before the track is dropped
OUT_T, MAX_FILL, MED = 12.0, 10, 5        # outlier px, longest filled gap (display), median window (odd)
K, GAP_MAX, DV_MIN = 8, 20, 4.0           # fit window (frames), longest gap bridged, impulse px/frame
VIN_MIN, RISE_MAX, RISE_WIN, VX_MIN = 1.5, 80.0, 15, 1.0
PICK = "strongest"                        # first | strongest | last (chosen on match 2 by eval_h5.py dev)
END_WIN = (1.5, 3.5)                      # seconds before the clip end (decided with the user, 17.12)
MIN_PTS = 3                               # challenge mode: tracked points needed in the window
FEET_R, MARGIN = 0.8, 0.25                # feet level in the player box; box overlaps the ball within MARGIN * width


def link(cands, n, scale):
    """cands: {frame: [(x, y, w, h, conf), ...]} in clip px -> arrays x, yb (bottom) in 360p px; NaN = no ball."""
    x = np.full(n, np.nan)
    yb = np.full(n, np.nan)
    pts = []  # accepted (frame, x, y) in 360p px
    for f in range(n):
        boxes = [(bx * scale, by * scale, bw * scale, bh * scale, c) for bx, by, bw, bh, c in cands.get(f, [])]
        if not boxes:
            continue
        if pts and f - pts[-1][0] <= MAX_LOST:
            f1, x1, y1 = pts[-1]
            vx, vy = ((x1 - pts[-2][1]) / (f1 - pts[-2][0]), (y1 - pts[-2][2]) / (f1 - pts[-2][0])) \
                if len(pts) > 1 and pts[-2][0] >= f1 - MAX_LOST else (0.0, 0.0)
            px, py = x1 + vx * (f - f1), y1 + vy * (f - f1)
            d = [np.hypot(b[0] - px, b[1] - py) for b in boxes]
            k = int(np.argmin(d))
            if d[k] > GATE * (f - f1):
                continue
        else:  # no track: start only from a confident box
            k = int(np.argmax([b[4] for b in boxes]))
            if boxes[k][4] < SEED:
                continue
        bx, by, bw, bh, c = boxes[k]
        pts.append((f, bx, by))
        x[f], yb[f] = bx, by + bh / 2
    return x, yb


def drop_outliers(x, y):
    x, y = x.copy(), y.copy()
    idx = np.where(~np.isnan(y))[0]
    for a, i, b in zip(idx[:-2], idx[1:-1], idx[2:]):
        t = (i - a) / (b - a)
        if np.hypot(x[i] - (x[a] + t * (x[b] - x[a])), y[i] - (y[a] + t * (y[b] - y[a]))) > OUT_T * max(b - a, 1) / 2:
            x[i] = y[i] = np.nan
    return x, y


def fit(f, v):
    """Least-squares line v = s * f + c -> (s, c), or None with fewer than 3 points."""
    if len(f) < 3 or f[-1] - f[0] < 2:
        return None
    s, c = np.polyfit(f, v, 1)
    return s, c


def impulses(x, y):
    """All upward pushes in the track: list of dicts (frame, point, dv, vin, vout, rise, vxl, vxr)."""
    idx = np.where(~np.isnan(y))[0]
    out = []
    # split positions: at a point (left and right windows share it) or across a gap between two points
    splits = [(i, i) for i in range(len(idx))] + \
             [(i - 1, i) for i in range(1, len(idx)) if 1 < idx[i] - idx[i - 1] <= GAP_MAX + 1]
    for a, b in splits:
        fa, fb = idx[a], idx[b]
        L = idx[(idx >= fa - K) & (idx <= fa)]
        R = idx[(idx >= fb) & (idx <= fb + K)]
        ly, ry = fit(L, y[L]), fit(R, y[R])
        if ly is None or ry is None:
            continue
        dv = ry[0] - ly[0]
        if dv > -DV_MIN:
            continue
        t = (ry[1] - ly[1]) / (ly[0] - ry[0])           # where the two lines meet
        t = float(np.clip(t, fa, fb))
        lx, rx = fit(L, x[L]), fit(R, x[R])
        px = (lx[0] * t + lx[1]) if t - fa <= fb - t else (rx[0] * t + rx[1])
        py = ly[0] * t + ly[1]
        after = idx[(idx > fb) & (idx <= fb + RISE_WIN)]
        rise = float(py - np.min(y[after])) if len(after) else np.nan
        out.append({"frame": int(round(t)), "point": (float(px), float(py)), "dv": float(dv), "vin": float(ly[0]),
                    "vout": float(ry[0]), "rise": rise, "vxl": float(lx[0]), "vxr": float(rx[0])})
    # one impulse per push: keep the strongest within K frames
    out.sort(key=lambda e: e["dv"])
    kept = []
    for e in out:
        if all(abs(e["frame"] - k["frame"]) > K for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: e["frame"])


def is_bounce(e):
    same_dir = e["vxl"] * e["vxr"] >= 0 or max(abs(e["vxl"]), abs(e["vxr"])) < VX_MIN
    return e["vin"] >= VIN_MIN and not np.isnan(e["rise"]) and e["rise"] <= RISE_MAX and same_dir


def in_window(e, n, fps):
    return n - END_WIN[1] * fps <= e["frame"] <= n - END_WIN[0] * fps


def ball_in_box(px, py, boxes):
    """Ball height in the horizontally nearest player box over it: (py - top) / height, None if no box is over it."""
    best = None
    for x1, y1, x2, y2 in boxes:
        w = x2 - x1
        if x1 - MARGIN * w <= px <= x2 + MARGIN * w:
            dx = abs(px - (x1 + x2) / 2)
            if best is None or dx < best[0]:
                best = (dx, (py - y1) / max(y2 - y1, 1))
    return None if best is None else best[1]


def at_feet(e, persons):
    r = ball_in_box(*e["point"], persons.get(e["frame"], []))
    return r is None or r >= FEET_R


def pick(events, n, fps, persons=None):
    ok = [e for e in events if is_bounce(e) and in_window(e, n, fps) and (persons is None or at_feet(e, persons))]
    if not ok:
        return None
    if PICK == "first":
        return ok[0]
    if PICK == "last":
        return ok[-1]
    return min(ok, key=lambda e: e["dv"])


def display(x, y):
    """Fill gaps up to MAX_FILL linearly and median-smooth (for figures). Returns x, y, filled-mask."""
    x, y = x.copy(), y.copy()
    filled = np.zeros(len(y), bool)
    idx = np.where(~np.isnan(y))[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= MAX_FILL + 1:
            t = np.arange(1, b - a) / (b - a)
            x[a + 1:b] = x[a] + t * (x[b] - x[a])
            y[a + 1:b] = y[a] + t * (y[b] - y[a])
            filled[a + 1:b] = True
    return medfilt_nan(x), medfilt_nan(y), filled


def medfilt_nan(v, k=MED):
    """Median filter that ignores NaN neighbours and keeps NaN where there is no ball."""
    out = v.copy()
    h = k // 2
    for i in np.where(~np.isnan(v))[0]:
        w = v[max(0, i - h):i + h + 1]
        out[i] = np.median(w[~np.isnan(w)])
    return out


def linked(cands, n, height):
    """Steps 1-2 (do not depend on the contact parameters): x, y in 360p px with NaN gaps, and the scale."""
    scale = 360 / height
    x, y = drop_outliers(*link(cands, n, scale))
    return x, y, scale


def contact(x, y, fps, persons=None):
    """Automatic mode, steps 3-4: (frame, (x, y) in 360p px, all impulses) of the floor contact; frame None if none.
    persons: {frame: boxes} for the feet-level test (without it the test is skipped)."""
    ev = impulses(x, y)
    e = pick(ev, len(y), fps, persons)
    return (None, None, ev) if e is None else (e["frame"], e["point"], ev)


def lowest_point(x, y, fps):
    """Challenge mode: the rally is known to end with a floor contact (a team asked for a review), so the contact
    is the lowest ball point in the image (largest y) inside the END_WIN window. (frame, (x, y)) or (None, None)
    with fewer than MIN_PTS tracked points in the window. It cannot tell a rally without floor contact."""
    n = len(y)
    lo, hi = max(0, int(n - END_WIN[1] * fps)), min(n - 1, int(n - END_WIN[0] * fps))
    idx = np.array([k for k in range(lo, hi + 1) if not np.isnan(y[k])], int)
    if len(idx) < MIN_PTS:
        return None, None
    k = int(idx[np.argmax(y[idx])])
    return k, (float(x[k]), float(y[k]))


def track(cands, n, height, fps, persons=None):
    """Full H5 step for one clip, in 360p px: dict(x, y, filled (display), contact, point, events (automatic mode),
    challenge, challenge_point (challenge mode), scale)."""
    x, y, scale = linked(cands, n, height)
    c, p, ev = contact(x, y, fps, persons)
    cc, cp = lowest_point(x, y, fps)
    dx, dy, filled = display(x, y)
    return {"x": dx, "y": dy, "filled": filled, "contact": c, "point": p, "events": ev,
            "challenge": cc, "challenge_point": cp, "scale": scale}
