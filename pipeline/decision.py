"""H6 - decision module: the ball track of one clip in, IN / OUT / BELIRSIZ out.

Steps:
 1. contact frame and ball point from the trajectory (H5, pipeline/trajectory.py):
    challenge mode = lowest ball point in the time window, automatic mode = floor bounce (may find none)
 2. court polygon in that frame (H3, pipeline/court.py) and the signed distance d of the ball point
    (bottom of the ball) to the court boundary, 360p px, > 0 inside [cv2.pointPolygonTest]
 3. rule "a ball touching the line is IN": the contact point may lie up to one ball radius outside the line,
    d_rule = d + R * diameter
 4. BELIRSIZ when |d_rule| <= band, band = C + A * diameter + S * speed (speed = image speed of the ball
    around the contact, px/frame: one frame of contact error moves the point by about this much)
R and the band were chosen on match 2 only (tools/h6_band.py dev: the widest coverage with >= 90 % accuracy)
and tested once on matches 3+4. Without a contact, a ball or a court the answer is NO_CONTACT / NO_BALL /
NO_COURT: the system does not decide and the referee has to.
"""
import numpy as np

from pipeline import trajectory as tr
from pipeline.court import detect_court, inside

R = 0.5                                                   # ball radius = half the box size (not tuned)
BAND = {"challenge": (1.0, 0.0, 0.25), "auto": (9.0, 0.0, 0.0)}  # (C, A, S) per mode, chosen on match 2
DIAM0, SPEED0 = 9.0, 8.5                                 # used when unknown: match-2 medians (360p px)


def ball_features(cands, x, y, k, height):
    """Ball diameter (median box size) and image speed (median step, px/frame) around frame k, 360p px.
    cands: {frame: [(x, y, w, h, conf), ...]} in clip px; x, y: linked track (pipeline/trajectory.linked)."""
    s = 360.0 / height
    n = len(y)
    sizes = []
    for f in range(k - 2, k + 3):
        if not 0 <= f < n or np.isnan(x[f]):
            continue
        boxes = cands.get(f, [])
        if boxes:  # the candidate the trajectory took: closest to the linked x
            b = min(boxes, key=lambda b: abs(b[0] * s - x[f]))
            sizes.append((b[2] + b[3]) / 2 * s)
    a, b = max(k - 4, 0), min(k + 5, n)
    f = np.arange(a, b)
    ok = ~np.isnan(y[a:b])
    steps = np.hypot(np.diff(x[a:b][ok]), np.diff(y[a:b][ok])) / np.maximum(np.diff(f[ok]), 1)
    return (float(np.median(sizes)) if sizes else np.nan,
            float(np.median(steps)) if len(steps) else np.nan)


def rule(d, diam, speed, mode):
    """Steps 3-4: (decision, d_rule, band). A missing diameter / speed is replaced by DIAM0 / SPEED0."""
    c, a, sp = BAND[mode]
    diam = DIAM0 if np.isnan(diam) else diam
    speed = SPEED0 if np.isnan(speed) else speed
    d_rule = d + R * diam
    band = c + a * diam + sp * speed
    return ("BELIRSIZ" if abs(d_rule) <= band else "IN" if d_rule > 0 else "OUT"), float(d_rule), float(band)


def judge(cands, n, height, fps, read_frame, court_colour, mode="challenge", persons=None):
    """Decision for one clip.
    cands: ball candidates per frame (clip px), n: frame count, height: frame height, fps: frame rate,
    read_frame: function frame index -> BGR image (None if unreadable),
    court_colour: floor colour, a key of pipeline/court.COURT_COLOURS (orange | beige),
    mode: challenge | auto, persons: {frame: player boxes, 360p} for the feet-level test of the automatic mode.
    Returns dict(decision, frame, point (360p px), dist, d_rule, band, diam, speed, court, scale, track)."""
    x, y, scale = tr.linked(cands, n, height)
    if mode == "challenge":
        k, pt = tr.lowest_point(x, y, fps)
    else:
        k, pt, _ = tr.contact(x, y, fps, persons)
    res = {"decision": None, "frame": k, "point": pt, "dist": None, "d_rule": None, "band": None,
           "diam": None, "speed": None, "court": None, "scale": scale, "track": (x, y)}
    if k is None:
        res["decision"] = "NO_CONTACT"
        return res
    if np.isnan(pt[1]):
        res["decision"] = "NO_BALL"
        return res
    frame = read_frame(k)
    court = detect_court(frame, court_colour) if frame is not None else None
    if court is None:
        res["decision"] = "NO_COURT"
        return res
    d = inside(court["polygon"], pt[0] / scale, pt[1] / scale) * scale
    diam, speed = ball_features(cands, x, y, k, height)
    decision, d_rule, band = rule(d, diam, speed, mode)
    res.update(decision=decision, dist=float(d), d_rule=d_rule, band=band, diam=diam, speed=speed, court=court)
    return res
