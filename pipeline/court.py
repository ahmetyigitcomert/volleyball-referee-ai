"""H3 - court boundary and court polygon, found again in every frame (the broadcast camera pans and zooms).

Steps (course topics in brackets):
 1. 3x3 Gaussian blur [filters], BGR -> HSV [colour spaces]
 2. court colour mask with HSV ranges per floor colour (orange or beige) [thresholding]
 3. opening removes specks, horizontal closing bridges the net post / players / lines [morphology]
 4. court component = biggest blob that is solid (area / convex hull area), so the hollow ring
    of floor outside the blue free zone (beige court) is not taken; if none, opening with a growing
    kernel cuts thin bridges to ad boards / outer floor and the search is repeated [morphology]
 5. boundary points: per column the top/bottom court pixel, per row the left/right court pixel;
    a side whose points mostly lie on the picture edge is off-screen
 6. a robust (Huber) least-squares line through each side: far/near sideline, left/right end line
    (red ad boards, shirts and TV graphics can stick to the orange court and pull a line away: a second line,
    through the points that most of the side agrees on, replaces it when it lies clearly better on the white
    line; for the sidelines the points where the floor first ends, seen from mid-court, are added)
 7. court-line mask = adaptive threshold on saturation (a white line is much less saturated than the
    orange/beige court and the blue free zone around it) and V > 150 [adaptive thresholding];
    global HSV / Otsu also take the beige floor, brightness-adaptive misses the lines on the orange court
 8. each line is pushed outwards onto the outer edge of the court line (ball on the line = IN);
    an end line with little line support is rejected (it was the picture edge or a player)
 9. corners = intersections of neighbouring lines; an end line outside the picture is reported as None
"""
import cv2
import numpy as np

COURT_COLOURS = {  # OpenCV HSV ranges (H 0-179) of the court floor
    "orange": [((0, 70, 120), (22, 255, 255)), ((170, 70, 120), (179, 255, 255))],  # two shades, blue free zone
    "beige": [((5, 20, 170), (35, 110, 255))],                                      # blue free zone
}
LINE_BLOCK, LINE_C, LINE_MIN_V = 21, -20, 150  # adaptive threshold block size / offset, min brightness
MIN_AREA = 0.03          # court must cover at least 3 % of the picture
MIN_SOLIDITY = 0.75
BORDER = 3               # px: boundary points this close to the picture edge are not court lines
MIN_VISIBLE = 0.4        # share of a side's boundary points that must be off the picture edge
MIN_SUPPORT = 0.5        # share of an end line's samples that must hit a court-line pixel
MIN_GAIN = 0.15          # a line is replaced by its second fit only if the support grows by this much
WORK_W = 640             # the px constants above are tuned on 640x360 frames: wider frames are shrunk first


def court_mask(bgr, court_colour):
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (3, 3), 0), cv2.COLOR_BGR2HSV)
    mask = np.zeros(bgr.shape[:2], np.uint8)
    for lo, hi in COURT_COLOURS[court_colour]:
        mask |= cv2.inRange(hsv, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 15), np.uint8))  # bridge vertical gaps
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask, hsv


def line_mask(hsv):
    """Court lines: clearly less saturated than their surroundings (adaptive threshold on 255-S) and bright.
    Brightness alone fails on the orange court (the light-blue free zone is as bright as the lines)."""
    low_s = cv2.adaptiveThreshold(255 - hsv[:, :, 1], 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                  LINE_BLOCK, LINE_C)
    return low_s & cv2.inRange(hsv[:, :, 2], LINE_MIN_V, 255)


def select_court(mask):
    """Biggest solid connected component, filled (holes from players removed)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best, best_area = None, MIN_AREA * mask.size
    for k in range(1, n):
        area = stats[k, cv2.CC_STAT_AREA]
        if area < best_area:
            continue
        cnts, _ = cv2.findContours((labels == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area and cv2.contourArea(cnt) / hull_area >= MIN_SOLIDITY:
            best, best_area = cnt, area
    if best is None:
        return None
    court = np.zeros_like(mask)
    cv2.drawContours(court, [best], -1, 255, cv2.FILLED)
    return court


def find_court(mask):
    for k in (0, 7, 11, 15):  # no court? open with a growing kernel to cut thin bridges to boards / outer floor
        m = mask if k == 0 else cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        court = select_court(m)
        if court is not None:
            return court
    return None


def fit_line(points):
    """Robust line through points -> (point, unit direction) or None."""
    if len(points) < 10:
        return None
    vx, vy, x0, y0 = cv2.fitLine(np.float32(points), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def inner_points(mask, court, side_pts, side):
    """Like the far / near boundary points, but where the floor first ends going out from the middle row."""
    mid = int(np.median(np.where(court.any(axis=1))[0]))
    out = []
    for x, _ in side_pts:
        col = mask[mid::-1, x] if side == "far" else mask[mid:, x]
        k = np.argmax(col == 0) - 1  # -1: a player on the middle row, or no end in this column
        if k > 0:
            out.append((x, mid - k if side == "far" else mid + k))
    return out


def main_points(points, tol=2.0):
    """The points within tol px of the line that the most points agree on (all lines through 40 spread points)."""
    pts = np.float64(points)
    seeds = np.unique(pts, axis=0)
    seeds = seeds[np.linspace(0, len(seeds) - 1, min(40, len(seeds))).astype(int)]
    i, j = np.triu_indices(len(seeds), 1)
    d = seeds[j] - seeds[i]
    n = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.linalg.norm(d, axis=1)[:, None]
    near = np.abs(n @ pts.T - np.sum(n * seeds[i], axis=1)[:, None]) <= tol
    return pts[near[np.argmax(near.sum(axis=1))]]


def boundary_points(court):
    h, w = court.shape
    cols = np.where(court.any(axis=0))[0]
    rows = np.where(court.any(axis=1))[0]
    sides = {"far": [(x, np.argmax(court[:, x] > 0)) for x in cols],
             "near": [(x, h - 1 - np.argmax(court[::-1, x] > 0)) for x in cols],
             "left": [(np.argmax(court[y] > 0), y) for y in rows],
             "right": [(w - 1 - np.argmax(court[y, ::-1] > 0), y) for y in rows]}
    span = {"far": (0.15, 0.85), "near": (0.15, 0.85), "left": (0.2, 0.8), "right": (0.2, 0.8)}
    out = {}
    for side, pts in sides.items():
        lo, hi = span[side]  # keep the middle of each side: corners belong to two sides
        pts = pts[int(len(pts) * lo):int(len(pts) * hi)]
        visible = [(x, y) for x, y in pts if BORDER <= x < w - BORDER and BORDER <= y < h - BORDER]
        out[side] = visible if len(visible) >= MIN_VISIBLE * max(len(pts), 1) else []  # mostly on the edge
    return out


def snap_to_line(line, side_pts, lines_px, court, max_shift=6):
    """Move the line outwards to the outer edge of the court line next to it.
    Only the stretch covered by this side's boundary points is used (no ad stickers beyond the corners).
    Returns (line, support): support = share of samples that found a court-line pixel."""
    p, d = line
    n = np.array([-d[1], d[0]])
    h, w = court.shape
    probe = (p + 4 * n).astype(int)
    if 0 <= probe[0] < w and 0 <= probe[1] < h and court[probe[1], probe[0]]:
        n = -n  # make the normal point out of the court
    samples, pts = side_pts[::3], []
    for bp in samples:
        q = p + np.dot(np.float64(bp) - p, d) * d  # boundary point projected onto the line
        last = None
        for s in range(-3, max_shift + 1):
            x, y = (q + s * n).round().astype(int)
            if not (0 <= x < w and 0 <= y < h):
                break
            if lines_px[y, x]:
                last = s
            elif last is not None:
                break  # left the line
        if last is not None:
            pts.append(q + last * n)
    support = len(pts) / max(len(samples), 1)
    snapped = fit_line(pts)
    return (snapped if snapped is not None else line), support


def intersect(a, b):
    (p1, d1), (p2, d2) = a, b
    m = np.array([d1, -d2]).T
    if abs(np.linalg.det(m)) < 1e-6:
        return None
    t = np.linalg.solve(m, p2 - p1)[0]
    return p1 + t * d1


def detect_court(bgr, court_colour):
    """Returns dict(lines, support, corners, polygon, mask, court, lines_px) or None when no court is visible.

    corners: far_left, far_right, near_right, near_left (None if that end line is off-screen).
    polygon: court area clipped to the picture (an off-screen end is closed by the picture edge).
    Frames wider than WORK_W are processed shrunk; lines, corners and polygon are scaled back to the
    frame, the masks stay at the shrunk size.
    """
    s = bgr.shape[1] / WORK_W
    if s > 1:
        small = cv2.resize(bgr, (WORK_W, round(bgr.shape[0] / s)), interpolation=cv2.INTER_AREA)
        res = detect_court(small, court_colour)
        if res is not None:
            res["lines"] = {k: None if ln is None else (ln[0] * s, ln[1]) for k, ln in res["lines"].items()}
            res["corners"] = {k: None if c is None else c * s for k, c in res["corners"].items()}
            res["polygon"] = np.float32(res["polygon"] * s)
        return res
    mask, hsv = court_mask(bgr, court_colour)
    court = find_court(mask)
    if court is None:
        return None
    pts = boundary_points(court)
    lines_px = line_mask(hsv)
    lines, support = {}, {}
    for side, side_pts in pts.items():
        ln = fit_line(side_pts)
        if ln is not None:
            ln, support[side] = snap_to_line(ln, side_pts, lines_px, court)
            more = inner_points(mask, court, side_pts, side) if side in ("far", "near") else []
            if len(side_pts) >= 10:
                main = main_points(side_pts + more)
                second, sup = snap_to_line(fit_line(main), main, lines_px, court)
                if sup > support[side] + MIN_GAIN:
                    ln, support[side] = second, sup
            if side in ("left", "right") and support[side] < MIN_SUPPORT:
                ln = None  # no court line under it: picture edge, player or net post
        lines[side] = ln
    if lines["far"] is None or lines["near"] is None:
        return None

    h, w = court.shape
    edge_l = (np.array([0.0, 0.0]), np.array([0.0, 1.0]))
    edge_r = (np.array([w - 1.0, 0.0]), np.array([0.0, 1.0]))
    left = lines["left"] if lines["left"] is not None else edge_l
    right = lines["right"] if lines["right"] is not None else edge_r
    poly = [intersect(lines["far"], left), intersect(lines["far"], right),
            intersect(lines["near"], right), intersect(lines["near"], left)]
    if any(c is None for c in poly):
        return None
    corners = dict(zip(["far_left", "far_right", "near_right", "near_left"], poly))
    if lines["left"] is None:
        corners["far_left"] = corners["near_left"] = None
    if lines["right"] is None:
        corners["far_right"] = corners["near_right"] = None
    return {"lines": lines, "support": support, "corners": corners, "polygon": np.float32(poly),
            "mask": mask, "court": court, "lines_px": lines_px}


def inside(polygon, x, y):
    """Signed distance in px: > 0 inside the court, < 0 outside (cv2.pointPolygonTest)."""
    return cv2.pointPolygonTest(polygon.reshape(-1, 1, 2), (float(x), float(y)), True)


if __name__ == "__main__":  # self-check (python -m pipeline.court): a red board and a graphic stuck to the court
    img = np.full((360, 640, 3), (170, 160, 20), np.uint8)  # blue free zone
    cv2.rectangle(img, (0, 180), (639, 300), (110, 140, 240), -1)
    cv2.rectangle(img, (0, 180), (639, 300), (255, 255, 255), 3)
    cv2.fillPoly(img, [np.array([(0, 170), (60, 170), (0, 260)])], (170, 160, 20))  # left end line, partly visible
    cv2.line(img, (60, 180), (0, 260), (255, 255, 255), 3)
    clean = detect_court(img, "orange")["polygon"]
    cv2.rectangle(img, (60, 130), (300, 150), (40, 30, 200), -1)
    cv2.rectangle(img, (180, 150), (200, 182), (40, 30, 200), -1)
    cv2.rectangle(img, (40, 296), (200, 325), (40, 30, 200), -1)
    assert np.abs(detect_court(img, "orange")["polygon"] - clean).max() < 2, "court line pulled away"
    print("ok")
