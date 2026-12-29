"""Week 1 preprocessing: grayscale, gamma, histogram equalization, Gaussian / median filters."""
import cv2
import numpy as np

MODES = ["raw", "gray", "gamma", "histeq", "gauss", "median"]


def to_gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def gamma_correct(frame, gamma):
    # s = 255 * (r / 255) ^ gamma  ->  gamma < 1 brightens, gamma > 1 darkens
    table = np.round(255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return cv2.LUT(frame, table)


def equalize(frame):
    if frame.ndim == 2:
        return cv2.equalizeHist(frame)
    # Equalize only the brightness (Y) channel so colors stay usable for the HSV ball mask later.
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def gaussian(frame, k=5):
    return cv2.GaussianBlur(frame, (k, k), 0)


def median(frame, k=5):
    return cv2.medianBlur(frame, k)


def apply(frame, mode, gamma=1.5):
    if mode == "raw":
        return frame
    if mode == "gray":
        return to_gray(frame)
    if mode == "gamma":
        return gamma_correct(frame, gamma)
    if mode == "histeq":
        return equalize(frame)
    if mode == "gauss":
        return gaussian(frame)
    if mode == "median":
        return median(frame)
    raise ValueError(f"Unknown mode: {mode}")


def comparison_grid(frame, gamma=1.5, tile_width=480):
    """All modes side by side (2 x 3) with labels, for the before/after report figures."""
    h, w = frame.shape[:2]
    size = (tile_width, int(h * tile_width / w))
    tiles = []
    for mode in MODES:
        out = apply(frame, mode, gamma)
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        tile = cv2.resize(out, size)
        label = f"{mode} (g={gamma:.1f})" if mode == "gamma" else mode
        cv2.putText(tile, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(tile)
    return np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
