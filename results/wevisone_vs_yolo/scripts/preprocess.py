"""Input preprocessing (the opposite of corruptions.py): applied identically to every image of a spec.

Used through the same spec suffix as corruptions, e.g. uclm:test~noicon1, busi:train~clahe1,
uclm:test~noicon-clahe1 (ops chained left to right with '-'; the trailing digit is the version, always 1).
Parameters are fixed a priori (not tuned on any test set).

  noicon  detect the scanner body-mark pictogram box in the bottom-right corner (a flat mid-gray rectangle,
          e.g. 80x78 px at gray 134 on BUS-UCLM) and replace it by the vertically mirrored strip of tissue directly above it. No-op when no such box is found.
  clahe   CLAHE, clip limit 2.0, 8x8 tiles.
  despk   speckle reduction: non-local means (h=10, 7x7 patch, 21x21 search).
Masks are never changed.
"""
from __future__ import annotations

import cv2
import numpy as np

OPS = {"noicon", "clahe", "despk"}


def is_preprocess(family: str) -> bool:
    return all(op in OPS for op in family.split("-"))


def icon_box(gray: np.ndarray):
    """(x0, y0, x1, y1) of a flat, mid-gray, rectangle-filling component anchored in the bottom-right corner, or None."""
    h, w = gray.shape
    cy, cx = int(h * 0.80), int(w * 0.84)
    c = gray[cy:, cx:]
    hist = np.bincount(c.ravel(), minlength=256)
    hist[:100] = 0  # pictogram background is mid-gray (134 on BUS-UCLM); dark frames / text are not
    hist[201:] = 0
    level = int(hist.argmax())
    if hist[level] < 0.15 * c.size:  # pictogram background is one exact gray value over much of the corner
        return None
    flat = (c == level).astype(np.uint8)  # rendered graphic: exactly one value, unlike speckled tissue
    # bridge pictogram strokes and overlay lines (e.g. a caliper line) that split the flat background
    flat = cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))  # drop isolated tissue pixels at that value
    merged = cv2.morphologyEx(flat, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(merged)
    if n < 2:
        return None
    i = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
    x, y, bw, bh, area = st[i]
    x0, y0 = cx + x, cy + y
    touches = x0 + bw >= w - 3 and y0 + bh >= h - 3
    size_ok = bw >= 0.04 * w and bh >= 0.06 * h
    if not (touches and size_ok and area >= 0.5 * bw * bh):
        return None
    return max(0, x0 - 12), max(0, y0 - 6), w, h  # margin covers the box frame line and the outline stroke


def _noicon(g):
    box = icon_box(g)
    if box is None:
        return g
    x0, y0, x1, y1 = box
    bh = y1 - y0
    if y0 < bh:
        return g
    out = g.copy()
    out[y0:y1, x0:x1] = g[y0 - bh:y0, x0:x1][::-1]  # mirror the tissue directly above into the box
    return out


def apply(gray: np.ndarray, family: str) -> np.ndarray:
    g = gray
    for op in family.split("-"):
        if op == "noicon":
            g = _noicon(g)
        elif op == "clahe":
            g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
        elif op == "despk":
            g = cv2.fastNlMeansDenoising(g, None, h=10, templateWindowSize=7, searchWindowSize=21)
        else:
            raise ValueError(op)
    return g
