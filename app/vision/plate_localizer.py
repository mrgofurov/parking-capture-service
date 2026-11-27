"""Classical (no-model) licence plate localisation inside a vehicle crop.

Used when no dedicated plate-detection model is configured. Uzbek plates are
white rectangles (~520x112 mm, aspect ≈ 4.6) carrying a dense row of dark
characters, so a plate shows up as a bright, wide blob with many vertical
edges. Pipeline:

    gray → blackhat (dark glyphs on light) + vertical Sobel → threshold →
    horizontal closing (merges glyphs into one blob) → contours →
    geometric filter (aspect, size, position) → score (edges × brightness ×
    shape) → tighten the box to the white plate background.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

PLATE_ASPECT = 520.0 / 112.0  # ≈ 4.64


@dataclass
class PlateCandidate:
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2 in crop coordinates
    score: float


def _tighten(gray: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Shrink/extend a rough box to the bright plate background around it."""
    h, w = gray.shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    # search a slightly larger window around the blob
    sx1, sy1 = max(0, x1 - bw // 6), max(0, y1 - bh // 2)
    sx2, sy2 = min(w, x2 + bw // 6), min(h, y2 + bh // 2)
    roi = gray[sy1:sy2, sx1:sx2]
    if roi.size == 0:
        return box
    _, bright = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, bw // 8), 3)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    cx, cy = (x1 + x2) // 2 - sx1, (y1 + y2) // 2 - sy1
    best = None
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if not (x <= cx <= x + ww and y <= cy <= y + hh):
            continue
        aspect = ww / max(1, hh)
        if 2.0 <= aspect <= 7.5 and ww >= bw * 0.7 and ww <= bw * 1.6:
            if best is None or area > best[4]:
                best = (x, y, ww, hh, area)
    if best is None:
        return box
    x, y, ww, hh, _ = best
    return (sx1 + x, sy1 + y, sx1 + x + ww, sy1 + y + hh)


def _char_line_candidates(gray: np.ndarray) -> List[PlateCandidate]:
    """Find rows of 4-12 character-like dark blobs of equal height (a plate's text line)."""
    h, w = gray.shape
    binv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 9)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binv, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if not (7 <= ch <= 0.16 * h) or cw < 2 or cw > ch * 1.1:
            continue
        ratio = ch / cw
        fill = area / float(cw * ch)
        if 1.0 <= ratio <= 7.0 and 0.15 <= fill <= 0.92 and (y + ch / 2) > 0.25 * h:
            comps.append((x, y, cw, ch))
    comps.sort(key=lambda c: c[0])

    parent = list(range(len(comps)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, (xi, yi, wi, hi) in enumerate(comps):
        cyi = yi + hi / 2
        for j in range(i + 1, len(comps)):
            xj, yj, wj, hj = comps[j]
            if xj > xi + wi + 1.6 * hi:
                break
            mh = max(hi, hj)
            if abs(hi - hj) <= 0.3 * mh and abs((yj + hj / 2) - cyi) <= 0.35 * mh:
                parent[find(j)] = find(i)

    groups = {}
    for i in range(len(comps)):
        groups.setdefault(find(i), []).append(comps[i])

    cands: List[PlateCandidate] = []
    for g in groups.values():
        k = len(g)
        if not (4 <= k <= 12):
            continue
        mh = float(np.median([c[3] for c in g]))
        gx1 = min(c[0] for c in g)
        gx2 = max(c[0] + c[2] for c in g)
        gy1 = min(c[1] for c in g)
        gy2 = max(c[1] + c[3] for c in g)
        line_aspect = (gx2 - gx1) / mh
        if not (2.5 <= line_aspect <= 10.0):
            continue
        # plate = text line + margins (flag/UZ on the right, border around)
        x1 = int(max(0, gx1 - 0.35 * mh))
        x2 = int(min(w, gx2 + 0.9 * mh))
        y1 = int(max(0, gy1 - 0.3 * mh))
        y2 = int(min(h, gy2 + 0.3 * mh))
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        brightness = float(np.percentile(roi, 80)) / 255.0
        aspect = (x2 - x1) / max(1, (y2 - y1))
        shape = max(0.0, 1.0 - abs(np.log(aspect / PLATE_ASPECT)))
        count = min(k, 8) / 8.0
        centred = 1.0 - min(1.0, abs((x1 + x2) / 2 / w - 0.5) * 1.6)
        score = 0.40 * count + 0.25 * shape + 0.25 * brightness + 0.10 * centred
        cands.append(PlateCandidate((x1, y1, x2, y2), score))
    return cands


def localize_plates(vehicle_crop: np.ndarray, max_candidates: int = 2) -> List[PlateCandidate]:
    """Return plate candidates (best first) in vehicle-crop coordinates."""
    if vehicle_crop is None or vehicle_crop.size == 0:
        return []
    H, W = vehicle_crop.shape[:2]
    if W < 60 or H < 40:
        return []

    gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY) if vehicle_crop.ndim == 3 else vehicle_crop
    # normalise scale so kernel sizes behave the same for near and far cars
    scale = 480.0 / W if W > 480 else (320.0 / W if W < 320 else 1.0)
    if scale != 1.0:
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        gray = cv2.resize(gray, (int(W * scale), int(H * scale)), interpolation=interp)
    h, w = gray.shape
    gray = cv2.bilateralFilter(gray, 7, 40, 40)

    # 1) primary: a row of characters
    cands = sorted(_char_line_candidates(gray), key=lambda c: c.score, reverse=True)
    if cands and cands[0].score >= 0.6:
        return _rescale(cands[:max_candidates], scale, W, H, pad=False)

    # dark glyphs on a light plate → blackhat highlights them
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, w // 18), max(5, h // 40)))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, bh_kernel)
    gradx = cv2.convertScaleAbs(cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3))
    gradx = cv2.GaussianBlur(gradx, (5, 5), 0)
    _, mask = cv2.threshold(gradx, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # glyphs → one horizontal blob
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(13, w // 14), max(3, h // 60)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    mask = cv2.erode(mask, None, iterations=1)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # 2) fallback: bright blob with dense vertical edges
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bh == 0:
            continue
        aspect = bw / bh
        cy = (y + bh / 2) / h
        cx = (x + bw / 2) / w
        if not (2.2 <= aspect <= 7.5):
            continue
        if not (0.08 * w <= bw <= 0.65 * w):
            continue
        if cy < 0.30:  # plates sit in the lower part of a car (front or rear)
            continue

        box = _tighten(gray, (x, y, x + bw, y + bh))
        tx1, ty1, tx2, ty2 = box
        tw, th = tx2 - tx1, ty2 - ty1
        if tw <= 0 or th <= 0:
            continue
        t_aspect = tw / th
        if not (2.2 <= t_aspect <= 7.5):
            continue

        roi = gray[ty1:ty2, tx1:tx2]
        edges = gradx[ty1:ty2, tx1:tx2]
        brightness = float(np.percentile(roi, 75)) / 255.0  # plate background is light
        edge_density = float((edges > 40).mean())
        shape = max(0.0, 1.0 - abs(np.log(t_aspect / PLATE_ASPECT)))  # 1.0 at 4.64
        centred = 1.0 - min(1.0, abs(cx - 0.5) * 1.6)
        score = edge_density * 0.35 + brightness * 0.30 + shape * 0.25 + centred * 0.10
        # blob boxes are less reliable than a character row: keep them below it
        cands.append(PlateCandidate(box, score * 0.85))

    cands.sort(key=lambda c: c.score, reverse=True)
    return _rescale(cands[:max_candidates], scale, W, H, pad=True)


def _rescale(cands: List[PlateCandidate], scale: float, W: int, H: int, pad: bool) -> List[PlateCandidate]:
    out = []
    for c in cands:
        x1, y1, x2, y2 = c.bbox
        if scale != 1.0:
            x1, y1, x2, y2 = (int(round(v / scale)) for v in (x1, y1, x2, y2))
        pad_x = max(2, (x2 - x1) // 30) if pad else 0
        pad_y = max(2, (y2 - y1) // 10) if pad else 0
        out.append(PlateCandidate(
            (max(0, x1 - pad_x), max(0, y1 - pad_y), min(W, x2 + pad_x), min(H, y2 + pad_y)),
            round(min(0.99, c.score), 3),
        ))
    return out


def best_plate(vehicle_crop: np.ndarray, min_score: float = 0.45) -> Optional[PlateCandidate]:
    cands = localize_plates(vehicle_crop, max_candidates=1)
    if cands and cands[0].score >= min_score:
        return cands[0]
    return None
