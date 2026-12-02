"""Perspective rectification of a plate crop before OCR.

A car arriving at an angle shows its plate as a trapezoid. The detector gives an
axis-aligned box, so OCR gets slanted, foreshortened characters — the main
cause of wrong / missing reads on side-on cars. Here the plate's four corners
are found inside the (padded) crop and the plate is warped to a flat rectangle
with the real 520x112 mm aspect ratio.

Classical first version: the plate is the largest bright quadrilateral whose
shape is plausible for a plate. When no such quadrilateral is found the crop is
returned unchanged (never worse than today). A keypoint model (YOLO26-pose)
can later supply the corners through `warp_plate` directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

PLATE_W_MM = 520.0
PLATE_H_MM = 112.0
PLATE_ASPECT = PLATE_W_MM / PLATE_H_MM  # ~4.64


@dataclass
class Rectified:
    image: np.ndarray            # flat plate (or the input crop if not rectified)
    corners: Optional[np.ndarray]  # 4x2 float32 TL, TR, BR, BL in crop coordinates
    rectified: bool
    angle: float = 0.0           # in-plane rotation removed (degrees), when no corners were found


def order_corners(pts: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def warp_plate(img: np.ndarray, corners: np.ndarray, out_h: int = 64) -> np.ndarray:
    out_w = int(round(out_h * PLATE_ASPECT))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(order_corners(corners), dst)
    return cv2.warpPerspective(img, m, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _plausible(quad: np.ndarray, crop_w: int, crop_h: int) -> bool:
    tl, tr, br, bl = quad
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    if min(top, bottom, left, right) < 4:
        return False
    w, h = (top + bottom) / 2, (left + right) / 2
    aspect = w / h
    # Side-on plates look narrower; very tall shapes are not plates.
    if not 1.8 <= aspect <= 6.5:
        return False
    # Opposite sides of a plate seen in perspective stay similar.
    if max(top, bottom) / min(top, bottom) > 1.6 or max(left, right) / min(left, right) > 2.2:
        return False
    # Must cover a good part of the detector's box (it was already around the plate).
    area = cv2.contourArea(quad.reshape(-1, 1, 2))
    if area < 0.35 * crop_w * crop_h:
        return False
    # The whole crop is not a find: the crop has a margin around the plate, so
    # a real plate never fills it corner to corner (and warping it is a no-op).
    frame = np.array([[0, 0], [crop_w - 1, 0], [crop_w - 1, crop_h - 1], [0, crop_h - 1]], np.float32)
    near = np.abs(quad - frame) <= np.array([0.025 * crop_w, 0.05 * crop_h], np.float32)
    return not near.all()


def find_plate_corners(crop: np.ndarray) -> Optional[np.ndarray]:
    """4 plate corners in crop coordinates, or None."""
    if crop is None or crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape[:2]
    if w < 40 or h < 12:
        return None
    # Work at a fixed scale so the kernel sizes mean the same everywhere.
    scale = 200.0 / w
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    best, best_area = None, 0.0
    # Bright plate background on darker surroundings: try Otsu and adaptive
    # masks, keep the largest plausible quadrilateral.
    _, otsu = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adapt = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, -5)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    for mask in (otsu, adapt):
        # Close the gaps the dark characters leave in the white background.
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < best_area:
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            quad = None
            for eps in (0.02, 0.04, 0.06):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4:
                    quad = approx
                    break
            if quad is None:
                # fall back to the rotated rectangle around the blob
                quad = cv2.boxPoints(cv2.minAreaRect(hull))
            q = order_corners(np.asarray(quad, dtype=np.float32))
            if _plausible(q, small.shape[1], small.shape[0]):
                best, best_area = q, area
    if best is None:
        return None
    return best / scale


def char_line(crop: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Slope angle (deg), centre y and character height of the plate's text
    line, from its dark character blobs. Works where the plate's outline
    can't be found (white plate on a white car, cut-off corners): the
    characters themselves give the rotation."""
    if crop is None or crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h0 = gray.shape[0]
    scale = 160.0 / max(1, h0)
    g = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    H, W = g.shape[:2]
    best = None
    for block in (31, 51):
        bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 10)
        n, _, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
        boxes = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if not (0.18 * H <= h <= 0.8 * H and 0.12 * h <= w <= 1.0 * h):
                continue
            if not (0.12 <= area / float(w * h) <= 0.85):
                continue
            boxes.append((cents[i][0], cents[i][1], h))
        if len(boxes) < 4:
            continue
        # keep the dominant character height (plate text), drop stray blobs
        hs = np.array([b[2] for b in boxes])
        med = np.median(hs)
        pts = np.array([(b[0], b[1]) for b in boxes if abs(b[2] - med) <= 0.3 * med], np.float32)
        if len(pts) < 4:
            continue
        # robust line: fit, drop the worst outliers, refit
        for _ in range(2):
            k, c = np.polyfit(pts[:, 0], pts[:, 1], 1)
            res = np.abs(pts[:, 1] - (k * pts[:, 0] + c))
            keep = res <= max(0.25 * med, np.percentile(res, 75))
            if keep.sum() < 4:
                break
            pts = pts[keep]
        # A plate has a handful of characters (measured: 5-8 blobs on real
        # plates, 16-30 on texture/noise) ...
        if not 4 <= len(pts) <= 12:
            continue
        k, c = np.polyfit(pts[:, 0], pts[:, 1], 1)
        span = float(pts[:, 0].max() - pts[:, 0].min())
        if span < 1.5 * med:           # characters must spread along a line
            continue
        # ... sitting on one line (median residual <= 0.06 char heights on real
        # plates, 0.7-0.96 on noise), at a plausible angle.
        if float(np.median(np.abs(pts[:, 1] - (k * pts[:, 0] + c)))) > 0.12 * med:
            continue
        if abs(np.degrees(np.arctan(k))) > 35:
            continue
        cand = (float(np.degrees(np.arctan(k))), float((k * W / 2 + c) / scale), float(med / scale), len(pts))
        if best is None or cand[3] > best[3]:
            best = cand
    if best is None:
        return None
    return best[0], best[1], best[2]


def deskew(crop: np.ndarray, angle: float, cy: float, char_h: float) -> np.ndarray:
    """Rotate the crop so the text line is horizontal and cut a band around it."""
    h, w = crop.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, cy), angle, 1.0)
    rot = cv2.warpAffine(crop, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    half = 0.95 * char_h
    y1, y2 = int(max(0, cy - half)), int(min(h, cy + half))
    return rot[y1:y2] if y2 - y1 >= 8 else rot


MIN_DESKEW_DEG = 3.0


# The outline found must agree with the text line's slope; otherwise it is
# some other bright shape (bumper, licence-plate frame of another size).
MAX_QUAD_TEXT_DISAGREEMENT_DEG = 8.0


def rectify_plate(crop: np.ndarray, out_h: int = 64) -> Rectified:
    corners = find_plate_corners(crop)
    line = char_line(crop)
    if corners is not None:
        tl, tr = order_corners(corners)[:2]
        quad_angle = float(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0])))
        if line is None or abs(quad_angle - line[0]) <= MAX_QUAD_TEXT_DISAGREEMENT_DEG:
            return Rectified(warp_plate(crop, corners, out_h=out_h), corners, True)
        corners = None
    if line is not None and abs(line[0]) >= MIN_DESKEW_DEG:
        angle, cy, ch = line
        return Rectified(deskew(crop, angle, cy, ch), None, True, angle)
    return Rectified(crop, None, False)


def plate_pixel_height(corners: np.ndarray) -> float:
    """Mean length of the plate's left and right edges, in pixels."""
    tl, tr, br, bl = order_corners(corners)
    return float((np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2)


def bbox_size(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = bbox
    return x2 - x1, y2 - y1
