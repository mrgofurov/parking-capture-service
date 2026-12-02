"""One plate crop -> best normalized read, with optional rectification.

Shared by the live pipeline and scripts/bench_plates.py so both measure the
same code path.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from app.vision.distance import distance_m
from app.vision.normalizer import NormalizationResult, normalize_plate
from app.vision.ocr import OCREngine, OCRResult, assemble_plate_candidates
from app.vision.preprocessing import plate_ocr_crop
from app.vision.rectify import order_corners, plate_pixel_height, rectify_plate

# A plate whose corners show less perspective than this is read as is (no
# second OCR): left/right edge length ratio, top-edge slope.
SKEW_EDGE_RATIO = 1.06
# Region recovery only on plates at least this tall (px in the frame): the
# region digits are half the plate's text height, and on a 21 px plate
# "90" / "80" cannot be told apart.
REGION_MIN_PLATE_PX = 28
SKEW_SLOPE = 0.06


def is_skewed(corners) -> bool:
    tl, tr, br, bl = order_corners(corners)
    left, right = float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr))
    ratio = max(left, right) / max(1e-6, min(left, right))
    dx = float(tr[0] - tl[0])
    slope = abs(float(tr[1] - tl[1]) / dx) if abs(dx) > 1e-6 else 1.0
    return ratio > SKEW_EDGE_RATIO or slope > SKEW_SLOPE


def _uzbek(norm) -> bool:
    """A standard Uzbek plate (individual / legal). The looser SPECIAL format
    (region + letter + 6 digits) is excluded: a misread individual plate whose
    last letters come out as digits (`01L032DB` -> `01L032087`) fits it."""
    return norm is not None and norm.is_valid and norm.plate_type in ("INDIVIDUAL", "LEGAL")


def _valid(norm) -> bool:
    return norm is not None and norm.is_valid


def combine_reads(raw, rect):
    """Pick from the raw-crop read and the flattened-plate read.

    Never invents a plate: when the two disagree on a valid plate the frame is
    dropped (consensus waits for the next one). A read only one of them found
    counts only if it is a standard Uzbek plate — blurred / angled Uzbek plates
    OCR into foreign- or special-looking strings, so those need both to agree. When both
    agree the lower confidence is kept, not the higher.
    """
    (rb, rn), (fb, fn) = raw, rect
    if _valid(rn) and _valid(fn):
        if rn.normalized == fn.normalized:
            best = rb if rb.confidence <= fb.confidence else fb
            return best, (rn if best is rb else fn), best is fb
        return rb, _rejected(rb.text), False
    if _uzbek(fn):
        return fb, fn, True
    if _uzbek(rn):
        return rb, rn, False
    # Nothing safe: keep a read for the overlay only, marked not valid.
    keep = rb if rb is not None else fb
    if keep is None:
        return None, None, False
    return keep, _rejected(keep.text), False


def _rejected(text: str) -> NormalizationResult:
    return NormalizationResult(original=text, normalized=text, is_valid=False, plate_type="INVALID")


@dataclass
class PlateRead:
    best: Optional[OCRResult]   # chosen OCR candidate (None: OCR found nothing)
    norm: object                # normalize_plate() result of best
    rectified: bool             # the read came from the flattened plate
    corners_found: bool
    plate_height_px: float      # from the corners when found, else the box height
    distance_m: Optional[float]
    region_recovered: bool = False  # region code read from its own box (region_recovery)


def _best_candidate(results: List[OCRResult]) -> Tuple[Optional[OCRResult], object]:
    """Best whole-plate read from the OCR fragments.

    Order: a valid Uzbek plate as read; then a valid Uzbek plate after
    dropping ONE character at either end (OCR reads the region separator /
    bolt as a leading character and the UZ flag as a trailing one, e.g.
    `G1G367MA3`); only then a foreign plate. So an Uzbek plate with an edge
    artefact is never passed on as a 9-character "foreign" plate.
    """
    if not results:
        return None, None
    cands = assemble_plate_candidates(results)
    if not cands:
        return None, None  # only the flag mark ("UZ") or empty fragments
    norms = [normalize_plate(c.text) for c in cands]
    for c, n in zip(cands, norms):
        if n.is_valid and n.plate_type != "FOREIGN":
            return c, n
    for c in cands:
        if len(c.text) < 8:
            continue
        for t in (c.text[1:], c.text[:-1]):
            n = normalize_plate(t)
            if n.is_valid and n.plate_type != "FOREIGN":
                return OCRResult(text=t, confidence=c.confidence), n
    for c, n in zip(cands, norms):
        if n.is_valid:
            return c, n
    return cands[0], norms[0]


def _read(ocr: OCREngine, img: np.ndarray, camera_id: str, recover: bool):
    """Best read of one plate image; with `recover`, a read whose region code
    was dropped (`1L032DB`) gets it from the region box (region_recovery).
    Returns (best, norm, recovered)."""
    results = ocr.recognize_plate(img, camera_id=camera_id)
    best, norm = _best_candidate(results)
    # Only an invalid read: a valid foreign plate ("A123BC77") never gets a region.
    if not recover or (norm is not None and norm.is_valid) or not results:
        return best, norm, False
    from app.vision.region_recovery import recover_region

    for r in results:
        got = recover_region(ocr, img, r.text, r.confidence, camera_id=camera_id)
        if got is None:
            continue
        n = normalize_plate(got[0])
        if _uzbek(n) and n.normalized == got[0]:
            return OCRResult(text=got[0], confidence=got[1]), n, True
    return best, norm, False


def read_plate(frame: np.ndarray, bbox, ocr: OCREngine, mode: str = "off", focal_px: float = 0.0,
               camera_id: str = "default", region_recovery: bool = False) -> PlateRead:
    crop = plate_ocr_crop(frame, bbox)
    x1, y1, x2, y2 = bbox
    height_px = float(y2 - y1)
    corners_found = False
    rect = None
    if mode in ("on", "fallback", "dual"):
        # More margin than the OCR crop: a rotated plate's corners and region
        # code stick out of the detector's box.
        rect = rectify_plate(plate_ocr_crop(frame, bbox, pad_x=0.10, pad_y=0.30))
        if rect.rectified and rect.corners is not None:
            corners_found = True
            height_px = plate_pixel_height(rect.corners)

    best = norm = None
    used_rect = recovered = False
    rec = region_recovery and height_px >= REGION_MIN_PLATE_PX
    if mode == "dual":
        rb, rn, r_rec = _read(ocr, crop, camera_id, rec)
        if rect is not None and rect.rectified and (rect.corners is None or is_skewed(rect.corners)):
            fb, fn, f_rec = _read(ocr, rect.image, camera_id, rec)
            best, norm, used_rect = combine_reads((rb, rn), (fb, fn))
            recovered = f_rec if used_rect else r_rec
        else:
            best, norm, recovered = rb, rn, r_rec
        return PlateRead(best, norm, used_rect, corners_found, height_px, distance_m(height_px, focal_px), recovered)
    if rect is not None and rect.rectified:
        best, norm, recovered = _read(ocr, rect.image, camera_id, rec)
        used_rect = best is not None
        if mode == "fallback" and not (norm is not None and norm.is_valid):
            best, norm, recovered = _read(ocr, crop, camera_id, rec)
            used_rect = False
    if best is None and not (mode == "fallback" and corners_found):
        best, norm, recovered = _read(ocr, crop, camera_id, rec)
    return PlateRead(best, norm, used_rect, corners_found, height_px, distance_m(height_px, focal_px), recovered)
