import cv2
import numpy as np
import pytest

from app.vision.distance import distance_m, focal_from_measurement
from app.vision.rectify import PLATE_ASPECT, find_plate_corners, order_corners, plate_pixel_height, rectify_plate


def synthetic_plate(corners, size=(260, 90)):
    """A white plate with dark text drawn in perspective on a grey background."""
    w, h = 520, 112
    flat = np.full((h, w, 3), 255, np.uint8)
    cv2.rectangle(flat, (2, 2), (w - 3, h - 3), (20, 20, 20), 4)
    cv2.putText(flat, "01 A 123 BC", (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (15, 15, 15), 8)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    m = cv2.getPerspectiveTransform(src, np.array(corners, np.float32))
    bg = np.full((size[1], size[0], 3), 90, np.uint8)
    warped = cv2.warpPerspective(flat, m, size, dst=bg, borderMode=cv2.BORDER_TRANSPARENT)
    return warped


@pytest.mark.parametrize("corners", [
    [[12, 18], [248, 10], [246, 72], [14, 66]],   # car arriving from the left
    [[20, 10], [240, 22], [238, 78], [22, 70]],   # from the right
    [[10, 20], [250, 20], [250, 72], [10, 72]],   # straight on
])
def test_finds_corners_of_angled_plate(corners):
    img = synthetic_plate(corners)
    found = find_plate_corners(img)
    assert found is not None
    err = np.abs(order_corners(found) - np.array(corners, np.float32)).max()
    assert err < 8, f"corner error {err:.1f} px"


def test_rectified_plate_has_plate_aspect():
    img = synthetic_plate([[12, 18], [248, 10], [246, 72], [14, 66]])
    r = rectify_plate(img, out_h=64)
    assert r.rectified
    h, w = r.image.shape[:2]
    assert h == 64 and abs(w / h - PLATE_ASPECT) < 0.05


def test_no_plate_returns_input_unchanged():
    noise = np.random.default_rng(0).integers(0, 255, (60, 200, 3), dtype=np.uint8)
    r = rectify_plate(noise)
    assert not r.rectified and r.image is noise


def test_plate_height_ignores_yaw():
    # Same plate height, width squeezed by a side angle: height unchanged.
    straight = np.array([[0, 0], [200, 0], [200, 43], [0, 43]], np.float32)
    angled = np.array([[0, 0], [120, 3], [120, 46], [0, 43]], np.float32)
    assert plate_pixel_height(straight) == pytest.approx(43, abs=0.5)
    assert plate_pixel_height(angled) == pytest.approx(43, abs=0.5)


def test_distance_round_trip():
    f = focal_from_measurement(plate_height_px=40, known_distance_m=5.0)
    assert distance_m(40, f) == pytest.approx(5.0)
    assert distance_m(20, f) == pytest.approx(10.0)  # half the size, twice as far
    assert distance_m(40, 0) is None


# ---- dual mode: combine the raw-crop and flattened-plate reads ----
from app.vision.normalizer import normalize_plate  # noqa: E402
from app.vision.ocr import OCRResult  # noqa: E402
from app.vision.plate_read import combine_reads  # noqa: E402


def _r(text, conf):
    return OCRResult(text=text, confidence=conf), normalize_plate(text)


def test_dual_agreement_keeps_lower_confidence():
    best, norm, _ = combine_reads(_r("01A123BC", 0.95), _r("01A123BC", 0.81))
    assert norm.is_valid and norm.normalized == "01A123BC" and best.confidence == 0.81


def test_dual_disagreement_is_dropped():
    # e.g. raw 01H412GC, flattened 01H412EC: never pick one of two plates
    best, norm, _ = combine_reads(_r("01H412GC", 0.90), _r("01H412EC", 0.96))
    assert best is not None and not norm.is_valid


def test_dual_single_uzbek_read_is_used():
    best, norm, rect = combine_reads(_r("0", 0.3), _r("01A123BC", 0.9))
    assert norm.is_valid and norm.normalized == "01A123BC" and rect


def test_dual_single_foreign_read_is_rejected():
    # blurred Uzbek plate OCR'd into a foreign-looking string
    best, norm, _ = combine_reads(_r("ZZ", 0.2), _r("L0320B7", 0.86))
    assert not norm.is_valid


# ---- edge artefacts around an Uzbek plate ----
from app.vision.plate_read import _best_candidate  # noqa: E402


@pytest.mark.parametrize("raw,want", [
    ("G1G367MA3", "01G367MA"),    # separator read as G, flag as 3
    ("40K540JA3", "40K540JA"),    # flag as 3
    ("101F195PA", "01F195PA"),    # bolt as 1
])
def test_edge_artefact_is_trimmed_to_uzbek_plate(raw, want):
    best, norm = _best_candidate([OCRResult(text=raw, confidence=0.9)])
    assert norm.is_valid and norm.plate_type != "FOREIGN" and norm.normalized == want


def test_trim_never_makes_up_a_region():
    # 7 characters after trimming: region missing -> still not a plate
    best, norm = _best_candidate([OCRResult(text="A359EA3", confidence=0.9)])
    assert not (norm.is_valid and norm.plate_type != "FOREIGN")


def test_real_uzbek_read_untouched():
    best, norm = _best_candidate([OCRResult(text="01A123BC", confidence=0.9)])
    assert norm.normalized == "01A123BC"


def test_dual_single_special_read_is_rejected():
    # 01L032DB at an angle, flattened read "DB" as "087": fits the SPECIAL format
    best, norm, _ = combine_reads(_r("ZZ", 0.2), _r("01L032087", 0.92))
    assert not norm.is_valid


def test_only_flag_mark_read_gives_nothing():
    # OCR saw only the "UZ" of the flag: no candidate, no crash
    assert _best_candidate([OCRResult(text="UZ", confidence=0.9)]) == (None, None)
