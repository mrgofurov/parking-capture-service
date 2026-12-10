"""Plate formats from the state register (green D/T/X, CMD, UN; green M,
yellow H; two-row motorcycle / trailer plates). User request 2026-12-10."""
import numpy as np
import pytest

from app.vision.normalizer import normalize_plate
from app.vision.ocr import OCRResult
from app.vision.plate_read import is_two_row, read_plate


@pytest.mark.parametrize("raw,want,ptype", [
    ("D123456", "D123456", "DIPLOMATIC"),
    ("T 000123", "T000123", "DIPLOMATIC"),
    ("X094238", "X094238", "DIPLOMATIC"),
    ("D12345G", "D123456", "DIPLOMATIC"),   # G read for 6
    ("CMD0001", "CMD0001", "CMD"),
    ("CMDO0O1", "CMD0001", "CMD"),          # two O for 0
    ("UN 1234", "UN1234", "UN"),
    ("01M025845", "01M025845", "SPECIAL"),
    ("O1M0Z5845", "01M025845", "SPECIAL"),  # region O1, Z for 2
    ("01H012245", "01H012245", "SPECIAL"),
])
def test_register_formats(raw, want, ptype):
    r = normalize_plate(raw)
    assert r.is_valid and r.normalized == want and r.plate_type == ptype


@pytest.mark.parametrize("raw", [
    "0123456",     # a "0" is not a "D": a 7-digit fragment
    "A123456",     # no such series without a region
    "M022836",     # green M plate without its region stays a partial read
    "D1234",       # too short
    "DOOOO56",     # too many swaps
    "CM00001",     # CMD prefix not read
    "UN12",
])
def test_not_a_register_plate(raw):
    r = normalize_plate(raw)
    assert not (r.is_valid and r.plate_type in ("DIPLOMATIC", "CMD", "UN"))


def test_private_m_h_plate_with_trailing_artefact_is_not_special():
    # Code review 2026-12-10: the flag read as a 9th character.
    for raw in ("75M592BS3", "01M032DB7"):
        assert normalize_plate(raw).plate_type != "SPECIAL"


def test_standard_plates_unchanged():
    assert normalize_plate("01A123BC").normalized == "01A123BC"
    assert normalize_plate("01123ABC").plate_type == "LEGAL"
    assert not normalize_plate("01A123B").is_valid  # cut on the right


@pytest.mark.parametrize("raw,want", [
    ("12301/AA", "01123AA"),     # number, region on the right
    ("1234 01/AB", "011234AB"),
    ("01123/AA", "01123AA"),     # region on the left
    ("123O1/A8", "01123AB"),     # look-alikes
])
def test_two_row(raw, want):
    r = normalize_plate(raw)
    assert r.is_valid and r.normalized == want and r.plate_type == "TWO_ROW"


@pytest.mark.parametrize("raw", ["12/AA", "12301/A", "12301/1234", "ABCDE/AA", "12399/AA"])
def test_two_row_rejects(raw):
    assert not normalize_plate(raw).is_valid


class _RowOCR:
    """Reads the top half as `top`, the bottom half as `bottom`."""

    def __init__(self, top, bottom):
        self.top, self.bottom, self.heights = top, bottom, []

    def recognize_plate(self, img, camera_id="default"):
        self.heights.append(img.shape[0])
        text = self.top if len(self.heights) == 1 else self.bottom
        return [OCRResult(text=text, confidence=0.9)]


def test_two_row_plate_read_row_by_row():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    box = (600, 400, 690, 460)  # 90 x 60: two-row
    assert is_two_row(box) and not is_two_row((600, 400, 800, 445))
    ocr = _RowOCR("12301", "AA")
    r = read_plate(frame, box, ocr)
    assert r.norm.is_valid and r.norm.normalized == "01123AA"
    assert len(ocr.heights) == 2
    assert r.best.text == "12301/AA"
