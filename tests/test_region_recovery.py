import numpy as np
import pytest

from app.vision.ocr import OCRResult
from app.vision.region_recovery import (BLANK, K, OTHER, SYMBOLS, greedy_frames, recover_region,
                                        reduce_probs, region_from_text, split_read)


def probs_for(text: str, start: int = 2, step: int = 2, p: float = 0.95, T: int = 40) -> np.ndarray:
    """Per-step probabilities that read `text`, one character every `step` steps."""
    q = np.zeros((T, K))
    q[:, BLANK] = 1.0
    for i, ch in enumerate(text):
        t = start + i * step
        k = OTHER if ch == "?" else SYMBOLS.index(ch) + 1
        q[t] = (1 - p) / (K - 1)
        q[t, k] = p
    return q


class FakeOCR:
    """to_line: identity; line_probs: the main line first, then one reply per region crop."""

    def __init__(self, main: str, regions, region_p: float = 0.95):
        self.replies = [probs_for(main)] + [None if r is None else probs_for(r, p=region_p) for r in regions]
        self.calls = 0

    def to_line(self, crop):
        return crop

    def line_probs(self, line):
        q = self.replies[self.calls]
        self.calls += 1
        return q if q is not None else probs_for("")


LINE = np.zeros((48, 320, 3), np.uint8)


def test_split_read():
    assert split_read("1L032DB") == ("1", "L032DB", "")
    assert split_read("L032DB3") == ("", "L032DB", "3")
    assert split_read("123ABC") == ("", "123ABC", "")
    assert split_read("1L03ZDB") is None          # main part not in shape: nothing changed
    assert split_read("01L032DBXY9Z") is None     # no main part at the end


def test_long_junk_read_is_refused():
    # "01L" + "032DBX" (legal shape) + "YZ": the prefix is not a single digit
    ocr = FakeOCR("01L032DBXYZ", ["01"] * 3)
    assert recover_region(ocr, LINE, "01L032DBXYZ", 0.9) is None and ocr.calls == 0


@pytest.mark.parametrize("text,want", [("01", "01"), ("G1", "01"), ("?01?", "01"), ("10", "10"),
                                       ("1", None), ("011", None), ("99", None),
                                       ("AB", None), ("GG", None)])  # two letters: not a region read
def test_region_from_text(text, want):
    assert region_from_text(text) == want


def test_greedy_frames_positions():
    chars = greedy_frames(probs_for("01A", start=3, step=4))
    assert [(c, t) for c, _, t in chars] == [("0", 3), ("1", 7), ("A", 11)]


def test_reduce_probs_folds_lower_case_and_other():
    charset = ["blank", "a", "A", "1", "汉"]
    q = reduce_probs(np.array([[0.1, 0.2, 0.3, 0.1, 0.3]]), charset)
    assert q[0, SYMBOLS.index("A") + 1] == pytest.approx(0.5)
    assert q[0, OTHER] == pytest.approx(0.3)


def test_partial_region_digit_is_completed():
    got = recover_region(FakeOCR("1L032DB", ["01", "01", "G1"]), LINE, "1L032DB", 0.9)
    assert got is not None and got[0] == "01L032DB"


def test_region_must_end_with_the_digit_read():
    # crops say "10" but the plate read showed "...1" in front: never 10L032DB
    assert recover_region(FakeOCR("1L032DB", ["10", "10", "10"]), LINE, "1L032DB", 0.9) is None


def test_no_digit_read_needs_all_three_crops():
    assert recover_region(FakeOCR("L032DB", ["01", "01", None]), LINE, "L032DB", 0.9) is None
    got = recover_region(FakeOCR("L032DB", ["01", "01", "01"]), LINE, "L032DB", 0.9)
    assert got is not None and got[0] == "01L032DB"


def test_crops_disagreeing_give_nothing():
    assert recover_region(FakeOCR("1L032DB", ["01", "01", "?"]), LINE, "1L032DB", 0.9)[0] == "01L032DB"
    assert recover_region(FakeOCR("L032DB", ["01", "10", "01"]), LINE, "L032DB", 0.9) is None


def test_letter_in_front_is_refused_before_any_ocr():
    # bolt on the "0" of 01: read "AU841CA"; the crops then read "10" — refused up front
    ocr = FakeOCR("AU841CA", ["10", "10", "10"])
    assert recover_region(ocr, LINE, "AU841CA", 0.9) is None
    assert ocr.calls == 0


def test_confidence_is_the_lower_one():
    got = recover_region(FakeOCR("1L032DB", ["01", "01", "01"], region_p=0.7), LINE, "1L032DB", 0.9)
    assert got[1] == pytest.approx(0.7)


def test_steps_must_match_the_read():
    # the per-step read differs from the text the caller has: positions unknown
    assert recover_region(FakeOCR("1L032DE", ["01", "01", "01"]), LINE, "1L032DB", 0.9) is None


def test_engine_without_probabilities():
    class NoProbs(FakeOCR):
        def line_probs(self, line):
            return None
    assert recover_region(NoProbs("1L032DB", []), LINE, "1L032DB", 0.9) is None


# ---- through plate_read._read ----
from app.vision.plate_read import _read  # noqa: E402


class FakeEngine(FakeOCR):
    def __init__(self, text, regions):
        super().__init__(text, regions)
        self.text = text

    def recognize_plate(self, img, camera_id="default"):
        return [OCRResult(text=self.text, confidence=0.9)]


def test_read_recovers_only_when_enabled():
    best, norm, rec = _read(FakeEngine("1L032DB", ["01"] * 3), LINE, "t", recover=False)
    assert not norm.is_valid and not rec
    best, norm, rec = _read(FakeEngine("1L032DB", ["01"] * 3), LINE, "t", recover=True)
    assert rec and norm.is_valid and norm.normalized == "01L032DB" and norm.plate_type == "INDIVIDUAL"


def test_valid_read_is_left_alone():
    eng = FakeEngine("01L032DB", ["10"] * 3)
    best, norm, rec = _read(eng, LINE, "t", recover=True)
    assert norm.normalized == "01L032DB" and not rec and eng.calls == 0


def test_valid_foreign_plate_never_gets_a_region():
    eng = FakeEngine("A123BC77", ["01"] * 3)
    best, norm, rec = _read(eng, LINE, "t", recover=True)
    assert not rec and eng.calls == 0


def test_small_plate_never_gets_a_region():
    from app.vision.plate_read import REGION_MIN_PLATE_PX, read_plate

    frame = np.zeros((300, 600, 3), np.uint8)
    small = read_plate(frame, (100, 100, 200, 100 + REGION_MIN_PLATE_PX - 4),
                       FakeEngine("1L032DB", ["01"] * 3), region_recovery=True)
    assert not small.region_recovered and not small.norm.is_valid
    big = read_plate(frame, (100, 100, 300, 100 + REGION_MIN_PLATE_PX + 12),
                     FakeEngine("1L032DB", ["01"] * 3), region_recovery=True)
    assert big.region_recovered and big.norm.normalized == "01L032DB"
