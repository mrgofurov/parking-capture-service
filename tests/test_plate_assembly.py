from app.vision.normalizer import normalize_plate
from app.vision.ocr import OCRResult, assemble_plate_candidates


def frag(text, x, conf=0.9):
    """OCR fragment whose box starts at x."""
    return OCRResult(text=text, confidence=conf, bounding_box=[(x, 0), (x + 10, 0), (x + 10, 10), (x, 10)])


def first_valid(results):
    for cand in assemble_plate_candidates(results):
        n = normalize_plate(cand.text)
        if n.is_valid:
            return n.normalized
    return None


def test_region_code_and_main_part_are_joined_left_to_right():
    # EasyOCR returns the region box and the main part separately, in any order.
    results = [frag("H412GC", 60, 0.95), frag("01", 5, 0.80)]
    assert first_valid(results) == "01H412GC"
    assert assemble_plate_candidates(results)[0].text == "01H412GC"


def test_country_mark_is_dropped():
    results = [frag("01", 0), frag("A777AA", 40), frag("UZ", 120)]
    assert first_valid(results) == "01A777AA"


def test_trailing_uz_glued_to_the_plate_is_dropped():
    assert first_valid([frag("01A777AAUZ", 0)]) == "01A777AA"


def test_whole_plate_in_one_fragment_still_works():
    assert first_valid([frag("01123ABC", 0)]) == "01123ABC"


def test_main_part_alone_is_not_completed_with_a_guessed_region():
    # Without the region code the plate must stay unread (consensus waits).
    assert first_valid([frag("H412GC", 0)]) is None


def test_noise_fragment_falls_back_to_the_valid_sub_run():
    results = [frag("W", 0, 0.3), frag("01", 20), frag("H412GC", 50)]
    assert first_valid(results) == "01H412GC"


def test_confidence_is_the_mean_of_the_joined_fragments():
    cands = assemble_plate_candidates([frag("01", 0, 0.6), frag("H412GC", 30, 1.0)])
    assert abs(cands[0].confidence - 0.8) < 1e-9


def test_empty():
    assert assemble_plate_candidates([]) == []
    assert assemble_plate_candidates([frag("UZ", 0)]) == []
