import pytest
from app.vision.normalizer import (
    clean_plate_text,
    force_digit,
    force_letter,
    normalize_plate,
)


def test_clean_plate_text():
    assert clean_plate_text(" 01 a 123 bc ") == "01A123BC"
    assert clean_plate_text("01-A-123-BC") == "01A123BC"
    assert clean_plate_text("01.123.ABC") == "01123ABC"
    assert clean_plate_text("") == ""


def test_individual_plate_direct_match():
    res = normalize_plate("01A123BC")
    assert res.is_valid is True
    assert res.normalized == "01A123BC"
    assert res.plate_type == "INDIVIDUAL"
    assert res.score_bonus > 0


def test_legal_plate_direct_match():
    res = normalize_plate("01123ABC")
    assert res.is_valid is True
    assert res.normalized == "01123ABC"
    assert res.plate_type == "LEGAL"
    assert res.score_bonus > 0


def test_positional_character_confusion_correction():
    # 'O' instead of '0' in region code (index 0), '0' instead of 'O' in letter (index 2)
    # OCR reads: "O1O123BC" -> Should become "01O123BC"
    res1 = normalize_plate("O1O123BC")
    assert res1.is_valid is True
    assert res1.normalized == "01O123BC"
    assert res1.plate_type == "INDIVIDUAL"

    # 'B' instead of '8' in digits, '8' instead of 'B' in letter
    # OCR reads: "01A12B8C" -> Should correct 'B' at index 5 to '8', and '8' at index 6 to 'B'
    res2 = normalize_plate("01A12B8C")
    assert res2.is_valid is True
    assert res2.normalized == "01A128BC"

    # 'I' instead of '1' in region code
    res3 = normalize_plate("I0A777AA")
    assert res3.is_valid is True
    assert res3.normalized == "10A777AA"

    # 'S' instead of '5' in digits
    res4 = normalize_plate("01A1S3BC")
    assert res4.is_valid is True
    assert res4.normalized == "01A153BC"

    # 'Z' instead of '2' in digits
    res5 = normalize_plate("01A1Z3BC")
    assert res5.is_valid is True
    assert res5.normalized == "01A123BC"


def test_invalid_plates_filtered():
    invalid_cases = [
        "ABC",
        "123",
        "HELLO",
        "XXXXXX",
        "1234567890123",
        "",
        "PARKING",
    ]
    for case in invalid_cases:
        res = normalize_plate(case)
        assert res.is_valid is False, f"Expected {case} to be invalid"
        assert res.plate_type == "INVALID"


def test_partial_read_without_region_is_not_guessed():
    # "B456CD" could be 30B456CD as well as 01B456CD — never invent the region.
    from app.vision.normalizer import normalize_plate
    for raw in ("B456CD", "1B456CD", "A123BC"):
        assert normalize_plate(raw).is_valid is False, raw
    assert normalize_plate("01B456CD").is_valid is True


def test_region_letter_prefers_known_region():
    # PaddleOCR sometimes reads the boxed "0" as "G": that is 01, not 61.
    assert normalize_plate("G1H412GC").normalized == "01H412GC"
    assert normalize_plate("O1LO32DB").normalized == "01L032DB"


def test_special_green_plate_is_kept_as_read():
    res = normalize_plate("01M022836")
    assert res.is_valid and res.normalized == "01M022836" and res.plate_type == "SPECIAL"


def test_partial_reads_are_not_plates():
    # letter of "01M022836" missed / region missed: must not open a barrier
    for text in ("01022836", "1022836", "L032DB", "DLDZ21B"):
        assert normalize_plate(text).is_valid is False, text


def test_too_many_swaps_is_not_a_plate():
    # four letters/digits would have to change to fit a format
    assert normalize_plate("01AB2CDE").is_valid is False


def test_unknown_region_is_not_a_plate():
    # live read of 01L032DB with the boxed "0" seen as "5"
    assert normalize_plate("51L032DB").is_valid is False
    assert normalize_plate("01L032DB").is_valid is True
    assert normalize_plate("95A123BC").is_valid is True


def test_foreign_plates_are_kept_as_read():
    cases = {
        "A123BC77": "A123BC77",      # Russia
        "A123BC777": "A123BC777",    # Russia, 3-digit region
        "A123BC77RUS": "A123BC77",   # country mark glued on
        "123ABC02": "123ABC02",      # Kazakhstan
        "KZ123ABC02": "123ABC02",
        "1234AB01": "1234AB01",      # Tajikistan
        "AG1234": "AG1234",          # Turkmenistan
        "10AB123": "10AB123",        # Azerbaijan
        "34ABC123": "34ABC123",      # Turkey
    }
    for raw, expected in cases.items():
        res = normalize_plate(raw)
        assert res.is_valid is True, raw
        assert res.plate_type == "FOREIGN", raw
        assert res.normalized == expected, raw
        assert res.score_bonus == 0.0


def test_misread_uzbek_plate_is_not_foreign():
    # region missed or garbled, too many swaps, noise around a plate, a
    # special plate without its region: all reads of Uzbek plates
    for raw in ("B456CD", "1B456CD", "0XL032DB", "51L032DB", "55A123BC",
                "01AB2CDE", "01A123BCXY", "M022836", "X1M022836", "O1A1Z3BCQ",
                "01A123B", "1A123B", "01123AB", "A123B"):
        assert normalize_plate(raw).is_valid is False, raw


def test_foreign_needs_letters_and_digits():
    for raw in ("1234567", "PARKING", "AB1", "MF456", "12345678901"):
        assert normalize_plate(raw).is_valid is False, raw


def test_foreign_plates_can_be_switched_off(monkeypatch):
    from app.vision import normalizer
    monkeypatch.setattr(normalizer, "FOREIGN_PLATES", False)
    assert normalize_plate("A123BC77").is_valid is False
    assert normalize_plate("01A123BC").is_valid is True
