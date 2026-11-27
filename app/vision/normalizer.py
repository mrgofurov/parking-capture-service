import os
import re
from dataclasses import dataclass
from typing import Optional


# Regex for Uzbekistan License Plates
# 1. Standard Individual: 2 digits (01-95) + 1 letter (A-Z) + 3 digits + 2 letters (A-Z) -> 01A123BC (8 chars)
REGEX_INDIVIDUAL = re.compile(r"^(\d{2})([A-Z])(\d{3})([A-Z]{2})$")

# 2. Legal Entity: 2 digits (01-95) + 3 digits + 3 letters (A-Z) -> 01123ABC (8 chars)
REGEX_LEGAL = re.compile(r"^(\d{2})(\d{3})([A-Z]{3})$")

# 3. General Fallback: 2 digits + 5-6 alphanumeric characters (7-8 chars)
REGEX_GENERAL = re.compile(r"^(\d{2})[A-Z0-9]{5,6}$")

# 4. Special plates (e.g. green "01 M 022836"): region + 1-2 letters + 4-6
#    digits. Accepted only as read, never produced by character swapping.
REGEX_SPECIAL = re.compile(r"^(\d{2})([A-Z]{1,2})(\d{4,6})$")

# Region codes of Uzbek plates. Used only to choose between the digits an
# OCR letter can stand for in the region box (a "G" there is a "0" far more
# often than a "6": "G1H412GC" -> 01H412GC, not 61H412GC).
KNOWN_REGIONS = {"01", "10", "20", "25", "30", "40", "50", "60", "70", "75", "80", "85", "90", "95"}
# A read whose region is not one of these ("51L032DB" from 01L032DB) is not
# a plate: consensus waits for a frame where the region was read right.
# PLATE_REGIONS="01,10,..." overrides the list; "*" accepts any two digits.
_env_regions = os.environ.get("PLATE_REGIONS", "").strip()
ALLOWED_REGIONS = None if _env_regions == "*" else (
    {r.strip() for r in _env_regions.split(",") if r.strip()} if _env_regions else KNOWN_REGIONS
)
REGION_LETTER_OPTIONS = {
    "O": "0", "Q": "0", "D": "0", "U": "0", "C": "0",
    "G": "06", "B": "80", "I": "1", "L": "1", "J": "1", "T": "1",
    "Z": "2", "S": "5", "A": "4",
}

# At most this many characters may be swapped (letter <-> digit) to fit a
# plate format; more than that means the OCR read something else, and a
# made-up plate (e.g. "10Z283GI" from a green special plate) is worse than
# no read: consensus waits for a better frame.
MAX_CORRECTIONS = 2


@dataclass
class NormalizationResult:
    original: str
    normalized: str
    is_valid: bool
    plate_type: str  # "INDIVIDUAL", "LEGAL", "GENERAL", "INVALID"
    score_bonus: float = 0.0


# Confusions mapping
LETTER_TO_DIGIT = {
    "O": "0", "Q": "0", "D": "0",
    "I": "1", "L": "1", "J": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "G": "6",
}

DIGIT_TO_LETTER = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "8": "B",
    "6": "G",
}


def force_digit(char: str) -> str:
    """Convert commonly confused letters to digits if position requires a digit."""
    return LETTER_TO_DIGIT.get(char, char)


def force_letter(char: str) -> str:
    """Convert commonly confused digits to letters if position requires a letter."""
    return DIGIT_TO_LETTER.get(char, char)


def _region_digits(a: str, b: str) -> str:
    """Region code from two OCR characters, preferring a known region."""
    opts_a = a if a.isdigit() else REGION_LETTER_OPTIONS.get(a, force_digit(a))
    opts_b = b if b.isdigit() else REGION_LETTER_OPTIONS.get(b, force_digit(b))
    for x in opts_a:
        for y in opts_b:
            if x + y in KNOWN_REGIONS:
                return x + y
    return opts_a[0] + opts_b[0]


def _changes(a: str, b: str) -> int:
    """Swapped characters outside the region code. A region fixed to a known
    code (O1 -> 01) is cheap and very common; the rest is not."""
    skip = 2 if b[:2] in KNOWN_REGIONS else 0
    return sum(1 for x, y in zip(a[skip:], b[skip:]) if x != y)


def clean_plate_text(raw: str) -> str:
    """Remove spaces, hyphens, dots and special characters, and convert to uppercase."""
    if not raw:
        return ""
    upper = raw.upper().strip()
    return "".join(c for c in upper if c.isalnum())


def normalize_plate(raw_text: str) -> NormalizationResult:
    """
    Normalize and validate Uzbekistan license plate text with position-aware
    OCR correction. A plate whose region code is not a known one is invalid.
    """
    res = _normalize(raw_text)
    if res.is_valid and ALLOWED_REGIONS is not None and res.normalized[:2] not in ALLOWED_REGIONS:
        return NormalizationResult(
            original=raw_text,
            normalized=res.normalized,
            is_valid=False,
            plate_type="INVALID",
            score_bonus=0.0,
        )
    return res


def _normalize(raw_text: str) -> NormalizationResult:
    cleaned = clean_plate_text(raw_text)

    # A read without its region code (e.g. "B456CD" or "1B456CD") is NOT
    # completed with a guessed "01": a car from region 30 would then be
    # booked as 01B456CD — a different car. Partial reads stay invalid so
    # consensus waits for a frame where the whole plate was read.
    if len(cleaned) == 7 and cleaned[0].isdigit() and cleaned[1].isalpha() and cleaned[2:5].isdigit() and cleaned[5:7].isalpha():
        return NormalizationResult(
            original=raw_text,
            normalized=cleaned,
            is_valid=False,
            plate_type="INVALID",
            score_bonus=0.0,
        )

    if len(cleaned) < 7 or len(cleaned) > 10:
        return NormalizationResult(
            original=raw_text,
            normalized=cleaned,
            is_valid=False,
            plate_type="INVALID",
            score_bonus=0.0,
        )

    # 1. Check direct match for Standard Individual Plate (01A123BC)
    if REGEX_INDIVIDUAL.match(cleaned):
        return NormalizationResult(
            original=raw_text,
            normalized=cleaned,
            is_valid=True,
            plate_type="INDIVIDUAL",
            score_bonus=0.15,
        )

    # 2. Check direct match for Legal Entity Plate (01123ABC)
    if REGEX_LEGAL.match(cleaned):
        return NormalizationResult(
            original=raw_text,
            normalized=cleaned,
            is_valid=True,
            plate_type="LEGAL",
            score_bonus=0.15,
        )

    chars = list(cleaned)

    # 3. Positional ambiguity correction for 8-character plates
    if len(chars) == 8:
        # Candidate A: Try Individual format (01 A 123 BC)
        # indices 0,1 -> digit; index 2 -> letter; indices 3,4,5 -> digit; indices 6,7 -> letter
        region = _region_digits(chars[0], chars[1])
        indiv = [
            region[0],
            region[1],
            force_letter(chars[2]),
            force_digit(chars[3]),
            force_digit(chars[4]),
            force_digit(chars[5]),
            force_letter(chars[6]),
            force_letter(chars[7]),
        ]
        candidate_indiv = "".join(indiv)
        if REGEX_INDIVIDUAL.match(candidate_indiv) and _changes(cleaned, candidate_indiv) <= MAX_CORRECTIONS:
            return NormalizationResult(
                original=raw_text,
                normalized=candidate_indiv,
                is_valid=True,
                plate_type="INDIVIDUAL",
                score_bonus=0.10,
            )

        # Candidate B: Try Legal format (01 123 ABC)
        # indices 0,1 -> digit; indices 2,3,4 -> digit; indices 5,6,7 -> letter
        legal = [
            region[0],
            region[1],
            force_digit(chars[2]),
            force_digit(chars[3]),
            force_digit(chars[4]),
            force_letter(chars[5]),
            force_letter(chars[6]),
            force_letter(chars[7]),
        ]
        candidate_legal = "".join(legal)
        if REGEX_LEGAL.match(candidate_legal) and _changes(cleaned, candidate_legal) <= MAX_CORRECTIONS:
            return NormalizationResult(
                original=raw_text,
                normalized=candidate_legal,
                is_valid=True,
                plate_type="LEGAL",
                score_bonus=0.10,
            )

    # 4. Special plates, exactly as read (green "01M022836" etc.)
    if REGEX_SPECIAL.match(cleaned):
        return NormalizationResult(
            original=raw_text,
            normalized=cleaned,
            is_valid=True,
            plate_type="SPECIAL",
            score_bonus=0.05,
        )

    # 5. "2 digits + 5-6 characters" is no longer accepted on its own: it
    #    also matches partial reads ("1022836", "01022836" from a plate whose
    #    letter was missed) and would open the barrier for a made-up plate.

    # 6. Invalid / Non-plate text (e.g. "ABC", "123", "HELLO", "XXXXXX")
    return NormalizationResult(
        original=raw_text,
        normalized=cleaned,
        is_valid=False,
        plate_type="INVALID",
        score_bonus=0.0,
    )
