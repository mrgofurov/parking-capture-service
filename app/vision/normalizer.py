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

# 5. Plates without a region code (green): diplomatic "D 000000", their
#    technical staff "T 000000", consular "X 000000"; heads of missions
#    "CMD 0000"; UN "UN 0000". The prefix must be read as it is, the digits
#    may be corrected (letter look-alikes), at most MAX_CORRECTIONS of them.
REGEX_DIPLOMATIC = re.compile(r"^[DTX]\d{6}$")
REGEX_CMD = re.compile(r"^CMD\d{4}$")
REGEX_UN = re.compile(r"^UN\d{4}$")
# Their first two characters are not a region code.
NO_REGION_TYPES = ("DIPLOMATIC", "CMD", "UN")

# 6. Special plates with a region: green "01 M 000000" (foreign staff of
#    international organisations), yellow "01 H 000000" (foreigners living
#    here). Letter fixed, digits corrected like the standard plates.
SPECIAL_LETTERS = "MH"

# 7. Two-row plates (motorcycles, trailers): the plate reader reads each row
#    on its own and passes "<top>/<bottom>" (plate_read.read_plate). Top row:
#    the number and the region code in its box on the right; bottom row: the
#    series letters. Written as region + number + letters ("01123AA").
TWO_ROW_SEPARATOR = "/"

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

# Foreign plates (tourists, cars from neighbouring countries) are accepted too.
# Their formats differ per country, so they are taken exactly as read (no
# letter/digit swapping) and only when the text cannot be a misread Uzbek
# plate. FOREIGN_PLATES=false limits the service to Uzbek plates again.
FOREIGN_PLATES = os.environ.get("FOREIGN_PLATES", "true").strip().lower() not in ("0", "false", "no", "off")
# Shorter reads are mostly fragments of a plate ("MF456", "A123B").
FOREIGN_MIN_LEN = 6
FOREIGN_MAX_LEN = 10
# Country marks printed on foreign plates that OCR may glue to the number
# ("123ABC02KZ", "A123BC77RUS"). Longest first.
FOREIGN_COUNTRY_MARKS = ("RUS", "AFG", "KZ", "KG", "TJ", "TM", "RU", "AZ", "AM", "GE", "BY", "UA", "TR")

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
    Normalize and validate plate text. Uzbek plates get position-aware OCR
    correction, and one whose region code is not a known one is invalid.
    Anything else that reads like a plate and cannot be a misread Uzbek plate
    is a FOREIGN plate, kept as read (FOREIGN_PLATES=false turns this off).
    """
    if raw_text and TWO_ROW_SEPARATOR in raw_text:
        res = _normalize_two_row(raw_text)
        if res.is_valid and ALLOWED_REGIONS is not None and res.normalized[:2] not in ALLOWED_REGIONS:
            return _invalid(raw_text, res.normalized)
        return res
    cleaned = clean_plate_text(raw_text)
    fixed = _normalize_fixed(raw_text, cleaned)
    if fixed is not None:
        return fixed
    res = _normalize_uz(raw_text, cleaned)
    if res.is_valid:
        if ALLOWED_REGIONS is not None and res.normalized[:2] not in ALLOWED_REGIONS:
            # An Uzbek-format read with a wrong region is a misread, not a
            # foreign plate: consensus waits for a better frame.
            return NormalizationResult(
                original=raw_text,
                normalized=res.normalized,
                is_valid=False,
                plate_type="INVALID",
                score_bonus=0.0,
            )
        return res
    if FOREIGN_PLATES:
        foreign = _normalize_foreign(raw_text, cleaned)
        if foreign is not None:
            return foreign
    return res


# A main part of an Uzbek plate (individual "A 123 BC" / legal "123 ABC"),
# allowing the letter/digit confusions OCR makes ("8" for "B", "O" for "0").
_UZ_MAIN_SHAPES = ("LDDDLL", "DDDLLL")
_LETTERISH = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | set(DIGIT_TO_LETTER)
_DIGITISH = set("0123456789") | set(LETTER_TO_DIGIT)
# Region + Uzbek main part anywhere in the text: fragments joined with noise
# ("01A123BCXY") must fall back to the clean "01A123BC" candidate.
_UZ_PLATE_INSIDE = re.compile(r"\d{2}[A-Z]\d{3}[A-Z]{2}|\d{5}[A-Z]{3}")
# Special plate whose region was missed or garbled ("M022836", "X1M022836").
_UZ_SPECIAL_PARTIAL = re.compile(r"^[A-Z0-9]{0,3}[A-Z]{1,2}\d{6}$")
# Plate cut on the right, last letters missing ("01A123B", "01123AB").
_UZ_TRUNCATED = re.compile(r"^\d{1,2}[A-Z]\d{3}[A-Z]?$|^\d{4,5}[A-Z]{1,2}$")


def _fits_shape(text: str, shape: str) -> bool:
    return len(text) == len(shape) and all(
        (c in _LETTERISH) if s == "L" else (c in _DIGITISH) for c, s in zip(text, shape)
    )


def _looks_like_uzbek(text: str) -> bool:
    """True when the text is most likely a misread Uzbek plate: its region
    missing or garbled ("B456CD", "1B456CD", "0XL032DB"), too many characters
    off to correct ("01AB2CDE"), or a plate with noise around it. Such a read
    must never pass as a foreign plate — it would book a made-up number."""
    if _UZ_PLATE_INSIDE.search(text) or _UZ_SPECIAL_PARTIAL.match(text) or _UZ_TRUNCATED.match(text):
        return True
    if 6 <= len(text) <= 9 and any(_fits_shape(text[-6:], s) for s in _UZ_MAIN_SHAPES):
        return True
    # 8 characters starting with a known region and a letter: Uzbek layout
    return len(text) == 8 and text[:2] in KNOWN_REGIONS and text[2].isalpha()


def _normalize_foreign(raw_text: str, cleaned: str) -> Optional[NormalizationResult]:
    """A non-Uzbek plate, exactly as read (country mark dropped), or None."""
    text = cleaned
    if len(text) > 8:
        for mark in FOREIGN_COUNTRY_MARKS:
            if text.endswith(mark) and len(text) - len(mark) >= 6:
                text = text[: -len(mark)]
                break
            if text.startswith(mark) and len(text) - len(mark) >= 6:
                text = text[len(mark):]
                break
    if not (FOREIGN_MIN_LEN <= len(text) <= FOREIGN_MAX_LEN):
        return None
    digits = sum(c.isdigit() for c in text)
    letters = sum(c.isalpha() for c in text)
    # Nearly every plate mixes both; pure words or numbers are other text.
    if digits < 2 or letters < 1:
        return None
    if _looks_like_uzbek(cleaned) or _looks_like_uzbek(text):
        return None
    return NormalizationResult(
        original=raw_text,
        normalized=text,
        is_valid=True,
        plate_type="FOREIGN",
        score_bonus=0.0,
    )


def _digits(text: str) -> Optional[str]:
    """text with letter look-alikes turned into digits, or None if that is
    not all digits or needed more than MAX_CORRECTIONS swaps."""
    out = "".join(force_digit(c) for c in text)
    if not out.isdigit() or sum(1 for a, b in zip(text, out) if a != b) > MAX_CORRECTIONS:
        return None
    return out


def _valid(raw_text: str, normalized: str, plate_type: str, bonus: float = 0.10) -> NormalizationResult:
    return NormalizationResult(original=raw_text, normalized=normalized, is_valid=True,
                               plate_type=plate_type, score_bonus=bonus)


def _invalid(raw_text: str, cleaned: str) -> NormalizationResult:
    return NormalizationResult(original=raw_text, normalized=cleaned, is_valid=False, plate_type="INVALID")


def _normalize_fixed(raw_text: str, cleaned: str) -> Optional[NormalizationResult]:
    """Plates without a region code (D/T/X 000000, CMD 0000, UN 0000), or
    None. The prefix is taken only as read: a "0" there is not a "D" (a
    7-digit read is a fragment of something else)."""
    for prefix_len, digits_len, plate_type in ((1, 6, "DIPLOMATIC"), (3, 4, "CMD"), (2, 4, "UN")):
        if len(cleaned) != prefix_len + digits_len:
            continue
        prefix, rest = cleaned[:prefix_len], cleaned[prefix_len:]
        ok = {"DIPLOMATIC": prefix in "DTX" and prefix.isalpha(), "CMD": prefix == "CMD", "UN": prefix == "UN"}[plate_type]
        if not ok:
            continue
        digits = _digits(rest)
        if digits is not None:
            return _valid(raw_text, prefix + digits, plate_type, 0.15 if digits == rest else 0.05)
    return None


def _normalize_two_row(raw_text: str) -> NormalizationResult:
    """A two-row plate read as "<top>/<bottom>": top = number + region code
    (in its box on the right; on the left also accepted), bottom = letters."""
    top_raw, _, bottom_raw = raw_text.partition(TWO_ROW_SEPARATOR)
    top, bottom = clean_plate_text(top_raw), clean_plate_text(bottom_raw)
    letters = "".join(force_letter(c) for c in bottom)
    if not (2 <= len(letters) <= 3 and letters.isalpha() and 5 <= len(top) <= 6):
        return _invalid(raw_text, top + bottom)
    if sum(1 for a, b in zip(bottom, letters) if a != b) > 1:
        return _invalid(raw_text, top + bottom)
    for region_raw, number_raw in ((top[-2:], top[:-2]), (top[:2], top[2:])):
        region = _region_digits(region_raw[0], region_raw[1])
        number = _digits(number_raw)
        if region in KNOWN_REGIONS and number is not None and 3 <= len(number) <= 4:
            return _valid(raw_text, region + number + letters, "TWO_ROW", 0.05)
    return _invalid(raw_text, top + bottom)


def _normalize_uz(raw_text: str, cleaned: str) -> NormalizationResult:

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

    # 4a. Green M / yellow H plates with letter look-alikes in the digits
    #     ("01M0Z5845", "O1H012245"): region + M/H + 6 digits. At most one
    #     swap, and never for a private M/H plate with a trailing artefact
    #     ("75M592BS3" is 75M592BS + the flag, not 75M592853).
    if (len(chars) == 9 and chars[2] in SPECIAL_LETTERS and sum(c.isdigit() for c in cleaned[3:]) >= 5
            and not _fits_shape(cleaned[2:8], "LDDDLL")):
        region = _region_digits(chars[0], chars[1])
        digits = _digits(cleaned[3:])
        if region in KNOWN_REGIONS and digits is not None and _changes(cleaned, region + chars[2] + digits) <= MAX_CORRECTIONS:
            return _valid(raw_text, region + chars[2] + digits, "SPECIAL", 0.10)

    # 4b. Special plates, exactly as read (green "01M022836" etc.)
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
