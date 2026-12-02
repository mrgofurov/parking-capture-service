"""Recover the region code ("01") an OCR read of an Uzbek plate dropped.

The region digits sit in their own small box on the left of the plate, about
half the height of the main characters. The recognizer often reads the main
part cleanly and drops the region, or keeps only its last digit:
`1L032DB`, `L032DB`, `1G918PB`. Such a read is invalid (a region is never
guessed), so a car whose every frame comes out like this is never booked.

`recover_region` reads the region box on its own: it finds where the main
part starts in the recognizer's per-step output, crops what is left of it,
tightened to the middle of the plate height and scaled up, and OCRs that in
three slightly different crops. The region is accepted only when

  * the read is exactly [what was read of the region] + main part + at most
    2 trailing characters (flag, bolt), the main part in a standard Uzbek
    shape with no character changed;
  * what was read in front of the main part is empty or a single digit, and
    the recovered region ends with that digit (`1L032DB` -> `01`, never `10`);
  * the crops agree on one known region: two of three when a digit was read,
    all three when nothing was (a bolt on the "0" of "01" reads "10" in some
    crops — the leading-digit check rejects that plate, `AU841CA`);
  * the result is a valid INDIVIDUAL / LEGAL plate.

Its confidence is the lower of the main read's and the region crops'. It
still has to pass multi-frame consensus like any other read.

Only plates at least plate_read.REGION_MIN_PLATE_PX tall are tried.

Bench (scripts/bench_plates.py, PLATE_RECTIFY=dual, 2026-12-03): camera
frames 453 -> 454/456 exact, web photos 71 -> 74, hard set 81 -> 82; no new
wrong or invented read. Characters of the main part are never changed:
a decoder that "fixed" them from the per-character probabilities produced as
many wrong plates as right ones and was dropped.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.vision.normalizer import KNOWN_REGIONS, REGION_LETTER_OPTIONS

SYMBOLS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK = 0
OTHER = len(SYMBOLS) + 1
K = len(SYMBOLS) + 2
_IDX = {c: i + 1 for i, c in enumerate(SYMBOLS)}

# The recognizer's output step is 8 px of the 48 px high input line.
STEP_PX = 8
LINE_H = 48

# Main part of an Uzbek plate, as read (no letter/digit swapping), followed
# by at most 2 characters of flag / bolt.
_MAIN = re.compile(r"^(?P<pre>.*?)(?P<main>[A-Z]\d{3}[A-Z]{2}|\d{3}[A-Z]{3})(?P<post>[A-Z0-9]{0,2})$")

# Region-box crops: (top/bottom trim as a share of the line height, right
# edge offset from the main part's first step in px of the 48 px line).
REGION_CROPS = ((0.22, -6), (0.22, -2), (0.12, -6))


def reduce_probs(probs: np.ndarray, charset: Sequence[str]) -> np.ndarray:
    """(T, V) softmax over the model's whole charset -> (T, K): blank,
    digits, letters (lower case folded in), any other symbol."""
    probs = np.asarray(probs, dtype=np.float64)
    out = np.zeros((probs.shape[0], K))
    out[:, BLANK] = probs[:, 0]
    for vi, ch in enumerate(charset):
        if vi == 0 or len(ch) != 1:
            continue
        k = _IDX.get(ch.upper())
        if k is not None:
            out[:, k] += probs[:, vi]
    out[:, OTHER] = np.clip(1.0 - out[:, :OTHER].sum(axis=1), 0.0, 1.0)
    return out


def greedy_frames(q: np.ndarray) -> List[Tuple[str, float, int]]:
    """Best-path reading: (char, probability, first step) per character;
    "?" for a symbol that is not a digit or letter."""
    idx = q.argmax(axis=1)
    out, prev = [], None
    for t, k in enumerate(idx):
        if k != prev and k != BLANK:
            out.append(("?" if k == OTHER else SYMBOLS[k - 1], float(q[t, k]), t))
        prev = k
    return out


def region_from_text(text: str) -> Optional[str]:
    """A region code from the region box's read: exactly two characters
    (other symbols dropped), at most one of them a letter mapped like the
    normalizer does ("G1" -> "01"), and a known region; else None."""
    t = text.replace("?", "")
    if len(t) != 2 or (t[0].isalpha() and t[1].isalpha()):
        return None  # two letters ("AB" -> 40) is not a read of a region
    a = t[0] if t[0].isdigit() else REGION_LETTER_OPTIONS.get(t[0], "")
    b = t[1] if t[1].isdigit() else REGION_LETTER_OPTIONS.get(t[1], "")
    for x in a:
        for y in b:
            if x + y in KNOWN_REGIONS:
                return x + y
    return None


def region_box(line: np.ndarray, main_step: int, trim: float, dx: int) -> Optional[np.ndarray]:
    """What is left of the main part, middle of the height, as a 48 px line."""
    x = main_step * STEP_PX + dx
    if x < 10:
        return None
    h = line.shape[0]
    box = line[int(trim * h): h - int(trim * h), :x]
    if box.size == 0:
        return None
    box = cv2.copyMakeBorder(box, 0, 0, 8, 8, cv2.BORDER_REPLICATE)
    s = LINE_H / box.shape[0]
    return cv2.resize(box, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def split_read(text: str):
    """(prefix, main part, suffix) of a read, or None if it has no Uzbek main
    part at its end."""
    m = _MAIN.match(text)
    if not m:
        return None
    return m.group("pre"), m.group("main"), m.group("post")


def recover_region(ocr, crop: np.ndarray, text: str, confidence: float,
                   camera_id: str = "default") -> Optional[Tuple[str, float]]:
    """(plate, confidence) with the region read from its own box, or None.

    `text` / `confidence`: the recognizer's read of `crop` (alnum only).
    `ocr` must offer `to_line(crop)` and `line_probs(line)` (PaddleOCR
    recognizer); any other engine gets None.
    """
    parts = split_read(text)
    if parts is None:
        return None
    pre, main, _ = parts
    if not (pre == "" or (len(pre) == 1 and pre.isdigit())):
        return None
    line = ocr.to_line(crop)
    q = ocr.line_probs(line)
    if q is None:
        return None
    chars = [c for c in greedy_frames(q) if c[0] != "?"]
    # The per-step read must be the same text, so the steps line up with it.
    if "".join(c for c, _, _ in chars) != text:
        return None
    main_step = chars[len(pre)][2]

    regions, confs = [], []
    for trim, dx in REGION_CROPS:
        box = region_box(line, main_step, trim, dx)
        if box is None:
            regions.append(None)
            continue
        bq = ocr.line_probs(box)
        if bq is None:
            return None
        read = greedy_frames(bq)
        r = region_from_text("".join(c for c, _, _ in read))
        regions.append(r)
        if r is not None:
            confs.append(float(np.mean([p for c, p, _ in read if c != "?"])))
    found = [r for r in regions if r is not None]
    if not found or len(set(found)) != 1:
        return None  # no region, or crops disagree
    need = 2 if pre else len(REGION_CROPS)
    if len(found) < need:
        return None
    region = found[0]
    if pre and not region.endswith(pre):
        return None
    return region + main, min(confidence, float(np.mean(confs)))
