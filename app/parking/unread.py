"""Cars the camera saw but whose plate was never confirmed: one capture per
car for the admin's camera captures page (user request 2026-12-10).

Runs in the AI thread. For each track it keeps the OCR texts seen, the frame
with the largest plate box and why the plate was held back, if it was. When
the track has been gone for `gone_s` and its plate was never sent, it is
reported once — if it was read at least `min_reads` times (a car far away
read once is noise) and stood in the lane zone (when one is drawn).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Box = Tuple[float, float, float, float]


@dataclass
class UnreadCar:
    track_id: str
    reads: Counter = field(default_factory=Counter)
    image: Optional[np.ndarray] = None        # the frame, scaled down
    plate_image: Optional[np.ndarray] = None  # the plate crop
    plate_area: float = 0.0
    reason: str = ""
    in_zone: bool = False
    sent: bool = False
    first_seen: float = 0.0
    last_seen: float = 0.0


def plate_like(text: str) -> bool:
    """An OCR text that can be (part of) a plate: at least 5 characters,
    2 digits and a letter. On the first evening in production the unread
    captures were signs and stickers — "SHLAKBOM1", "HOT", "COT", "15050/15951"
    — about one a minute."""
    t = "".join(c for c in text if c.isalnum())
    return len(t) >= 5 and sum(c.isdigit() for c in t) >= 2 and any(c.isalpha() for c in t)


class UnreadTracker:
    def __init__(self, min_reads: int = 2, gone_s: float = 2.0, max_texts: int = 10):
        self.min_reads = min_reads
        self.gone_s = gone_s
        self.max_texts = max_texts
        self._cars: Dict[str, UnreadCar] = {}

    def _car(self, track_id: str, now: float) -> UnreadCar:
        car = self._cars.get(track_id)
        if car is None:
            car = self._cars[track_id] = UnreadCar(track_id, first_seen=now)
        car.last_seen = now
        return car

    def seen(self, track_id: str, in_zone: bool, now: float) -> None:
        car = self._car(track_id, now)
        car.in_zone = car.in_zone or in_zone

    def read(self, track_id: str, text: str, plate_box: Box, now: float,
             images: Callable[[], Tuple[np.ndarray, np.ndarray]]) -> None:
        """An OCR text on the car's plate in this frame. `images` makes the
        (scaled-down frame, plate crop) pair; called only when this frame
        shows the plate larger than any before, so a full-size frame is
        never kept per car."""
        car = self._car(track_id, now)
        if not plate_like(text):
            return
        if text in car.reads or len(car.reads) < self.max_texts:
            car.reads[text] += 1
        area = max(0.0, (plate_box[2] - plate_box[0]) * (plate_box[3] - plate_box[1]))
        if area > car.plate_area:
            car.image, car.plate_image = images()
            car.plate_area = area

    def held(self, track_id: str, reason: str) -> None:
        car = self._cars.get(track_id)
        if car is not None and reason:
            car.reason = reason

    def sent(self, track_id: str) -> None:
        car = self._cars.get(track_id)
        if car is not None:
            car.sent = True

    def sweep(self, current_ids: Sequence[str], now: float, zone_drawn: bool) -> List[UnreadCar]:
        """Cars gone for gone_s: the ones to report (each once)."""
        live = set(current_ids)
        out: List[UnreadCar] = []
        for tid, car in list(self._cars.items()):
            if tid in live or now - car.last_seen < self.gone_s:
                continue
            del self._cars[tid]
            if car.sent or car.image is None or sum(car.reads.values()) < self.min_reads:
                continue
            if zone_drawn and not car.in_zone:
                continue
            out.append(car)
        return out
