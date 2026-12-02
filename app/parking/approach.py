"""Tell a car coming into the lane from one passing by on the road.

The entry camera at a branch looks across the road: cars that only drive
past are in view, and their plates can be read (from 15 px plate height, the
same size at which entering cars are read). Their plate alone must never
open the entry barrier.

A car is let through (its confirmed plate sent to the backend) when either

  * its plate is already big — at least `near_plate_px` tall: the car is in
    the lane, at the barrier (or was standing there when the service
    started); or
  * it is coming closer: its box got at least `min_growth` taller since the
    track began, and over the last `window_s` seconds it moved sideways by
    less than `max_lateral` of its own width.

A car driving along the road keeps about the same height and moves sideways
fast, so it is held. An entering car is let through a moment later than
before, once it has come closer; the consensus result stays confirmed and is
re-checked every frame, so nothing is lost.

Box heights are used (not widths): a car entering the frame from the side is
cut by the frame edge in width only.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

Box = Tuple[float, float, float, float]

HELD_PASSING = "yo'ldan o'tib ketayotgan mashina"
HELD_NOT_APPROACHING = "mashina yaqinlashmayapti"


@dataclass
class _Track:
    first_h: float
    first_t: float
    history: Deque[Tuple[float, float, float, float]] = field(default_factory=deque)  # (t, cx, h, w)


class ApproachGuard:
    def __init__(self, enabled: bool = True, near_plate_px: float = 28.0, min_growth: float = 0.25,
                 max_lateral: float = 0.5, window_s: float = 1.0, keep_s: float = 10.0):
        self.enabled = enabled
        self.near_plate_px = near_plate_px
        self.min_growth = min_growth
        self.max_lateral = max_lateral
        self.window_s = window_s
        self.keep_s = keep_s
        self._tracks: Dict[str, _Track] = {}

    def update(self, track_id: str, box: Box, now: float) -> None:
        """Record where the vehicle is in this frame."""
        x1, y1, x2, y2 = box
        h, w, cx = float(y2 - y1), float(x2 - x1), (x1 + x2) / 2.0
        tr = self._tracks.get(track_id)
        if tr is None:
            tr = self._tracks[track_id] = _Track(first_h=max(1.0, h), first_t=now)
        tr.history.append((now, cx, h, w))
        while tr.history and now - tr.history[0][0] > self.keep_s:
            tr.history.popleft()

    def forget(self, track_id: str) -> None:
        self._tracks.pop(track_id, None)

    def retain(self, track_ids) -> None:
        """Drop tracks no longer in view."""
        keep = set(track_ids)
        for tid in [t for t in self._tracks if t not in keep]:
            del self._tracks[tid]

    def check(self, track_id: str, plate_h: float, now: float) -> Tuple[bool, Optional[str]]:
        """(allowed, reason it is held)."""
        if not self.enabled:
            return True, None
        if plate_h >= self.near_plate_px:
            return True, None
        tr = self._tracks.get(track_id)
        if tr is None or not tr.history:
            return False, HELD_NOT_APPROACHING
        _, cx_now, h_now, _ = tr.history[-1]
        recent = [p for p in tr.history if now - p[0] <= self.window_s]
        if len(recent) >= 2:
            widths = [p[3] for p in recent]
            lateral = abs(recent[-1][1] - recent[0][1]) / max(1.0, sum(widths) / len(widths))
            if lateral > self.max_lateral:
                return False, HELD_PASSING
        if h_now / tr.first_h - 1.0 >= self.min_growth:
            return True, None
        return False, HELD_NOT_APPROACHING
