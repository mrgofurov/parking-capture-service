"""Exit lane: a car the backend let out that still stands at the barrier.

On 2026-12-09 the backend opened the exit barrier for a car while the arm was
still up for the car in front of it. The pulse did nothing, the arm came down
behind the first car, and the second car stood at a closed barrier. Nothing
read it again: a track is sent once, and the same plate is held back for
EVENT_COOLDOWN_SECONDS (sliding while it is in view).

So after a read the backend answered with "barrier opened", the car is
followed by position (IoU, like the lane-clear check: at night the tracker
gives a car new ids). If it stays in the same place for STUCK_RESEND_SECONDS,
it is sent again with resend=true and the backend opens the barrier again.
A car driving out moves and leaves the frame, so it is never resent.

At most STUCK_RESEND_MAX resends per car: a parked car in view that was let
out by mistake must not keep opening the barrier.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]


def _iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class _Car:
    def __init__(self, plate: str, box: Box, now: float):
        self.plate = plate          # the session's plate: what is sent again
        self.box = box              # where the car is now
        self.still_box = box        # where it has stood since still_since
        self.still_since = now
        self.last_seen = now
        self.resends = 0


class StuckExitWatcher:
    """Runs in the AI thread only (the pipeline hands adds/stops over)."""

    def __init__(self, resend_s: float = 15.0, max_resends: int = 3, follow_iou: float = 0.3,
                 still_iou: float = 0.7, lost_s: float = 2.0):
        self.resend_s = resend_s
        self.max_resends = max_resends
        self.follow_iou = follow_iou
        self.still_iou = still_iou
        self.lost_s = lost_s
        self._cars: Dict[str, _Car] = {}

    def add(self, plate: str, box: Box, now: float) -> None:
        """The barrier was opened for this car; box: where it was when read.
        A car already followed keeps its resend count."""
        car = self._cars.get(plate)
        if car is None:
            self._cars[plate] = _Car(plate, box, now)
        else:
            car.box, car.still_box, car.still_since, car.last_seen = box, box, now, now

    def stop(self, plate: str) -> None:
        self._cars.pop(plate, None)

    def following(self, plate: str) -> bool:
        return plate in self._cars

    def update(self, boxes: Sequence[Box], now: float,
               in_lane: Optional[Callable[[Box], bool]] = None) -> List[str]:
        """Vehicle boxes of this frame; returns the plates to send again."""
        out: List[str] = []
        if self.resend_s <= 0 or self.max_resends <= 0:
            self._cars.clear()
            return out
        for plate, car in list(self._cars.items()):
            best, best_iou = None, 0.0
            for b in boxes:
                v = _iou(car.box, b)
                if v > best_iou:
                    best, best_iou = b, v
            if best is None or best_iou < self.follow_iou:
                if now - car.last_seen > self.lost_s:
                    del self._cars[plate]  # gone: it drove out
                continue
            car.box, car.last_seen = best, now
            if _iou(car.still_box, best) < self.still_iou:
                car.still_box, car.still_since = best, now  # moving
                continue
            if now - car.still_since < self.resend_s:
                continue
            if in_lane is not None and not in_lane(best):
                continue
            out.append(plate)
            car.resends += 1
            car.still_since = now
            if car.resends >= self.max_resends:
                del self._cars[plate]
        return out
