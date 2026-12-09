"""Lane zone and entry confirm line drawn in the admin panel.

Points come from the backend (GET /api/v1/anpr/capture-cameras, fields
lane_zone and confirm_line) as [x, y] fractions of the frame's width and
height, so they hold for any stream resolution.

Why: on 2026-12-08 the entry camera opened the barrier for a car passing on
the road, for its own OSD text and for cars that turned back at the barrier;
the exit camera read cars that had just come in and a car parked far behind
the exit.

* Zone: a plate is sent only while the car's ground point (the bottom-centre
  of its box) is inside the zone.
* Confirm line (entry): after the barrier opened for a new session, a car
  that clearly drives back away from the barrier instead of crossing the line
  is reported to the backend, which cancels that session.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]
Box = Tuple[float, float, float, float]


def parse_points(raw) -> List[Point]:
    """[[x, y], ...] from the backend; anything malformed is dropped whole."""
    pts: List[Point] = []
    if not isinstance(raw, (list, tuple)):
        return pts
    for p in raw:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            return []
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError):
            return []
        pts.append((x, y))
    return pts


def ground_point(box: Box, frame_w: int, frame_h: int) -> Point:
    """Bottom-centre of a vehicle box as a fraction of the frame."""
    x1, _, x2, y2 = box
    return ((x1 + x2) / 2.0 / max(1, frame_w), y2 / max(1, frame_h))


def point_in_polygon(p: Point, poly: Sequence[Point]) -> bool:
    """Ray casting; a polygon with fewer than 3 points contains everything."""
    if len(poly) < 3:
        return True
    x, y = p
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            xc = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < xc:
                inside = not inside
        j = i
    return inside


def signed_distance(p: Point, line: Sequence[Point]) -> float:
    """Distance of p from the (infinite) line through line[0], line[1], in
    frame fractions; the sign tells the side."""
    (ax, ay), (bx, by) = line[0], line[1]
    dx, dy = bx - ax, by - ay
    length = (dx * dx + dy * dy) ** 0.5
    if length == 0:
        return 0.0
    return ((p[0] - ax) * dy - (p[1] - ay) * dx) / length


# A ground point this far (fraction of the frame height) below the zone still
# counts: the car rolled a little past where the admin's zone ends.
ZONE_BELOW_TOLERANCE = 0.10
_ZONE_STEPS = 20


def touches_bottom(box: Box, frame_h: int) -> bool:
    """The box is cut off by the frame's bottom edge: the car's real ground
    point is lower than the box shows (a car right at the barrier)."""
    return box[3] >= frame_h - 3


def zone_contains(zone: Sequence[Point], box: Box, frame_w: int, frame_h: int) -> bool:
    """The car stands in the zone: its ground point is inside, or just below
    it. A car at the barrier must never be held for being too close: a box cut
    off by the bottom edge counts if the zone is anywhere above its ground
    point, any other box if the zone is within ZONE_BELOW_TOLERANCE above."""
    if len(zone) < 3:
        return True
    gx, gy = ground_point(box, frame_w, frame_h)
    if point_in_polygon((gx, gy), zone):
        return True
    reach = gy if touches_bottom(box, frame_h) else ZONE_BELOW_TOLERANCE
    top = min(p[1] for p in zone)
    for i in range(1, _ZONE_STEPS + 1):
        y = gy - reach * i / _ZONE_STEPS
        if y < top:
            break
        if point_in_polygon((gx, y), zone):
            return True
    return False


def _iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _edits(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        diag, row[0] = row[0], i
        for j in range(1, len(b) + 1):
            diag, row[j] = row[j], min(diag + (a[i - 1] != b[j - 1]), row[j] + 1, row[j - 1] + 1)
    return row[len(b)]


# At the start of a watch the car must be at least this far (fraction of the
# frame height) before the line: a car already at or past it is not watched.
START_MARGIN = 0.02


def approach_side(line_px, frame_w: int) -> float:
    """+1/-1: the side of the line cars come from. The entry camera faces the
    incoming cars, so they come from the top of the frame (far away) down
    towards the barrier; 0 if the line runs through the top-centre."""
    d = signed_distance((frame_w / 2.0, 0.0), line_px)
    return 0.0 if d == 0 else (1.0 if d > 0 else -1.0)


class _Watch:
    def __init__(self, plate: str, box: Box, line_px, side: float, frame_h: int, now: float):
        self.plate = plate
        self.session_code: Optional[str] = None
        self.started = now
        self.line_px = line_px
        self.frame_h = max(1, frame_h)
        self.side = side
        self.last_box, self.last_t = box, now
        self.dist = self.min_dist = self._raw(box) * side
        self.min_t = now
        self.h = self.max_h = float(box[3] - box[1])
        self.crossed = False
        self.broken = False
        self.reads: List[Tuple[float, str]] = []

    def _raw(self, box: Box) -> float:
        """Signed distance of the ground point from the line in pixels over
        the frame height (normalized x/y would skew a slanted line)."""
        gx, gy = (box[0] + box[2]) / 2.0, float(box[3])
        return signed_distance((gx, gy), self.line_px) / self.frame_h

    def update(self, box: Box, now: float, max_gap_s: float, min_iou: float) -> None:
        if now - self.last_t > max_gap_s or _iou(self.last_box, box) < min_iou:
            self.broken = True  # lost for a while or jumped: maybe another car now
        self.last_box, self.last_t = box, now
        if touches_bottom(box, self.frame_h):
            # Cut off by the frame edge: its ground point sticks to the edge
            # and its box shrinks while it drives in under the camera. Not a
            # measurement; it only keeps the track unbroken.
            return
        d = self._raw(box) * self.side
        if d < 0:
            self.crossed = True
        self.dist = d
        if d < self.min_dist:
            self.min_dist, self.min_t = d, now
        self.h = float(box[3] - box[1])
        self.max_h = max(self.max_h, self.h)

    def drove_back(self, retreat_min: float, shrink: float) -> bool:
        """Clearly drove back from the barrier: one unbroken track, farther
        from the line than its closest point by retreat_min, its box shrunk
        by `shrink`, and its plate read again on the way back."""
        if self.crossed or self.broken or self.session_code is None:
            return False
        if self.dist - self.min_dist < retreat_min:
            return False
        if self.h > (1.0 - shrink) * self.max_h:
            return False
        return any(t > self.min_t and _edits(text, self.plate) <= 1 for t, text in self.reads)


class EntryWatcher:
    """Follows the cars an entry camera let in until they cross the confirm
    line (entered), drive back (abandoned) or are lost (nothing is done).

    begin/update/sweep run in the AI thread. arm() is called from the event
    loop when the backend answered "new session, barrier opened"; it only
    fills a dict that sweep() applies, like the pipeline's re-reads."""

    def __init__(self, watch_s: float = 90.0, retreat_min: float = 0.10, shrink: float = 0.25,
                 max_gap_s: float = 1.0, min_iou: float = 0.3, gone_s: float = 1.5, arm_s: float = 15.0):
        self.watch_s = watch_s
        self.retreat_min = retreat_min
        self.shrink = shrink
        self.max_gap_s = max_gap_s
        self.min_iou = min_iou
        self.gone_s = gone_s
        self.arm_s = arm_s
        self._watches: Dict[str, _Watch] = {}
        self._arms: Dict[str, str] = {}

    def begin(self, track_id: str, plate: str, box: Box, line_px, frame_w: int, frame_h: int, now: float) -> bool:
        """Follow the car whose plate was just sent; False if it cannot be
        judged (already at / past the line, or cut off by the frame edge)."""
        # The same plate sent again (the car came back): its earlier watch is out of date.
        for tid in [t for t, w in self._watches.items() if w.plate == plate]:
            del self._watches[tid]
        if len(line_px) != 2 or touches_bottom(box, frame_h):
            return False
        side = approach_side(line_px, frame_w)
        w = _Watch(plate, box, line_px, side, frame_h, now)
        if side == 0 or w.dist < START_MARGIN:
            return False
        self._watches[track_id] = w
        return True

    def arm(self, track_id: str, session_code: str) -> None:
        self._arms[track_id] = session_code

    def watching(self, track_id: str) -> bool:
        return track_id in self._watches

    def update(self, track_id: str, box: Box, now: float) -> None:
        w = self._watches.get(track_id)
        if w is not None:
            w.update(box, now, self.max_gap_s, self.min_iou)

    def add_read(self, track_id: str, plate: str, now: float) -> None:
        """A plate read on a followed car (in the same frame as its update)."""
        w = self._watches.get(track_id)
        if w is not None:
            w.reads.append((now, plate))

    def sweep(self, now: float) -> List[Tuple[str, str]]:
        """Watches that ended: (plate, session_code) of each car that drove back."""
        while self._arms:
            tid, code = self._arms.popitem()
            if tid in self._watches:
                self._watches[tid].session_code = code
        out: List[Tuple[str, str]] = []
        for tid, w in list(self._watches.items()):
            if w.crossed:
                del self._watches[tid]
            elif w.session_code is None and now - w.started > self.arm_s:
                del self._watches[tid]  # no new session (re-entry, offline, error)
            elif now - w.last_t > self.gone_s:
                if w.session_code is None:
                    continue  # the backend's answer may still come (arm_s)
                if w.drove_back(self.retreat_min, self.shrink):
                    out.append((w.plate, w.session_code))
                del self._watches[tid]
            elif now - w.started > self.watch_s:
                del self._watches[tid]  # still standing there: leave it be
        return out
