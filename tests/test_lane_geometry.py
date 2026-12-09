"""Lane zone and entry confirm line (app/parking/lane_geometry.py)."""
from types import SimpleNamespace

from app.parking.lane_geometry import (
    EntryWatcher,
    parse_points,
    point_in_polygon,
    signed_distance,
    zone_contains,
)
from test_pipeline_dispatch import _pipeline, _run_frames

W, H = 1280, 720
# Road in front of the barrier: the lower middle of the frame, down to the edge.
ZONE = [(0.3, 0.4), (0.8, 0.4), (0.9, 1.0), (0.2, 1.0)]
# Confirm line just past the barrier, across the lane (y = 648 px).
LINE_PX = [(0.0, 0.9 * H), (W, 0.9 * H)]


def test_parse_points_drops_malformed_input_whole():
    assert parse_points([[0.1, 0.2], [0.3, 0.4]]) == [(0.1, 0.2), (0.3, 0.4)]
    assert parse_points([[0.1, 0.2], [0.3]]) == []
    assert parse_points(None) == []
    assert parse_points("x") == []


def test_point_in_polygon_and_side_of_line():
    assert point_in_polygon((0.5, 0.7), ZONE)
    assert not point_in_polygon((0.1, 0.7), ZONE)
    assert not point_in_polygon((0.5, 0.2), ZONE)
    assert point_in_polygon((5, 5), [])  # no zone: everything
    a = signed_distance((0.5, 0.5), [(0, 0.9), (1, 0.9)])
    b = signed_distance((0.5, 0.95), [(0, 0.9), (1, 0.9)])
    assert a * b < 0 and abs(abs(a) - 0.4) < 1e-9


def test_zone_uses_the_cars_ground_point():
    # Car on the road behind (its bottom at y = 0.3): out.
    assert not zone_contains(ZONE, (500, 100, 700, 216), W, H)
    # Car in the lane: in.
    assert zone_contains(ZONE, (500, 300, 800, 560), W, H)
    # Car on the far left (a car passing / the OSD corner): out.
    assert not zone_contains(ZONE, (0, 300, 150, 560), W, H)


def test_car_cut_off_by_the_bottom_edge_counts_as_in_the_zone():
    zone_above_edge = [(0.3, 0.4), (0.8, 0.4), (0.85, 0.95), (0.25, 0.95)]
    assert zone_contains(zone_above_edge, (500, 400, 800, H), W, H)
    assert not zone_contains(zone_above_edge, (0, 400, 200, H), W, H)


def test_car_just_below_a_zone_that_stops_short_still_counts():
    zone_above_edge = [(0.3, 0.4), (0.8, 0.4), (0.85, 0.95), (0.25, 0.95)]
    assert zone_contains(zone_above_edge, (500, 400, 800, 700), W, H)
    assert zone_contains(zone_above_edge, (500, 400, 800, 716), W, H)
    # Far below the zone (a car right under the camera on the left): out.
    assert not zone_contains([(0.3, 0.2), (0.8, 0.2), (0.8, 0.5), (0.3, 0.5)], (500, 500, 800, 700), W, H)


def test_cut_off_car_under_a_slanted_zone_edge_counts():
    zone = [(0.2, 0.4), (0.8, 0.4), (0.9, 1.0), (0.1, 0.7)]
    cx = 0.23 * W
    assert zone_contains(zone, (cx - 150, 400, cx + 150, H), W, H)


def _box(bottom, h, cx=640):
    w = h * 1.6
    return (cx - w / 2, bottom - h, cx + w / 2, bottom)


def _drive(w, tid, path, t0=0.0, dt=0.2, plate=None, read_from=None):
    """Feed (bottom, height) positions; read the plate from index read_from on."""
    t = t0
    for i, (bottom, h) in enumerate(path):
        w.update(tid, _box(bottom, h), t)
        if plate and read_from is not None and i >= read_from:
            w.add_read(tid, plate, t)
        t += dt
    return t - dt


def _started(plate="01A123BC"):
    w = EntryWatcher()
    assert w.begin("1", plate, _box(500, 200), LINE_PX, W, H, 0.0)
    w.arm("1", "PK-1")
    return w


# Comes up to the barrier (bottom 500 -> 600, closest at 600 = 48 px from the
# line), then reverses away: bottom back to 420, box shrinks 260 -> 170.
FORWARD = [(520, 210), (560, 230), (600, 260)]
BACK = [(560, 240), (520, 220), (480, 200), (450, 185), (420, 170)]


def test_car_that_drives_back_is_reported():
    w = _started()
    t = _drive(w, "1", FORWARD + BACK, plate="01A123BC", read_from=len(FORWARD) + 1)
    assert w.sweep(t) == []          # still in view
    assert w.sweep(t + 2.0) == [("01A123BC", "PK-1")]
    assert w.sweep(t + 4.0) == []    # once


def test_car_that_crosses_the_line_is_not_reported():
    w = _started()
    t = _drive(w, "1", FORWARD + [(640, 290), (680, 320)], plate="01A123BC", read_from=0)
    assert w.sweep(t + 2.0) == []


def test_car_lost_near_the_barrier_is_not_reported():
    w = _started()
    t = _drive(w, "1", FORWARD + [(620, 280)], plate="01A123BC", read_from=0)
    assert w.sweep(t + 2.0) == []


def test_drive_back_without_plate_read_again_is_not_reported():
    w = _started()
    t = _drive(w, "1", FORWARD + BACK, plate="01A123BC", read_from=0)  # read the whole way: counts
    w2 = _started()
    t2 = _drive(w2, "1", FORWARD + BACK)  # never read on the way back
    assert w2.sweep(t2 + 2.0) == []
    # A read before the closest point does not count either.
    w3 = _started()
    _drive(w3, "1", FORWARD, plate="01A123BC", read_from=0)
    t3 = _drive(w3, "1", BACK, t0=0.6)
    assert w3.sweep(t3 + 2.0) == []
    assert w.sweep(t + 2.0) == [("01A123BC", "PK-1")]


def test_track_jumping_to_the_car_behind_is_not_reported():
    """The tracker moves the id from the car at the barrier to the smaller
    car behind it: same picture as driving back, but the box jumps."""
    w = _started()
    _drive(w, "1", FORWARD)
    t = _drive(w, "1", [(380, 150), (370, 145), (360, 140)], t0=0.6, plate="01A123BC", read_from=0)
    assert w.sweep(t + 2.0) == []


def test_gap_in_the_track_is_not_reported():
    w = _started()
    _drive(w, "1", FORWARD)
    t = _drive(w, "1", BACK, t0=2.5, plate="01A123BC", read_from=1)
    assert w.sweep(t + 2.0) == []


def test_not_armed_means_no_new_session():
    w = EntryWatcher()
    w.begin("1", "01A123BC", _box(500, 200), LINE_PX, W, H, 0.0)
    t = _drive(w, "1", FORWARD + BACK, plate="01A123BC", read_from=len(FORWARD) + 1)
    assert w.sweep(t + 2.0) == []    # waiting for the backend's answer
    assert w.sweep(20.0) == []       # it never came: dropped
    w.arm("1", "PK-1")
    assert w.sweep(21.0) == []


def test_car_standing_at_the_barrier_is_left_alone():
    w = _started()
    _drive(w, "1", FORWARD)
    t = _drive(w, "1", [(600, 260)] * 500, t0=0.6, plate="01A123BC", read_from=0)
    assert t > 90
    assert w.sweep(t) == []
    assert not w.watching("1")


def test_car_already_past_the_line_is_not_watched():
    """The line drawn along the raised arm shows higher than its ground
    position: a car stopped at the arm can be past it when its plate is sent.
    It then drives in, cut off by the bottom edge, its box shrinking."""
    w = EntryWatcher()
    line = [(0.0, 0.8 * H), (W, 0.8 * H)]
    assert not w.begin("1", "01A123BC", _box(0.82 * H, 320), line, W, H, 0.0)
    w.arm("1", "PK-1")
    t = 0.0
    for bottom, h in [(620, 320), (660, 300), (700, 280), (720, 250), (720, 220)]:
        w.update("1", _box(bottom, h), t)
        w.add_read("1", "01A123BC", t)
        t += 0.2
    assert w.sweep(t + 2.0) == []


def test_car_driving_in_under_the_camera_is_not_reported():
    """Before the line when sent, then cut off by the bottom edge while its
    box shrinks: it drove in."""
    w = _started()
    t = _drive(w, "1", FORWARD + [(640, 250), (720, 240), (720, 210), (720, 180)], plate="01A123BC", read_from=0)
    assert w.sweep(t + 2.0) == []


def test_same_plate_sent_again_drops_the_old_watch():
    w = _started()
    w.begin("7", "01A123BC", _box(500, 200), LINE_PX, W, H, 5.0)
    assert not w.watching("1") and w.watching("7")


async def test_pipeline_holds_a_car_outside_the_zone():
    p, backend = _pipeline("01A777AA")
    # The test car's ground point is (0.24, 0.42): a zone on the right misses it.
    p.set_geometry([[0.5, 0.3], [1, 0.3], [1, 1], [0.5, 1]], [])
    await _run_frames(p, 4)
    assert backend.events == []
    p.set_geometry([[0, 0.3], [0.5, 0.3], [0.5, 1], [0, 1]], [])
    p.emitted_tracks.clear()
    await _run_frames(p, 2)
    assert [e.plate_number for e in backend.events] == ["01A777AA"]


async def test_pipeline_watches_only_new_sessions_at_an_entry():
    p, backend = _pipeline("01A777AA")
    p.camera_direction = "ENTRY"
    p.cfg.approach_guard = "off"
    p.set_geometry([], [[0, 0.9], [1, 0.9]])
    await _run_frames(p, 3)
    assert p.entry_watch.watching("1")
    ev = backend.events[0]
    p._maybe_watch(ev, SimpleNamespace(new_session=False, barrier_opened=True, session_code="PK-1"))
    assert p.entry_watch._arms == {}
    p._maybe_watch(ev, SimpleNamespace(new_session=True, barrier_opened=True, session_code="PK-1"))
    assert p.entry_watch._arms == {"1": "PK-1"}
    # An exit camera never watches.
    p.camera_direction = "EXIT"
    p.entry_watch._arms.clear()
    p._maybe_watch(ev, SimpleNamespace(new_session=True, barrier_opened=True, session_code="PK-1"))
    assert p.entry_watch._arms == {}
