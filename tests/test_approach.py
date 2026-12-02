from app.parking.approach import HELD_NOT_APPROACHING, HELD_PASSING, ApproachGuard


def _feed(g, boxes, dt=0.25, tid="1"):
    t = 0.0
    for b in boxes:
        g.update(tid, b, t)
        t += dt
    return t - dt


def test_big_plate_is_always_allowed():
    g = ApproachGuard()
    assert g.check("unknown", plate_h=30, now=0) == (True, None)


def test_sideways_motion_is_held():
    g = ApproachGuard()
    now = _feed(g, [(100 + 150 * i, 200, 300 + 150 * i, 300) for i in range(5)])
    assert g.check("1", 16, now) == (False, HELD_PASSING)


def test_same_size_standing_far_is_held():
    g = ApproachGuard()
    now = _feed(g, [(500, 200, 700, 300)] * 6)
    assert g.check("1", 16, now) == (False, HELD_NOT_APPROACHING)


def test_growing_car_is_allowed():
    g = ApproachGuard()
    now = _feed(g, [(500, 200, 700 + 10 * i, 300 + 10 * i) for i in range(5)])  # 100 -> 140 px tall
    assert g.check("1", 16, now) == (True, None)


def test_turning_in_after_driving_along_the_road():
    g = ApproachGuard()
    boxes = [(100 + 150 * i, 200, 300 + 150 * i, 300) for i in range(4)]         # along the road
    boxes += [(560, 200 + 5 * i, 760 + 5 * i, 310 + 20 * i) for i in range(1, 7)]  # turns in, grows
    now = _feed(g, boxes)
    assert g.check("1", 16, now) == (True, None)


def test_width_cut_by_frame_edge_does_not_count_as_growth():
    g = ApproachGuard()
    # entering the frame from the left: width grows, height the same
    now = _feed(g, [(0, 200, 40 + 60 * i, 300) for i in range(5)], dt=0.5)
    assert g.check("1", 16, now)[0] is False


def test_retain_drops_gone_tracks():
    g = ApproachGuard()
    _feed(g, [(500, 200, 700, 300)], tid="a")
    g.retain(["b"])
    assert g.check("a", 16, 1.0) == (False, HELD_NOT_APPROACHING)


def test_disabled_allows_everything():
    g = ApproachGuard(enabled=False)
    assert g.check("x", 1, 0) == (True, None)
