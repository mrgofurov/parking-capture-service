import time
import pytest
from app.parking.deduplication import DeduplicationManager


def test_deduplication_cooldown():
    dedup = DeduplicationManager(cooldown_seconds=1)

    # First event should not be duplicate
    assert dedup.is_duplicate("entry-01", "entry", "01A777AA") is False

    # Record event
    dedup.record_event("entry-01", "entry", "01A777AA")

    # Immediate second check should be duplicate
    assert dedup.is_duplicate("entry-01", "entry", "01A777AA") is True

    # Different direction or different camera should not be duplicate
    assert dedup.is_duplicate("entry-01", "exit", "01A777AA") is False
    assert dedup.is_duplicate("entry-02", "entry", "01A777AA") is False

    # After cooldown expires, should no longer be duplicate
    time.sleep(1.1)
    assert dedup.is_duplicate("entry-01", "entry", "01A777AA") is False


def test_window_slides_while_the_car_is_still_seen():
    dedup = DeduplicationManager(cooldown_seconds=1)
    dedup.record_event("exit-01", "exit", "01L032DB")
    for _ in range(3):  # seen again every 0.6 s for ~1.8 s: one event only
        time.sleep(0.6)
        assert dedup.is_duplicate("exit-01", "exit", "01L032DB") is True
    time.sleep(1.1)  # gone for longer than the window: a new arrival
    assert dedup.is_duplicate("exit-01", "exit", "01L032DB") is False


def test_forget_camera_after_lane_clear():
    dedup = DeduplicationManager(cooldown_seconds=60)
    dedup.record_event("exit-01", "exit", "01L032DB")
    dedup.record_event("entry-01", "entry", "01L032DB")
    dedup.forget_camera("exit-01")
    assert dedup.is_duplicate("exit-01", "exit", "01L032DB") is False   # came back
    assert dedup.is_duplicate("entry-01", "entry", "01L032DB") is True  # other lane untouched


def test_forget_one_plate_makes_it_new_again():
    from app.parking.deduplication import DeduplicationManager

    d = DeduplicationManager(cooldown_seconds=60)
    d.record_event("cam-entry", "ENTRY", "01A123BC")
    d.record_event("cam-entry", "ENTRY", "01B999CC")
    d.forget("cam-entry", "ENTRY", "01A123BC")
    assert not d.is_duplicate("cam-entry", "ENTRY", "01A123BC")
    assert d.is_duplicate("cam-entry", "ENTRY", "01B999CC")
