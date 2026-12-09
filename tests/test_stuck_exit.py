"""Exit car let out that still stands at the barrier (app/parking/stuck_exit.py)."""
import asyncio

import numpy as np

from app.backend.client import BackendResult
from app.config import Settings
from app.parking.stuck_exit import StuckExitWatcher
from app.vision.pipeline import VisionPipeline
from test_pipeline_dispatch import _OCR, _PlateDetector, _Stream, _Tracker, _VehicleDetector

CAR = (400, 300, 800, 600)


def _moved(box, dy):
    return (box[0], box[1] + dy, box[2], box[3] + dy)


def test_car_standing_still_is_sent_again():
    w = StuckExitWatcher(resend_s=15, max_resends=3)
    w.add("01W614ED", CAR, 0.0)
    assert w.update([CAR], 10.0) == []
    assert w.update([_moved(CAR, 4)], 15.0) == ["01W614ED"]  # a few px of jitter: still
    assert w.update([CAR], 20.0) == []                        # next one 15 s later
    assert w.update([CAR], 30.0) == ["01W614ED"]


def test_car_driving_out_is_never_sent_again():
    w = StuckExitWatcher(resend_s=15)
    w.add("01W614ED", CAR, 0.0)
    t, box = 0.0, CAR
    for _ in range(10):  # rolls towards the camera, then leaves the frame
        t, box = t + 0.5, _moved(box, 25)
        assert w.update([box], t) == []
    assert w.update([], t + 1.0) == []
    assert w.update([], t + 3.0) == []
    assert not w.following("01W614ED")
    assert w.update([CAR], t + 30) == []  # another car where it stood


def test_short_loss_of_the_car_keeps_it():
    w = StuckExitWatcher(resend_s=15, lost_s=2.0)
    w.add("01W614ED", CAR, 0.0)
    assert w.update([], 1.0) == []   # detector missed it for a moment
    assert w.update([CAR], 15.0) == ["01W614ED"]


def test_at_most_max_resends():
    w = StuckExitWatcher(resend_s=1, max_resends=2)
    w.add("01W614ED", CAR, 0.0)
    sent = [p for t in range(1, 10) for p in w.update([CAR], float(t))]
    assert sent == ["01W614ED", "01W614ED"]
    assert not w.following("01W614ED")


def test_car_outside_the_lane_is_not_sent():
    w = StuckExitWatcher(resend_s=15)
    w.add("01W614ED", CAR, 0.0)
    assert w.update([CAR], 20.0, in_lane=lambda b: False) == []
    assert w.update([CAR], 21.0, in_lane=lambda b: True) == ["01W614ED"]


def test_stop_and_off():
    w = StuckExitWatcher(resend_s=15)
    w.add("01W614ED", CAR, 0.0)
    w.stop("01W614ED")
    assert w.update([CAR], 20.0) == []
    off = StuckExitWatcher(resend_s=0)
    off.add("01W614ED", CAR, 0.0)
    assert off.update([CAR], 20.0) == []


class _Backend:
    """Opens the barrier for the read, matched to the session plate."""

    def __init__(self, resend_answer):
        self.events, self.resends = [], []
        self.resend_answer = resend_answer

    async def send_event(self, event):
        self.events.append(event)
        return BackendResult(success=True, barrier_opened=True, session_plate="01W614ED")

    async def send_once(self, event):
        self.resends.append(event)
        return self.resend_answer


def _pipeline(resend_answer, direction="EXIT"):
    cfg = Settings(MIN_CONSENSUS_COUNT=2, MIN_FINAL_CONFIDENCE=0.5, STORAGE_BEST_FRAME=False,
                   STUCK_RESEND_SECONDS=0.3, STUCK_RESEND_MAX=3)
    backend = _Backend(resend_answer)
    p = VisionPipeline(config=cfg, camera_stream=_Stream(), backend_client=backend,
                       vehicle_detector=_VehicleDetector(), plate_detector=_PlateDetector(),
                       ocr_engine=_OCR("01N614ED"), camera_id="cam-exit", camera_direction=direction)
    p.tracker = _Tracker()
    return p, backend


async def _frames(p, seconds):
    p._loop = asyncio.get_running_loop()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    loop = asyncio.get_running_loop()
    end = loop.time() + seconds
    while loop.time() < end:
        await asyncio.to_thread(p._process_ai_sync, frame)
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.1)


async def test_pipeline_resends_the_session_plate_of_a_car_still_there():
    opened = BackendResult(success=True, barrier_opened=True, session_plate="01W614ED")
    p, backend = _pipeline(opened)
    await _frames(p, 0.6)
    assert [e.plate_number for e in backend.events] == ["01N614ED"]
    assert backend.resends, "the car standing still was not sent again"
    ev = backend.resends[0]
    assert ev.plate_number == "01W614ED" and ev.resend
    assert ev.to_backend_payload()["resend"] is True


async def test_pipeline_stops_when_the_resend_is_not_opened():
    p, backend = _pipeline(BackendResult(success=True, requires_payment=True, amount_due=10000))
    await _frames(p, 1.2)
    assert len(backend.resends) == 1


async def test_entry_camera_never_resends():
    opened = BackendResult(success=True, barrier_opened=True, session_plate="01W614ED")
    p, backend = _pipeline(opened, direction="ENTRY")
    p.cfg.approach_guard = "off"
    await _frames(p, 0.6)
    assert backend.events and backend.resends == []


def test_plain_event_has_no_resend_field():
    from app.parking.event import ParkingEvent
    ev = ParkingEvent(camera_id="cam-exit", direction="exit", plate_number="01A123BC", confidence=0.9)
    assert "resend" not in ev.to_backend_payload()
