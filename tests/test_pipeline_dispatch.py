"""Regression test: a plate confirmed by consensus in the AI worker thread must
reach the backend client (it used to be scheduled on a loop that never ran)."""
import asyncio
from types import SimpleNamespace

import numpy as np

from app.config import Settings
from app.vision.pipeline import VisionPipeline


class _Stream:
    status = SimpleNamespace(value="ONLINE")
    last_fps = 0.0

    def start(self):
        pass

    def stop(self):
        pass


class _Backend:
    def __init__(self):
        self.events = []

    async def send_event(self, event):
        self.events.append(event)


class _VehicleDetector:
    def detect(self, frame, camera_id=None):
        return [SimpleNamespace(bbox=(10, 10, 300, 200), confidence=0.9, class_name="car")]


class _PlateDetector:
    def detect_in_vehicle_crop(self, frame, bbox, camera_id=None):
        crop = (np.random.rand(40, 160, 3) * 255).astype(np.uint8)
        return [SimpleNamespace(bbox=(50, 120, 210, 160), crop=crop, confidence=0.9)]


class _OCR:
    def __init__(self, text):
        self.text = text

    def recognize(self, img, camera_id=None):
        return [SimpleNamespace(text=self.text, confidence=0.95, bounding_box=None)]

    recognize_plate = recognize


class _Tracker:
    def update(self, detections):
        return [SimpleNamespace(track_id="1", bounding_box=d.bbox) for d in detections]


def _pipeline(text: str, min_consensus: int = 2):
    cfg = Settings(MIN_CONSENSUS_COUNT=min_consensus, MIN_FINAL_CONFIDENCE=0.5, STORAGE_BEST_FRAME=False)
    backend = _Backend()
    p = VisionPipeline(
        config=cfg,
        camera_stream=_Stream(),
        backend_client=backend,
        vehicle_detector=_VehicleDetector(),
        plate_detector=_PlateDetector(),
        ocr_engine=_OCR(text),
        camera_id="cam-exit",
        camera_direction="EXIT",
    )
    p.tracker = _Tracker()
    return p, backend


async def _run_frames(p, n):
    p._loop = asyncio.get_running_loop()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(n):
        await asyncio.to_thread(p._process_ai_sync, frame)
    await asyncio.sleep(0.2)  # let the scheduled coroutine run


async def test_confirmed_plate_is_dispatched_once():
    p, backend = _pipeline("01A777AA")
    await _run_frames(p, 4)
    assert len(backend.events) == 1
    ev = backend.events[0]
    assert ev.plate_number == "01A777AA"
    assert ev.camera_id == "cam-exit"
    assert ev.to_backend_payload()["camera_id"] == "cam-exit"


async def test_single_frame_is_not_enough():
    p, backend = _pipeline("01A777AA", min_consensus=2)
    await _run_frames(p, 1)
    assert backend.events == []


async def test_invalid_text_never_dispatched():
    p, backend = _pipeline("MF456")
    await _run_frames(p, 5)
    assert backend.events == []


def test_lane_clear_is_reported_once_after_the_car_left(monkeypatch):
    import asyncio
    from app.vision.pipeline import VisionPipeline

    calls = []

    class _Backend:
        async def lane_clear(self, camera_id):
            calls.append(camera_id)
            return True

    p = VisionPipeline.__new__(VisionPipeline)
    p.cfg = SimpleNamespace(lane_clear_seconds=10)
    p.camera_id = "cam-exit"
    p.backend = _Backend()
    p._plate_in_view, p._last_plate_at, p._lane_clear_sent = False, 0.0, False

    async def run():
        p._check_lane_clear(100.0)          # nothing seen yet: no report
        p._plate_in_view = True
        p._check_lane_clear(101.0)          # car at the gate
        p._plate_in_view = False
        p._check_lane_clear(105.0)          # gone 4 s: still waiting
        p._check_lane_clear(112.0)          # gone 11 s: report
        p._check_lane_clear(130.0)          # only once
        await asyncio.sleep(0)

    asyncio.run(run())
    assert calls == ["cam-exit"]


class _TwoCars:
    """A car at the gate (track 1) and a parked car in view (track 2)."""
    def __init__(self):
        self.gate_car = True

    def detect(self, frame, camera_id=None):
        dets = [SimpleNamespace(bbox=(400, 10, 600, 120), confidence=0.9, class_name="car")]
        if self.gate_car:
            dets.insert(0, SimpleNamespace(bbox=(10, 10, 300, 200), confidence=0.9, class_name="car"))
        return dets


class _TwoTracks:
    def update(self, detections):
        return [SimpleNamespace(track_id="1" if d.bbox[0] == 10 else "2", bounding_box=d.bbox) for d in detections]


class _PlatesOnBoth:
    """A plate is found on both cars; the parked car's is small (far away)."""
    def detect_in_vehicle_crop(self, frame, bbox, camera_id=None):
        crop = (np.random.rand(40, 160, 3) * 255).astype(np.uint8)
        if bbox[0] == 10:
            return [SimpleNamespace(bbox=(50, 120, 210, 160), crop=crop, confidence=0.9)]
        return [SimpleNamespace(bbox=(450, 60, 470, 64), crop=crop, confidence=0.9)]


async def test_parked_cars_plates_do_not_keep_the_lane_taken():
    p, backend = _pipeline("01A777AA")
    p.cfg.plate_focal_px, p.cfg.max_plate_distance_m = 1000.0, 15.0
    vd = _TwoCars()
    p.vehicle_detector = vd
    p.plate_detector = _PlatesOnBoth()
    p.tracker = _TwoTracks()
    await _run_frames(p, 4)
    assert [e.plate_number for e in backend.events] == ["01A777AA"]
    assert p._plate_in_view, "the reported car is at the gate"

    vd.gate_car = False  # it drove off; the parked car's plate is still detected
    await _run_frames(p, 2)
    assert not p._plate_in_view, "a parked car's plate must not hold the lane"


# ---- entry lane by the road: cars driving past never open the barrier ----

class _MovingVehicle:
    """Vehicle box per frame from a list; plate box tied to it."""

    def __init__(self, boxes, plate_h):
        self.boxes, self.i, self.plate_h = boxes, 0, plate_h

    def detect(self, frame, camera_id=None):
        b = self.boxes[min(self.i, len(self.boxes) - 1)]
        self.i += 1
        return [SimpleNamespace(bbox=b, confidence=0.9, class_name="car")]


def _entry_pipeline(boxes, plate_h, guard="entry", direction="ENTRY"):
    cfg = Settings(MIN_CONSENSUS_COUNT=2, MIN_FINAL_CONFIDENCE=0.5, STORAGE_BEST_FRAME=False, APPROACH_GUARD=guard)
    backend = _Backend()
    veh = _MovingVehicle(boxes, plate_h)

    class _Plates:
        def detect_in_vehicle_crop(self, frame, bbox, camera_id=None):
            x1, y1, x2, y2 = bbox
            crop = (np.random.rand(40, 160, 3) * 255).astype(np.uint8)
            return [SimpleNamespace(bbox=(x1 + 10, y2 - plate_h - 5, x1 + 10 + 4 * plate_h, y2 - 5), crop=crop, confidence=0.9)]

    p = VisionPipeline(config=cfg, camera_stream=_Stream(), backend_client=backend, vehicle_detector=veh,
                       plate_detector=_Plates(), ocr_engine=_OCR("01A777AA"), camera_id="cam-entry",
                       camera_direction=direction)
    p.tracker = _Tracker()
    return p, backend


async def _run_timed(p, n, dt=0.25):
    p._loop = asyncio.get_running_loop()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(n):
        await asyncio.to_thread(p._process_ai_sync, frame)
        await asyncio.sleep(dt)
    await asyncio.sleep(0.2)


PASSING = [(100 + 120 * i, 200, 300 + 120 * i, 300) for i in range(8)]       # sideways, same size
APPROACHING = [(500, 200 + 10 * i, 700 + 10 * i, 300 + 25 * i) for i in range(8)]  # comes closer


async def test_car_passing_on_the_road_is_not_sent():
    p, backend = _entry_pipeline(PASSING, plate_h=16)
    await _run_timed(p, 8)
    assert backend.events == []


async def test_car_coming_into_the_lane_is_sent():
    p, backend = _entry_pipeline(APPROACHING, plate_h=16)
    await _run_timed(p, 8)
    assert [e.plate_number for e in backend.events] == ["01A777AA"]


async def test_car_standing_at_the_barrier_is_sent():
    still = [(500, 300, 900, 600)] * 4
    p, backend = _entry_pipeline(still, plate_h=40)
    await _run_timed(p, 4, dt=0.05)
    assert len(backend.events) == 1


async def test_guard_off_and_exit_lane_unaffected():
    p, backend = _entry_pipeline(PASSING, plate_h=16, guard="off")
    await _run_timed(p, 4, dt=0.05)
    assert len(backend.events) == 1
    p, backend = _entry_pipeline(PASSING, plate_h=16, direction="EXIT")
    await _run_timed(p, 4, dt=0.05)
    assert len(backend.events) == 1


async def test_reported_car_holds_the_lane_at_most_15_min():
    """A parked car whose plate was read once must not keep the lane taken for good,
    and being read again does not renew its time."""
    p, backend = _pipeline("01A777AA")
    await _run_frames(p, 4)
    assert backend.events and p._plate_in_view
    p._reported_cars[0]["since"] -= 16 * 60  # reported 16 min ago, still standing there
    p._note_reported("01A777AA", (10, 10, 300, 200))  # re-read: keeps its first time
    await _run_frames(p, 1)
    assert not p._plate_in_view


class _Flaky:
    """The gate car's detection drops out; its plate can't be found after the read."""
    def __init__(self):
        self.car = True
        self.plate = True

    def detect(self, frame, camera_id=None):
        return [SimpleNamespace(bbox=(10, 10, 300, 200), confidence=0.9, class_name="car")] if self.car else []

    def detect_in_vehicle_crop(self, frame, bbox, camera_id=None):
        if not self.plate:
            return []
        crop = (np.random.rand(40, 160, 3) * 255).astype(np.uint8)
        return [SimpleNamespace(bbox=(50, 120, 210, 160), crop=crop, confidence=0.9)]


async def test_unpaid_car_keeps_the_lane_through_a_missed_frame_and_glare():
    """Night at the exit: the detector misses the car for a frame, then its plate
    is lost in glare. It is still at the barrier: the lane stays taken."""
    p, backend = _pipeline("01A777AA")
    f = _Flaky()
    p.vehicle_detector, p.plate_detector = f, f
    await _run_frames(p, 4)
    assert backend.events and p._plate_in_view

    f.car = False
    await _run_frames(p, 1)          # one frame without the car
    f.car, f.plate = True, False     # back, plate unreadable
    await _run_frames(p, 3)
    assert p._plate_in_view, "the unpaid car is still at the barrier"


async def test_unpaid_car_keeps_the_lane_when_its_track_id_changes():
    p, backend = _pipeline("01A777AA")
    f = _Flaky()
    p.plate_detector = f
    await _run_frames(p, 4)
    assert backend.events and p._plate_in_view

    f.plate = False
    class _NewId:
        def update(self, detections):
            return [SimpleNamespace(track_id="9", bounding_box=d.bbox) for d in detections]
    p.tracker = _NewId()
    await _run_frames(p, 2)
    assert p._plate_in_view, "same car, new track id"


class _SeqOCR:
    """Reads one text for the first n frames, then another."""

    def __init__(self, first, n, then):
        self.first, self.n, self.then, self.calls = first, n, then, 0

    def recognize(self, img, camera_id=None):
        self.calls += 1
        text = self.first if self.calls <= self.n else self.then
        return [SimpleNamespace(text=text, confidence=0.95, bounding_box=None)]

    recognize_plate = recognize


class _NoSessionBackend(_Backend):
    """Answers "entry not recorded" for the plates in `unknown`."""

    def __init__(self, unknown):
        super().__init__()
        self.unknown = set(unknown)

    async def send_event(self, event):
        self.events.append(event)
        return SimpleNamespace(no_session=event.plate_number in self.unknown)


def _exit_pipeline(ocr, backend):
    cfg = Settings(MIN_CONSENSUS_COUNT=2, MIN_FINAL_CONFIDENCE=0.5, STORAGE_BEST_FRAME=False)
    p = VisionPipeline(config=cfg, camera_stream=_Stream(), backend_client=backend,
                       vehicle_detector=_VehicleDetector(), plate_detector=_PlateDetector(),
                       ocr_engine=ocr, camera_id="cam-exit", camera_direction="EXIT")
    p.tracker = _Tracker()
    return p


async def test_exit_misread_with_no_session_is_read_again():
    # Far away the car reads 30Z238TB (no session); closer it reads 01Z238TB.
    backend = _NoSessionBackend({"30Z238TB"})
    p = _exit_pipeline(_SeqOCR("30Z238TB", 3, "01Z238TB"), backend)
    await _run_frames(p, 3)
    assert [e.plate_number for e in backend.events] == ["30Z238TB"]
    await _run_frames(p, 4)
    assert [e.plate_number for e in backend.events] == ["30Z238TB", "01Z238TB"]


async def test_rejected_read_is_not_sent_again_and_rereads_are_capped():
    backend = _NoSessionBackend({"30Z238TB"})
    p = _exit_pipeline(_OCR("30Z238TB"), backend)
    await _run_frames(p, 10)
    # The same wrong read never goes out twice for this car.
    assert [e.plate_number for e in backend.events] == ["30Z238TB"]

    reads = iter(["40A111AA", "40A222AA", "40A333AA", "40A444AA", "40A555AA"])
    backend2 = _NoSessionBackend({"40A111AA", "40A222AA", "40A333AA", "40A444AA", "40A555AA"})

    class _Changing:
        def __init__(self):
            self.text, self.left = next(reads), 2

        def recognize(self, img, camera_id=None):
            if self.left == 0:
                self.text, self.left = next(reads, self.text), 2
            self.left -= 1
            return [SimpleNamespace(text=self.text, confidence=0.95, bounding_box=None)]

        recognize_plate = recognize

    p2 = _exit_pipeline(_Changing(), backend2)
    for _ in range(12):
        await _run_frames(p2, 1)
    # First read + one more, then the car is left to the operator.
    assert len(backend2.events) == 2


async def test_entry_lane_is_not_read_again():
    backend = _NoSessionBackend({"30Z238TB"})
    cfg = Settings(MIN_CONSENSUS_COUNT=2, MIN_FINAL_CONFIDENCE=0.5, STORAGE_BEST_FRAME=False, APPROACH_GUARD="off")
    p = VisionPipeline(config=cfg, camera_stream=_Stream(), backend_client=backend,
                       vehicle_detector=_VehicleDetector(), plate_detector=_PlateDetector(),
                       ocr_engine=_SeqOCR("30Z238TB", 3, "01Z238TB"), camera_id="cam-entry", camera_direction="ENTRY")
    p.tracker = _Tracker()
    await _run_frames(p, 8)
    assert [e.plate_number for e in backend.events] == ["30Z238TB"]
