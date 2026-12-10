"""Camera captures: plate crops with reads, one capture per unread car."""
import asyncio
from types import SimpleNamespace

import numpy as np

from app.config import Settings
from app.parking.unread import UnreadTracker
from app.vision.pipeline import VisionPipeline
from test_pipeline_dispatch import _OCR, _PlateDetector, _Stream, _Tracker

BOX = (100, 100, 260, 140)


def _imgs():
    return np.zeros((10, 10, 3), np.uint8), np.zeros((4, 8, 3), np.uint8)


def test_unread_car_reported_once_when_gone():
    u = UnreadTracker(min_reads=2, gone_s=2.0)
    u.seen("1", True, 0.0)
    u.read("1", "CC20GB", BOX, 0.0, _imgs)
    u.read("1", "CC20GB", BOX, 0.5, _imgs)
    u.read("1", "C020GB", BOX, 1.0, _imgs)
    assert u.sweep(["1"], 1.5, zone_drawn=False) == []      # still in view
    assert u.sweep([], 2.0, zone_drawn=False) == []          # gone 1 s only
    got = u.sweep([], 3.5, zone_drawn=False)
    assert len(got) == 1 and got[0].reads.most_common(1)[0] == ("CC20GB", 2)
    assert u.sweep([], 10.0, zone_drawn=False) == []


def test_signs_and_fragments_are_not_plate_reads():
    u = UnreadTracker(min_reads=2, gone_s=1.0)
    for i, text in enumerate(["SHLAKBOM1", "HOT", "COT", "15050/15951", "107"]):
        u.read("1", text, BOX, i * 0.1, _imgs)
    assert u.sweep([], 5.0, zone_drawn=False) == []


def test_not_reported_when_sent_far_or_outside_the_zone():
    u = UnreadTracker(min_reads=2, gone_s=1.0)
    for tid in ("sent", "once", "out"):
        u.seen(tid, tid != "out", 0.0)
        u.read(tid, "01A12B", BOX, 0.0, _imgs)
        if tid != "once":
            u.read(tid, "01A12B", BOX, 0.1, _imgs)
    u.sent("sent")
    assert u.sweep([], 5.0, zone_drawn=True) == []


def test_keeps_the_frame_with_the_largest_plate():
    u = UnreadTracker()
    calls = []

    def imgs():
        calls.append(1)
        return _imgs()

    u.read("1", "01A12B", (0, 0, 10, 5), 0.0, imgs)
    u.read("1", "01A12B", (0, 0, 5, 5), 0.1, imgs)    # smaller: no new images
    u.read("1", "01A12B", (0, 0, 20, 8), 0.2, imgs)
    assert len(calls) == 2


class _Backend:
    def __init__(self):
        self.events, self.captures = [], []

    async def send_event(self, event):
        self.events.append(event)

    async def send_capture(self, payload):
        self.captures.append(payload)
        return True


class _Detector:
    """A car for `frames` frames, then none."""

    def __init__(self, frames):
        self.left = frames

    def detect(self, frame, camera_id=None):
        self.left -= 1
        return [SimpleNamespace(bbox=(10, 10, 300, 200), confidence=0.9, class_name="car")] if self.left >= 0 else []


def _pipeline(text, frames):
    cfg = Settings(MIN_CONSENSUS_COUNT=2, MIN_FINAL_CONFIDENCE=0.5, STORAGE_BEST_FRAME=False)
    backend = _Backend()
    p = VisionPipeline(config=cfg, camera_stream=_Stream(), backend_client=backend, vehicle_detector=_Detector(frames),
                       plate_detector=_PlateDetector(), ocr_engine=_OCR(text), camera_id="cam-exit", camera_direction="EXIT")
    p.tracker = _Tracker()
    p.unread.gone_s = 0.05
    return p, backend


async def _run(p, n):
    p._loop = asyncio.get_running_loop()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(n):
        await asyncio.to_thread(p._process_ai_sync, frame)
        await asyncio.sleep(0.03)
    await asyncio.sleep(0.2)


async def test_pipeline_sends_one_capture_for_an_unread_car():
    p, backend = _pipeline("C20G1", frames=4)  # plate-like, but not a plate in any format
    await _run(p, 8)
    assert backend.events == []
    assert len(backend.captures) == 1
    c = backend.captures[0]
    assert c["camera_id"] == "cam-exit" and c["raw_reads"][0]["text"] == "C20G1"
    assert c["snapshot_base64"] and c["plate_snapshot_base64"]


async def test_pipeline_read_carries_its_plate_crop_and_no_unread_capture():
    p, backend = _pipeline("01A777AA", frames=4)
    await _run(p, 8)
    assert [e.plate_number for e in backend.events] == ["01A777AA"]
    assert backend.events[0].plate_snapshot_base64
    assert backend.captures == []
