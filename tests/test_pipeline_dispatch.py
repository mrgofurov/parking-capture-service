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
