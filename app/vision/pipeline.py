import asyncio
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from app.backend.client import BackendClient
from app.camera.base import BaseCameraStream
from app.config import Settings
from app.parking.deduplication import DeduplicationManager
from app.parking.event import ParkingEvent
from app.parking.state import ParkingStateMachine
from app.parking.zone import ROIZone
from app.utils.image import encode_image_to_base64, encode_image_to_jpeg, save_snapshot
from app.utils.logging import logger, log_event
from app.utils.metrics import (
    FRAMES_PROCESSED,
    PROCESSING_FPS,
    PROCESSING_LATENCY,
)
from app.vision.annotator import FrameAnnotator
from app.vision.consensus import ConsensusAggregator
from app.vision.detector import VehicleDetection, VehicleDetector
from app.vision.normalizer import normalize_plate
from app.vision.ocr import OCREngine, assemble_plate_candidates, get_ocr_engine
from app.vision.plate_detector import LicensePlateDetector
from app.vision.preprocessing import plate_ocr_crop
from app.vision.quality import compute_plate_quality
from app.vision.tracker import VehicleTracker


class VisionPipeline:
    """
    High-performance decoupled computer vision pipeline:
    1. Stream Loop (15-25 FPS): Reads frames smoothly, paints cached bounding boxes,
       and broadcasts live MJPEG stream without any stuttering.
    2. AI Worker Loop: Runs vehicle detection, tracking, and OCR asynchronously in background
       threads without blocking video playback.
    """

    def __init__(
        self,
        config: Settings,
        camera_stream: BaseCameraStream,
        backend_client: BackendClient,
        vehicle_detector: Optional[VehicleDetector] = None,
        plate_detector: Optional[LicensePlateDetector] = None,
        ocr_engine: Optional[OCREngine] = None,
        camera_id: Optional[str] = None,
        camera_name: Optional[str] = None,
        camera_direction: Optional[str] = None,
        current_video_file: str = "",
    ):
        self.cfg = config
        self.stream = camera_stream
        self.backend = backend_client

        # Camera identification
        self.camera_id = camera_id or config.camera_id
        self.camera_name = camera_name or config.camera_name
        self.camera_direction = camera_direction or config.camera_direction
        self.current_video_file = current_video_file

        # Shared Computer Vision Models
        self.vehicle_detector = vehicle_detector or VehicleDetector(
            model_path=config.vehicle_model,
            confidence_threshold=config.vehicle_confidence,
        )
        self.plate_detector = plate_detector or LicensePlateDetector(
            model_path=config.plate_model,
            confidence_threshold=config.plate_confidence,
        )
        self.ocr_engine = ocr_engine or get_ocr_engine()

        # Tracking & State
        self.tracker = VehicleTracker(tracker_type=config.tracker_type)
        self.roi = ROIZone(
            enabled=config.roi_enabled,
            x1=config.roi_x1,
            y1=config.roi_y1,
            x2=config.roi_x2,
            y2=config.roi_y2,
        )
        # An event is emitted only after MIN_CONSENSUS_COUNT frames agree on a
        # valid Uzbek plate (was hard-coded to 1 frame / 0.50).
        self.consensus = ConsensusAggregator(
            min_frames=max(1, config.min_consensus_count),
            min_confidence=config.min_final_confidence,
            session_timeout=config.track_timeout_seconds,
        )
        self.state_machine = ParkingStateMachine(
            camera_id=self.camera_id,
            direction=self.camera_direction,
            consensus_aggregator=self.consensus,
            roi_zone=self.roi,
            track_timeout=config.track_timeout_seconds,
        )
        self.dedup = DeduplicationManager(
            cooldown_seconds=config.event_cooldown_seconds,
            redis_url=config.redis_url,
        )

        # Runtime & Background Tasks
        self._running = False
        self._stream_task: Optional[asyncio.Task] = None
        self._ai_task: Optional[asyncio.Task] = None
        self._subscribers: List[asyncio.Queue] = []

        # Latest frames & thread-safe detection caches
        self._latest_raw_frame: Optional[np.ndarray] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.active_vehicles: Dict[str, Tuple[Tuple[int, int, int, int], str, float]] = {}  # track_id -> (bbox, cls, conf)
        self.active_plates: Dict[str, Tuple[Tuple[int, int, int, int], str, float]] = {}    # track_id -> (p_bbox, text, conf)
        self.emitted_tracks: set = set()

        # Confirmation telemetry
        self.last_confirmed_plate: Optional[str] = None
        self.last_confirmed_time: float = 0.0

    def subscribe_mjpeg(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=2)
        self._subscribers.append(q)
        return q

    def unsubscribe_mjpeg(self, q: asyncio.Queue) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    def _broadcast_mjpeg(self, frame: np.ndarray) -> None:
        if not self._subscribers:
            return
        try:
            jpeg = encode_image_to_jpeg(frame, quality=75)
            for q in list(self._subscribers):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(jpeg)
                except asyncio.QueueFull:
                    pass
        except Exception:
            pass

    async def start(self) -> None:
        """Start both streaming loop and background AI worker loop."""
        self._running = True
        # Event loop that owns the backend client; the AI worker runs in a
        # thread and must schedule coroutines onto THIS loop.
        self._loop = asyncio.get_running_loop()
        self.stream.start()
        self._stream_task = asyncio.create_task(self._stream_loop())
        self._ai_task = asyncio.create_task(self._ai_worker_loop())
        logger.info(f"VisionPipeline started for camera: {self.camera_id} ({self.camera_direction})")

    async def stop(self) -> None:
        """Stop pipeline and camera stream."""
        self._running = False
        if self._stream_task:
            self._stream_task.cancel()
        if self._ai_task:
            self._ai_task.cancel()
        self.stream.stop()
        logger.info(f"VisionPipeline stopped for camera: {self.camera_id}")

    async def _stream_loop(self) -> None:
        """
        Silky-smooth video streaming loop running at 15-20 FPS.
        Paints active bounding boxes without doing heavy AI inference.
        """
        frame_interval = 1.0 / max(1, min(25, self.cfg.target_fps * 2))

        while self._running:
            loop_start = time.time()
            success, raw_frame = self.stream.read_frame()

            if not success or raw_frame is None:
                await asyncio.sleep(0.03)
                continue

            self._latest_raw_frame = raw_frame
            FRAMES_PROCESSED.labels(camera_id=self.camera_id).inc()

            # While a vehicle is tracked, show the frame the AI analysed so the
            # boxes sit exactly on the car and plate (slightly lower FPS); with
            # no vehicle, show the live frame at full rate.
            snap = getattr(self, "_ai_snapshot", None)
            if snap is not None and snap[1] and time.time() - snap[3] < 1.5:
                base, snap_vehicles, snap_plates = snap[0], snap[1], snap[2]
            else:
                base, snap_vehicles, snap_plates = raw_frame, {}, {}

            # Create annotated copy for live broadcast
            annotated = base.copy()

            # 1. Draw vehicle bounding boxes (computed on `base`)
            curr_vehicles = list(snap_vehicles.items())
            for track_id, (bbox, cls_name, conf) in curr_vehicles:
                FrameAnnotator.draw_vehicle(
                    annotated,
                    bbox=bbox,
                    track_id=track_id,
                    class_name=cls_name,
                    confidence=conf,
                )

            # 2. Draw cached license plate bounding boxes & badges
            curr_plates = list(snap_plates.items())
            for track_id, (p_bbox, p_text, p_conf) in curr_plates:
                FrameAnnotator.draw_rounded_rect(
                    annotated,
                    (p_bbox[0], p_bbox[1]),
                    (p_bbox[2], p_bbox[3]),
                    color=(0, 235, 255),
                    thickness=2,
                )
                FrameAnnotator.draw_plate_badge(annotated, p_bbox, p_text, p_conf)

            # 3. Draw top HUD telemetry overlay
            FrameAnnotator.draw_hud(
                annotated,
                camera_id=self.camera_id,
                camera_name=self.camera_name,
                direction=self.camera_direction,
                fps=self.stream.last_fps,
                last_event_text=self.last_confirmed_plate,
                last_event_time=self.last_confirmed_time,
            )

            self.latest_frame = annotated

            # Broadcast frame to browser
            self._broadcast_mjpeg(annotated)

            # Record metrics & pace asynchronously
            duration = time.time() - loop_start
            PROCESSING_LATENCY.labels(camera_id=self.camera_id).observe(duration)
            PROCESSING_FPS.labels(camera_id=self.camera_id).set(self.stream.last_fps)

            sleep_time = frame_interval - duration
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
            else:
                await asyncio.sleep(0.002)

    async def _ai_worker_loop(self) -> None:
        """
        Background AI worker that runs inference without blocking video streaming.
        Runs vehicle detection, tracking, plate recognition, and event emission.
        """
        while self._running:
            if self._latest_raw_frame is None:
                await asyncio.sleep(0.05)
                continue

            frame_to_process = self._latest_raw_frame.copy()

            try:
                # Offload CPU inference to worker thread so event loop stays unblocked
                await asyncio.to_thread(self._process_ai_sync, frame_to_process)
            except Exception as e:
                logger.error(f"Error in AI worker for {self.camera_id}: {e}", exc_info=True)

            await asyncio.sleep(0.01)

    def _process_ai_sync(self, frame: np.ndarray) -> None:
        """Synchronous AI inference executed inside thread pool."""
        # 1. Vehicle Detection
        detections = self.vehicle_detector.detect(frame, camera_id=self.camera_id)

        # 2. ROI Filtering
        valid_detections = [d for d in detections if self.roi.is_vehicle_in_zone(d.bbox)]

        # 3. Vehicle Tracking
        tracked_vehicles = self.tracker.update(valid_detections)

        new_active_vehicles: Dict[str, Tuple[Tuple[int, int, int, int], str, float]] = {}
        new_active_plates: Dict[str, Tuple[Tuple[int, int, int, int], str, float]] = dict(self.active_plates)
        frame_plates: Dict[str, Tuple[Tuple[int, int, int, int], str, float]] = {}  # found in THIS frame

        for trk in tracked_vehicles:
            new_active_vehicles[trk.track_id] = (trk.bounding_box, "Avto", 0.92)
            vehicle_obj = self.state_machine.update_vehicle(trk.track_id, trk.bounding_box)

            # 4. Detect License Plate inside vehicle crop
            plate_dets = self.plate_detector.detect_in_vehicle_crop(
                frame, trk.bounding_box, camera_id=self.camera_id
            )

            if plate_dets:
                best_plate = max(plate_dets, key=lambda p: p.confidence)

                # OCR on the plate with a small margin: the detector's box is
                # tight and cuts into the region code's frame.
                ocr_results = self.ocr_engine.recognize_plate(
                    plate_ocr_crop(frame, best_plate.bbox), camera_id=self.camera_id
                )

                if ocr_results:
                    # Whole-plate candidates from the fragments (region code,
                    # main part): the first one that is a valid plate wins.
                    candidates = assemble_plate_candidates(ocr_results)
                    best_ocr, norm = candidates[0], normalize_plate(candidates[0].text)
                    for cand in candidates:
                        cand_norm = normalize_plate(cand.text)
                        if cand_norm.is_valid:
                            best_ocr, norm = cand, cand_norm
                            break
                    display_text = norm.normalized if norm.is_valid else best_ocr.text

                    # The detector's box is already tight around the plate. (The old
                    # OCR-based "tightening" scaled y but not x and drew the box
                    # shifted to the right.)
                    plate_box = best_plate.bbox

                    # Overlay shows every reading; only consensus emits events.
                    if norm.is_valid or len(display_text) >= 5:
                        new_active_plates[trk.track_id] = (plate_box, display_text, best_ocr.confidence)
                        frame_plates[trk.track_id] = (plate_box, display_text, best_ocr.confidence)

                    if norm.is_valid:
                        try:
                            gray = cv2.cvtColor(best_plate.crop, cv2.COLOR_BGR2GRAY) if best_plate.crop.ndim == 3 else best_plate.crop
                            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                        except Exception:
                            sharpness = 0.0
                        self.consensus.add_candidate(
                            trk.track_id,
                            best_ocr.text,
                            best_ocr.confidence,
                            float(getattr(best_plate, "confidence", 0.0)),
                            sharpness,
                            frame,
                        )

                    result = self.consensus.evaluate(trk.track_id)
                    if result.confirmed and result.plate_number and trk.track_id not in self.emitted_tracks:
                        self.emitted_tracks.add(trk.track_id)
                        event = ParkingEvent(
                            camera_id=self.camera_id,
                            direction=self.camera_direction,
                            plate_number=result.plate_number,
                            confidence=result.confidence,
                            track_id=str(trk.track_id),
                            sample_count=result.sample_count,
                        )
                        self.last_confirmed_plate = result.plate_number
                        self.last_confirmed_time = time.time()
                        best = result.best_frame if result.best_frame is not None else frame
                        loop = getattr(self, "_loop", None)
                        if loop is not None and loop.is_running():
                            fut = asyncio.run_coroutine_threadsafe(self._handle_confirmed_event(event, best), loop)
                            fut.add_done_callback(self._log_dispatch_error)

        # Cleanup disappeared tracks
        current_ids = set(new_active_vehicles.keys())
        stale_plates = [tid for tid in new_active_plates if tid not in current_ids]
        for tid in stale_plates:
            del new_active_plates[tid]
            self.emitted_tracks.discard(tid)

        self.active_vehicles = new_active_vehicles
        self.active_plates = new_active_plates
        # The frame these boxes were computed on: the stream draws boxes on THIS
        # frame while vehicles are present, so they never lag behind the car.
        self._ai_snapshot = (frame, dict(new_active_vehicles), frame_plates, time.time())

    @staticmethod
    def _log_dispatch_error(fut) -> None:
        try:
            fut.result()
        except Exception as e:  # never lose a dispatch error silently
            logger.error(f"Backend dispatch failed: {e}", exc_info=True)

    async def _handle_confirmed_event(
        self,
        event: ParkingEvent,
        best_frame: Optional[np.ndarray],
    ) -> None:
        """Deduplicate and dispatch confirmed event to backend."""
        if self.dedup.is_duplicate(event.camera_id, event.direction, event.plate_number):
            return

        self.dedup.record_event(event.camera_id, event.direction, event.plate_number)

        if best_frame is not None and self.cfg.storage_best_frame:
            try:
                saved_path = save_snapshot(
                    image=best_frame,
                    upload_dir=self.cfg.upload_dir,
                    camera_id=event.camera_id,
                    plate_number=event.plate_number,
                )
                event.snapshot_path = saved_path
                event.snapshot_base64 = encode_image_to_base64(best_frame, quality=80)
            except Exception as e:
                logger.error(f"Failed to save snapshot: {e}")

        logger.info(f"==> ANPR EVENT DISPATCHED: {event.plate_number} ({event.direction}) to backend")
        await self.backend.send_event(event)
