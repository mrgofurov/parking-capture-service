import asyncio
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from app.backend.client import BackendClient
from app.camera.base import BaseCameraStream
from app.config import Settings
from app.parking.deduplication import DeduplicationManager
from app.parking.event import ParkingEvent
from app.parking.state import ParkingStateMachine
from app.parking.approach import ApproachGuard
from app.parking.lane_geometry import EntryWatcher, _edits, parse_points, zone_contains
from app.parking.stuck_exit import StuckExitWatcher
from app.parking.unread import UnreadCar, UnreadTracker
from app.vision.normalizer import normalize_plate
from app.vision.preprocessing import plate_ocr_crop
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
from app.vision.ocr import OCREngine, get_ocr_engine
from app.vision.distance import distance_m
from app.vision.plate_detector import LicensePlateDetector
from app.vision.plate_read import read_plate
from app.vision.quality import compute_plate_quality
from app.vision.tracker import VehicleTracker, compute_iou


# How long a car reported to the backend keeps the lane taken for lane-clear;
# the backend frees an unpaid exit screen after 15 min anyway (unpaidHoldMax).
REPORTED_CAR_HOLD_S = 15 * 60
# A detected vehicle overlapping a reported car's last box this much is that car.
REPORTED_CAR_MIN_IOU = 0.3
# An exit read the backend found no session for may be a misread: the same
# car is read again from its next frames (closer, sharper) once. On 2026-12-08
# cars misread far away got "entry not recorded" and stood at the barrier while
# nothing was sent again. Only once: if the first read was right (entry really
# not recorded), every other confirmed text is a misread, and the backend
# matches near misses to open sessions — more tries, more risk of a wrong car.
NO_SESSION_REREADS = 1
# Camera captures of unread cars (admin debugging page): at most one per
# camera this often, the frame scaled to this width.
UNREAD_CAPTURE_MIN_INTERVAL_S = 10.0
CAPTURE_MAX_WIDTH = 1280
# An unread car whose OCR texts are this close to a plate sent in the last
# minute is the same car under a new track id (the tracker re-ids cars at
# night), not an unread one.
SENT_PLATE_MEMORY_S = 60.0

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
        # Entry camera by the road: cars only driving past must never open the
        # barrier (app/parking/approach.py).
        self.approach = ApproachGuard(
            near_plate_px=config.approach_near_plate_px,
            min_growth=config.approach_min_growth,
            max_lateral=config.approach_max_lateral,
        )
        self._held_logged: set = set()
        # Drawn in the admin panel, synced from the backend (set_geometry):
        # plates are sent only from cars in the zone; an entry camera follows
        # each car it let in against the confirm line.
        self.lane_zone: List[Tuple[float, float]] = []
        self.confirm_line: List[Tuple[float, float]] = []
        self.entry_watch = EntryWatcher(watch_s=config.entry_watch_seconds,
                                        retreat_min=config.entry_retreat_min)
        # Exit: cars let out that still stand at the barrier are sent again.
        self.stuck_exit = StuckExitWatcher(resend_s=getattr(config, "stuck_resend_seconds", 15.0),
                                           max_resends=getattr(config, "stuck_resend_max", 3))
        # Cars seen but never read: one capture each for the admin panel.
        self.unread = UnreadTracker()
        self._sent_plates: Dict[str, float] = {}  # plate -> monotonic time sent (event loop writes)
        self._last_unread_capture = 0.0
        # Filled on the event loop, applied in the AI thread (like _reread):
        # (read plate, session plate) to follow; session plates to stop.
        self._stuck_add: List[Tuple[str, str]] = []
        self._stuck_stop: List[str] = []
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
        # lane-clear: a car this lane reported to the backend is still in view,
        # and when it was last seen
        self._plate_in_view = False
        self._last_plate_at = 0.0
        self._lane_clear_sent = False
        self.latest_frame: Optional[np.ndarray] = None
        self.active_vehicles: Dict[str, Tuple[Tuple[int, int, int, int], str, float]] = {}  # track_id -> (bbox, cls, conf)
        self.active_plates: Dict[str, Tuple[Tuple[int, int, int, int], str, float]] = {}    # track_id -> (p_bbox, text, conf)
        self.emitted_tracks: set = set()
        # Cars whose read this lane sent to the backend: plate, last box, when
        # first sent. Followed by position, not track id (see _reported_car_in_view).
        self._reported_cars: List[Dict] = []
        # Tracks to read again (backend: no session), filled on the event loop
        # and applied in the AI thread: track id -> the rejected plate.
        self._reread: Dict[str, str] = {}
        self._rereads_done: Dict[str, int] = {}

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

            self._check_lane_clear(time.time())

            await asyncio.sleep(0.01)

    def _check_lane_clear(self, now: float) -> None:
        """A plate was in view and has now been gone for LANE_CLEAR_SECONDS:
        report once that the lane is clear (the backend takes an unpaid QR
        off this lane's monitor)."""
        if self._plate_in_view:
            self._last_plate_at = now
            self._lane_clear_sent = False
            return
        wait = getattr(self.cfg, "lane_clear_seconds", 10)
        if wait <= 0 or self._lane_clear_sent or not self._last_plate_at:
            return
        if now - self._last_plate_at >= wait:
            self._lane_clear_sent = True
            self._reported_cars = []
            if getattr(self, "dedup", None) is not None:
                self.dedup.forget_camera(self.camera_id)
            asyncio.create_task(self.backend.lane_clear(self.camera_id))

    def _process_ai_sync(self, frame: np.ndarray) -> None:
        """Synchronous AI inference executed inside thread pool."""
        self._apply_rereads()
        # 1. Vehicle Detection
        detections = self.vehicle_detector.detect(frame, camera_id=self.camera_id)
        frame_h, frame_w = frame.shape[:2]
        now_m = time.monotonic()

        # 2. ROI Filtering
        valid_detections = [d for d in detections if self.roi.is_vehicle_in_zone(d.bbox)]

        # 3. Vehicle Tracking
        tracked_vehicles = self.tracker.update(valid_detections)

        new_active_vehicles: Dict[str, Tuple[Tuple[int, int, int, int], str, float]] = {}
        new_active_plates: Dict[str, Tuple[Tuple[int, int, int, int], str, float]] = dict(self.active_plates)
        frame_plates: Dict[str, Tuple[Tuple[int, int, int, int], str, float]] = {}  # found in THIS frame

        zone = self.lane_zone
        for trk in tracked_vehicles:
            self.unread.seen(str(trk.track_id), not zone or zone_contains(zone, trk.bounding_box, frame_w, frame_h), now_m)
            new_active_vehicles[trk.track_id] = (trk.bounding_box, "Avto", 0.92)
            vehicle_obj = self.state_machine.update_vehicle(trk.track_id, trk.bounding_box)
            self.approach.update(str(trk.track_id), trk.bounding_box, time.monotonic())
            self.entry_watch.update(str(trk.track_id), trk.bounding_box, now_m)

            # 4. Detect License Plate inside vehicle crop
            plate_dets = self.plate_detector.detect_in_vehicle_crop(
                frame, trk.bounding_box, camera_id=self.camera_id
            )

            if plate_dets:
                best_plate = max(plate_dets, key=lambda p: p.confidence)

                # Too far (a car on the street, far behind in the queue): not
                # this lane's car yet — don't spend OCR on it.
                if self._too_far(best_plate.bbox):
                    continue

                # OCR on the plate with a small margin (the detector's box is
                # tight and cuts into the region code's frame), flattened first
                # when PLATE_RECTIFY is on. Whole-plate candidates are assembled
                # from the fragments; the first valid plate wins.
                read = read_plate(frame, best_plate.bbox, self.ocr_engine,
                                  mode=self.cfg.plate_rectify, focal_px=self.cfg.plate_focal_px,
                                  camera_id=self.camera_id,
                                  region_recovery=self.cfg.plate_region_recovery)

                if read.best is not None:
                    best_ocr, norm = read.best, read.norm
                    display_text = norm.normalized if norm.is_valid else best_ocr.text

                    # The detector's box is already tight around the plate. (The old
                    # OCR-based "tightening" scaled y but not x and drew the box
                    # shifted to the right.)
                    plate_box = best_plate.bbox

                    # Overlay shows every reading; only consensus emits events.
                    if norm.is_valid or len(display_text) >= 5:
                        new_active_plates[trk.track_id] = (plate_box, display_text, best_ocr.confidence)
                        frame_plates[trk.track_id] = (plate_box, display_text, best_ocr.confidence)
                    if len(display_text) >= 3:
                        bbox = best_plate.bbox
                        self.unread.read(str(trk.track_id), display_text, bbox, now_m,
                                         lambda f=frame, b=bbox: self._capture_images(f, b))

                    if norm.is_valid:
                        self.entry_watch.add_read(str(trk.track_id), norm.normalized, now_m)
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
                        allowed, why = (True, None)
                        if self.lane_zone and not zone_contains(self.lane_zone, trk.bounding_box, frame_w, frame_h):
                            allowed, why = False, "zona tashqarisida"
                        elif self._approach_guard_on():
                            allowed, why = self.approach.check(
                                str(trk.track_id), float(best_plate.bbox[3] - best_plate.bbox[1]), time.monotonic())
                        if not allowed:
                            self.unread.held(str(trk.track_id), why)
                            if trk.track_id not in self._held_logged:
                                self._held_logged.add(trk.track_id)
                                logger.info(f"[{self.camera_id}] {result.plate_number} yuborilmadi: {why}")
                            continue
                        self.emitted_tracks.add(trk.track_id)
                        self.unread.sent(str(trk.track_id))
                        self._note_reported(result.plate_number, trk.bounding_box)
                        line = self.confirm_line  # once: set_geometry may change it meanwhile
                        if line and str(self.camera_direction).lower() == "entry":
                            line_px = [(x * frame_w, y * frame_h) for x, y in line]
                            self.entry_watch.begin(str(trk.track_id), result.plate_number,
                                                   trk.bounding_box, line_px, frame_w, frame_h, now_m)
                        event = ParkingEvent(
                            camera_id=self.camera_id,
                            direction=self.camera_direction,
                            plate_number=result.plate_number,
                            confidence=result.confidence,
                            track_id=str(trk.track_id),
                            sample_count=result.sample_count,
                            plate_snapshot_base64=self._plate_b64(frame, best_plate.bbox),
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
        self.approach.retain(str(t) for t in current_ids)
        for plate, code in self.entry_watch.sweep(now_m):
            self._report_abandoned(plate, code)
        self._follow_stuck([trk.bounding_box for trk in tracked_vehicles], frame_w, frame_h, now_m)
        for car in self.unread.sweep([str(t) for t in current_ids], now_m, bool(self.lane_zone)):
            self._report_unread(car, now_m)
        for tid in list(self._rereads_done):  # copy: the event loop adds to it
            if tid not in current_ids:
                self._rereads_done.pop(tid, None)
        self._held_logged &= current_ids

        self.active_vehicles = new_active_vehicles
        self.active_plates = new_active_plates
        self._plate_in_view = self._reported_car_in_view(tracked_vehicles)
        # The frame these boxes were computed on: the stream draws boxes on THIS
        # frame while vehicles are present, so they never lag behind the car.
        self._ai_snapshot = (frame, dict(new_active_vehicles), frame_plates, time.time())

    def set_geometry(self, zone_raw, line_raw) -> None:
        """Zone / confirm line from the backend's camera list (every sync)."""
        zone, line = parse_points(zone_raw), parse_points(line_raw)
        if len(zone) < 3:
            zone = []
        if len(line) != 2:
            line = []
        if zone != self.lane_zone or line != self.confirm_line:
            has_line = "bor" if line else "yo'q"
            logger.info(f"[{self.camera_id}] zona: {len(zone)} nuqta, tasdiqlash chizig'i: {has_line}")
        self.lane_zone, self.confirm_line = zone, line

    def _confirm_line_on(self) -> bool:
        return bool(self.confirm_line) and str(self.camera_direction).lower() == "entry"

    def _apply_rereads(self) -> None:
        """AI thread: let each track the backend had no session for be
        confirmed and sent again, without its rejected plate."""
        while self._reread:
            track_id, plate = self._reread.popitem()
            self.emitted_tracks.discard(track_id)
            self.consensus.reject_and_reset(track_id, plate)

    @staticmethod
    def _capture_images(frame: np.ndarray, bbox):
        """(frame scaled to CAPTURE_MAX_WIDTH, plate crop) for a capture."""
        h, w = frame.shape[:2]
        small = frame
        if w > CAPTURE_MAX_WIDTH:
            small = cv2.resize(frame, (CAPTURE_MAX_WIDTH, int(h * CAPTURE_MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
        else:
            small = frame.copy()
        return small, plate_ocr_crop(frame, bbox, pad_x=0.15, pad_y=0.30)

    @staticmethod
    def _plate_b64(frame: np.ndarray, bbox) -> Optional[str]:
        """The plate crop sent with a read (camera captures page)."""
        try:
            return encode_image_to_base64(plate_ocr_crop(frame, bbox, pad_x=0.15, pad_y=0.30), quality=85)
        except Exception:
            return None

    def _recently_sent(self, texts, now: float) -> bool:
        """One of the texts is (close to) a plate sent in the last minute."""
        recent = [p for p, t in list(self._sent_plates.items()) if now - t < SENT_PLATE_MEMORY_S]
        for text in texts:
            n = normalize_plate(text)
            cand = n.normalized if n.is_valid else text
            if any(_edits(cand, p) <= 2 for p in recent):
                return True
        return False

    def _report_unread(self, car: UnreadCar, now: float) -> None:
        """AI thread: a car whose plate was never read has left — one
        capture for the admin's camera captures page."""
        texts = [t for t, _ in car.reads.most_common()]
        if self._recently_sent(texts, now) or now - self._last_unread_capture < UNREAD_CAPTURE_MIN_INTERVAL_S:
            return
        send = getattr(self.backend, "send_capture", None)
        loop = getattr(self, "_loop", None)
        if send is None or loop is None or not loop.is_running():
            return
        self._last_unread_capture = now
        try:
            payload = {
                "camera_id": self.camera_id,
                "at": datetime.now(timezone.utc).isoformat(),
                "raw_reads": [{"text": t, "count": c} for t, c in car.reads.most_common(10)],
                "reason": car.reason,
                "snapshot_base64": encode_image_to_base64(car.image, quality=70),
                "plate_snapshot_base64": encode_image_to_base64(car.plate_image, quality=85)
                if car.plate_image is not None and car.plate_image.size else None,
            }
        except Exception as e:
            logger.warning(f"[{self.camera_id}] o'qilmagan mashina kadri tayyorlanmadi: {e}")
            return
        logger.info(f"[{self.camera_id}] raqami o'qilmagan mashina kadri yuborilmoqda ({', '.join(texts[:3])})")
        fut = asyncio.run_coroutine_threadsafe(send(payload), loop)
        fut.add_done_callback(self._log_dispatch_error)

    def _is_exit(self) -> bool:
        return str(self.camera_direction).lower() == "exit"

    def _maybe_follow_open(self, event: ParkingEvent, result) -> None:
        """Event loop: the exit barrier was opened for this read — follow the
        car in case it is still standing there afterwards. Any other answer
        to a resend (a QR to pay, another car's QR up, an error) ends it."""
        if result is None or not self._is_exit():
            if event.resend:
                self._stuck_stop.append(event.plate_number)
            return
        plate = result.session_plate or event.plate_number
        if result.barrier_opened:
            if not event.resend:
                self._stuck_add.append((event.plate_number, plate))
        elif event.resend:
            self._stuck_stop.append(event.plate_number)

    def _follow_stuck(self, boxes, frame_w: int, frame_h: int, now: float) -> None:
        """AI thread: apply the event loop's adds / stops, follow the cars and
        send again the ones still standing at the barrier."""
        while self._stuck_stop:
            self.stuck_exit.stop(self._stuck_stop.pop())
        while self._stuck_add:
            read, plate = self._stuck_add.pop()
            box = next((r["bbox"] for r in self._reported_cars if r["plate"] == read), None)
            if box is not None:
                self.stuck_exit.add(plate, box, now)
        zone = self.lane_zone
        in_lane = (lambda b: zone_contains(zone, b, frame_w, frame_h)) if zone else None
        for plate in self.stuck_exit.update(boxes, now, in_lane):
            self._resend_stuck(plate)

    def _resend_stuck(self, plate: str) -> None:
        """AI thread: send a car that stands at the barrier after its open
        again (no dedup, one attempt, never queued: late, it would open the
        barrier for whoever stands there then)."""
        logger.info(f"[{self.camera_id}] {plate} shlagbaum ochilgandan keyin ham turibdi — qayta yuborilmoqda")
        loop = getattr(self, "_loop", None)
        if loop is None or not loop.is_running():
            return
        event = ParkingEvent(camera_id=self.camera_id, direction=self.camera_direction,
                             plate_number=plate, confidence=1.0, resend=True)

        async def send():
            self.dedup.record_event(event.camera_id, event.direction, plate)
            result = await self.backend.send_once(event)
            self._maybe_follow_open(event, result)

        fut = asyncio.run_coroutine_threadsafe(send(), loop)
        fut.add_done_callback(self._log_dispatch_error)

    def _maybe_watch(self, event: ParkingEvent, result) -> None:
        """Event loop: the entry barrier opened for a new session — follow
        the car against the confirm line (an agent that queued the event
        offline answers without it: not watched)."""
        if result is None or not event.track_id or not self._confirm_line_on():
            return
        if getattr(result, "new_session", False) and result.barrier_opened and result.session_code:
            self.entry_watch.arm(str(event.track_id), result.session_code)

    def _report_abandoned(self, plate: str, session_code: str) -> None:
        """AI thread: a car drove back from the entry barrier."""
        logger.info(f"[{self.camera_id}] {plate} kirmadi — shlagbaumdan qaytib ketdi, sessiya {session_code} bekor qilinadi")
        loop = getattr(self, "_loop", None)
        if loop is None or not loop.is_running():
            return
        at = datetime.now(timezone.utc).isoformat()

        async def send():
            ok = await self.backend.entry_abandoned(self.camera_id, session_code, plate, at)
            if ok:
                # The car may come straight back: it is a new arrival, not a duplicate.
                self.dedup.forget(self.camera_id, self.camera_direction, plate)
            logger.info(f"[{self.camera_id}] {plate}: sessiya {session_code} "
                        + {True: "bekor qilindi", False: "backend qoldirdi", None: "xabar yuborilmadi"}[ok])

        fut = asyncio.run_coroutine_threadsafe(send(), loop)
        fut.add_done_callback(self._log_dispatch_error)

    def _maybe_reread(self, event: ParkingEvent, result) -> None:
        """Event loop: the backend answered "entry not recorded" for an exit
        read. A different read of the same car may find its session."""
        if result is None or not getattr(result, "no_session", False):
            return
        if str(self.camera_direction).lower() != "exit" or not event.track_id:
            return
        done = self._rereads_done.get(event.track_id, 0)
        if done >= NO_SESSION_REREADS:
            return
        self._rereads_done[event.track_id] = done + 1
        self._reread[event.track_id] = event.plate_number
        logger.info(f"[{self.camera_id}] {event.plate_number}: sessiya topilmadi — mashina qayta o'qiladi ({done + 1}/{NO_SESSION_REREADS})")

    def _note_reported(self, plate: str, bbox) -> None:
        """A read was sent: this car now holds the lane (for lane-clear). The
        same plate sent again keeps its first time, so the hold cap can't be
        renewed by a car that keeps being re-read."""
        for r in self._reported_cars:
            if r["plate"] == plate:
                r["bbox"] = bbox
                return
        self._reported_cars.append({"plate": plate, "bbox": bbox, "since": time.monotonic()})

    def _reported_car_in_view(self, tracked_vehicles) -> bool:
        """The lane is taken while a car whose read was sent to the backend is
        still in view. Any plate in the frame used to count: at the exit the
        plates of cars parked in view were found ~3 times a second, so the lane
        never looked clear and an unpaid QR stayed up for the full 15 min after
        the car had gone (2026-12-07).

        The car is followed by position (IoU with its last box), not by track
        id: at night the detector drops a car for a frame or the tracker gives
        it a new id, and the unpaid car at the barrier must not lose its QR for
        that. A reported car counts for at most REPORTED_CAR_HOLD_S, the
        backend's own fallback, so a parked car read once can't hold the lane
        for good."""
        now = time.monotonic()
        self._reported_cars = [r for r in self._reported_cars if now - r["since"] < REPORTED_CAR_HOLD_S]
        seen = False
        for r in self._reported_cars:
            best, best_iou = None, 0.0
            for trk in tracked_vehicles:
                iou = compute_iou(r["bbox"], trk.bounding_box)
                if iou > best_iou:
                    best, best_iou = trk, iou
            if best is not None and best_iou >= REPORTED_CAR_MIN_IOU:
                r["bbox"] = best.bounding_box  # follow it as it moves
                seen = True
        return seen

    def _approach_guard_on(self) -> bool:
        """APPROACH_GUARD for this lane now (the direction can change from the
        admin panel at run time; it comes upper-case from the backend)."""
        mode = str(self.cfg.approach_guard or "entry").lower()
        return mode == "both" or (mode == "entry" and str(self.camera_direction).lower() == "entry")

    def _too_far(self, plate_bbox) -> bool:
        """Plate farther than MAX_PLATE_DISTANCE_M (box height is a little
        taller than the plate, so this errs on the near side)."""
        limit, focal = self.cfg.max_plate_distance_m, self.cfg.plate_focal_px
        if limit <= 0 or focal <= 0:
            return False
        d = distance_m(float(plate_bbox[3] - plate_bbox[1]), focal)
        return d is not None and d > limit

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
        self._sent_plates[event.plate_number] = time.monotonic()
        if len(self._sent_plates) > 200:
            cut = time.monotonic() - SENT_PLATE_MEMORY_S
            self._sent_plates = {p: t for p, t in self._sent_plates.items() if t >= cut}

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
        result = await self.backend.send_event(event)
        self._maybe_reread(event, result)
        self._maybe_watch(event, result)
        self._maybe_follow_open(event, result)
