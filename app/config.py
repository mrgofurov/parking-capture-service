import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Environment
    app_env: str = Field(default="production", alias="APP_ENV")
    service_port: int = Field(default=8086, alias="SERVICE_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Camera Configuration
    camera_id: str = Field(default="entry-01", alias="CAMERA_ID")
    camera_name: str = Field(default="Entry Camera 01", alias="CAMERA_NAME")
    camera_direction: str = Field(default="entry", alias="CAMERA_DIRECTION")  # "entry" or "exit"
    parking_id: str = Field(default="main-parking", alias="PARKING_ID")

    # Video Source ("rtsp" or "file")
    video_source: str = Field(default="rtsp", alias="VIDEO_SOURCE")
    rtsp_url: str = Field(default="", alias="RTSP_URL")
    video_file: str = Field(default="", alias="VIDEO_FILE")
    target_fps: int = Field(default=10, alias="TARGET_FPS")
    max_frame_queue: int = Field(default=50, alias="MAX_FRAME_QUEUE")

    # Synthetic / Replay Mode
    synthetic_mode: bool = Field(default=False, alias="SYNTHETIC_MODE")

    # ROI (Region of Interest)
    roi_enabled: bool = Field(default=False, alias="ROI_ENABLED")
    roi_x1: int = Field(default=0, alias="ROI_X1")
    roi_y1: int = Field(default=0, alias="ROI_Y1")
    roi_x2: int = Field(default=1920, alias="ROI_X2")
    roi_y2: int = Field(default=1080, alias="ROI_Y2")

    # Vision & Models
    vehicle_model: str = Field(default="yolov8n.pt", alias="VEHICLE_MODEL")
    plate_model: str = Field(default="models/plate-yolov11n.onnx", alias="PLATE_MODEL")
    vehicle_confidence: float = Field(default=0.40, alias="VEHICLE_CONFIDENCE")
    plate_confidence: float = Field(default=0.35, alias="PLATE_CONFIDENCE")
    ocr_min_confidence: float = Field(default=0.60, alias="OCR_MIN_CONFIDENCE")
    # Plate OCR: "paddle" = PaddleOCR text recognizer on the whole plate (best
    # on real Uzbek plates), "easyocr" = the older EasyOCR reader.
    ocr_engine: str = Field(default="paddle", alias="OCR_ENGINE")
    # PP-OCRv6_small_rec: same plates read as medium (98.9% of 456 snapshot
    # crops, the normalizer fixes its "G1" region reads) in ~15 ms instead of
    # ~270 ms per plate on CPU. More threads made it slower (oneDNN overhead
    # on such small inputs); keep 1.
    ocr_rec_model: str = Field(default="PP-OCRv6_small_rec", alias="OCR_REC_MODEL")
    ocr_cpu_threads: int = Field(default=1, alias="OCR_CPU_THREADS")

    # Plate Quality & Cropping
    min_plate_width: int = Field(default=80, alias="MIN_PLATE_WIDTH")
    min_plate_height: int = Field(default=20, alias="MIN_PLATE_HEIGHT")
    min_sharpness_score: float = Field(default=25.0, alias="MIN_SHARPNESS_SCORE")
    ocr_interval_ms: int = Field(default=200, alias="OCR_INTERVAL_MS")
    # Plate perspective rectification before OCR (side-on cars): off | on |
    # fallback (OCR the flat plate; if that is not a valid plate, the raw crop) |
    # dual (angled plates: OCR both, accept only what is safe — see plate_read.combine_reads).
    plate_rectify: str = Field(default="off", alias="PLATE_RECTIFY")
    # Distance from the plate: focal length of the lane camera in pixels
    # (scripts/calibrate_distance.py); 0 = unknown, no metres. Plates farther
    # than MAX_PLATE_DISTANCE_M are not read (cars on the street, far behind).
    plate_focal_px: float = Field(default=0.0, alias="PLATE_FOCAL_PX")
    max_plate_distance_m: float = Field(default=0.0, alias="MAX_PLATE_DISTANCE_M")
    # A read whose region code was dropped ("1L032DB") gets the region from
    # its own box, cross-checked (app/vision/region_recovery.py). PaddleOCR
    # recognizer only.
    plate_region_recovery: bool = Field(default=False, alias="PLATE_REGION_RECOVERY")
    # Cars passing on the road must not open the barrier (app/parking/approach.py):
    # entry (default) | both | off. A plate is sent only when it is at least
    # APPROACH_NEAR_PLATE_PX tall, or the car grew APPROACH_MIN_GROWTH taller
    # since first seen and is not moving sideways (APPROACH_MAX_LATERAL of its
    # width in the last second).
    approach_guard: str = Field(default="entry", alias="APPROACH_GUARD")
    approach_near_plate_px: float = Field(default=28.0, alias="APPROACH_NEAR_PLATE_PX")
    approach_min_growth: float = Field(default=0.25, alias="APPROACH_MIN_GROWTH")
    approach_max_lateral: float = Field(default=0.5, alias="APPROACH_MAX_LATERAL")
    # Entry confirm line drawn in the admin panel (app/parking/lane_geometry.py):
    # after the barrier opened for a new session the car is followed up to
    # ENTRY_WATCH_SECONDS; it is reported as "did not enter" only if it drove
    # back at least ENTRY_RETREAT_MIN (fraction of the frame height) from its
    # closest point to the line, its box shrank, and its plate was read again.
    entry_watch_seconds: float = Field(default=90.0, alias="ENTRY_WATCH_SECONDS")
    entry_retreat_min: float = Field(default=0.10, alias="ENTRY_RETREAT_MIN")

    # Multi-Frame Consensus & Tracking
    min_consensus_count: int = Field(default=2, alias="MIN_CONSENSUS_COUNT")
    min_final_confidence: float = Field(default=0.78, alias="MIN_FINAL_CONFIDENCE")
    track_timeout_seconds: float = Field(default=5.0, alias="TRACK_TIMEOUT_SECONDS")
    tracker_type: str = Field(default="bytetrack", alias="TRACKER_TYPE")  # "bytetrack" or "botsort"

    # Event Generation & Deduplication
    event_cooldown_seconds: int = Field(default=60, alias="EVENT_COOLDOWN_SECONDS")
    # No plate seen on a lane for this long after a car was there: tell the
    # backend the car has left (an unpaid QR on the exit monitor goes away).
    lane_clear_seconds: int = Field(default=10, alias="LANE_CLEAR_SECONDS")
    # Exit: a car the backend let out (barrier opened) that still stands in the
    # same place this long is sent again (resend) and the barrier is opened
    # again, at most STUCK_RESEND_MAX times (app/parking/stuck_exit.py). Longer
    # than the backend's 12 s debounce; 0 turns it off.
    stuck_resend_seconds: float = Field(default=15.0, alias="STUCK_RESEND_SECONDS")
    stuck_resend_max: int = Field(default=3, alias="STUCK_RESEND_MAX")
    storage_best_frame: bool = Field(default=True, alias="STORAGE_BEST_FRAME")
    upload_dir: str = Field(default="./snapshots", alias="UPLOAD_DIR")
    capture_retention_days: int = Field(default=7, alias="CAPTURE_RETENTION_DAYS")

    # Backend Integration
    backend_url: str = Field(default="http://localhost:8085", alias="BACKEND_URL")
    backend_event_path: str = Field(default="/api/v1/anpr/event", alias="BACKEND_EVENT_PATH")
    backend_token: Optional[str] = Field(default="", alias="BACKEND_TOKEN")
    backend_timeout_seconds: float = Field(default=4.0, alias="BACKEND_TIMEOUT_SECONDS")
    backend_max_retries: int = Field(default=3, alias="BACKEND_MAX_RETRIES")
    backend_queue_size: int = Field(default=200, alias="BACKEND_QUEUE_SIZE")
    # Read lane cameras (RTSP URL, login) from the backend's admin settings
    # every N seconds; 0 = only env / test videos.
    camera_sync_seconds: int = Field(default=30, alias="CAMERA_SYNC_SECONDS")
    # Play test-videos/ on lanes the backend has no camera for. Turn off next
    # to real barriers: plates from a demo video would reach the backend.
    use_test_videos: bool = Field(default=True, alias="USE_TEST_VIDEOS")

    # Redis (Optional)
    redis_url: Optional[str] = Field(default=None, alias="REDIS_URL")


settings = Settings()
