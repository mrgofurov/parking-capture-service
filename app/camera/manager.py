import asyncio
import glob
import os
from typing import Any, Dict, List, Optional, Tuple
from app.backend.client import BackendClient
from app.camera.backend_sync import by_code, fetch_backend_cameras, mask_url
from app.camera.file import FileCameraStream
from app.camera.rtsp import RTSPCameraStream
from app.config import Settings
from app.utils.logging import logger
from app.vision.detector import VehicleDetector
from app.vision.ocr import get_ocr_engine
from app.vision.pipeline import VisionPipeline
from app.vision.plate_detector import LicensePlateDetector


class CameraManager:
    """
    Orchestrates multiple camera pipelines (e.g. Entry Lane and Exit Lane).
    Shares AI models (YOLO & OCR) across pipelines for maximum efficiency.
    Supports dynamic video switching from test-videos/ folder or RTSP sources.
    """

    def __init__(self, config: Settings, backend_client: BackendClient, videos_dir: Optional[str] = None):
        self.cfg = config
        self.backend = backend_client

        # Discover test videos directory
        if videos_dir and os.path.exists(videos_dir):
            self.videos_dir = videos_dir
        else:
            candidates = [
                os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../test-videos")),
                "/home/murtazo/projects/smart-parking/test-videos",
                "./test-videos",
                "../test-videos",
            ]
            self.videos_dir = next((c for c in candidates if os.path.exists(c)), "./test-videos")

        # Load shared models once in memory
        logger.info("CameraManager: Loading shared AI models...")
        self.vehicle_detector = VehicleDetector(
            model_path=config.vehicle_model,
            confidence_threshold=config.vehicle_confidence,
        )
        self.plate_detector = LicensePlateDetector(
            model_path=config.plate_model,
            confidence_threshold=config.plate_confidence,
        )
        self.ocr_engine = get_ocr_engine()
        logger.info("CameraManager: Shared AI models ready.")

        # Cameras configured in the admin panel (code -> {rtsp_url, name, ...}).
        # Read before the pipelines start: a lane the backend knows about goes
        # straight to its RTSP stream and never plays a test video (whose
        # plates would otherwise reach the backend and could open a real
        # barrier).
        self.backend_cams: Dict[str, Dict] = {}
        if config.camera_sync_seconds > 0:
            self.backend_cams = by_code(fetch_backend_cameras(config.backend_url, config.backend_token))
            if self.backend_cams:
                logger.info(f"Cameras from backend: {', '.join(sorted(self.backend_cams))}")

        # Pipelines registry: camera_id -> VisionPipeline
        self.pipelines: Dict[str, VisionPipeline] = {}
        self._init_default_cameras()

    def _get_default_videos(self) -> Tuple[str, str]:
        if not self.cfg.use_test_videos:
            return "", ""
        videos = sorted(glob.glob(os.path.join(self.videos_dir, "*.mp4")))
        entry_vid = ""
        exit_vid = ""
        if len(videos) > 0:
            entry_vid = videos[0]
            exit_vid = videos[min(3, len(videos) - 1)]
        return entry_vid, exit_vid

    def _stream_for(self, camera_id: str, video: str, fallback_rtsp: str):
        """Backend RTSP if configured, else the test video, else env RTSP_URL."""
        cam = self.backend_cams.get(camera_id)
        if cam:
            return RTSPCameraStream(camera_id, cam["rtsp_url"], self.cfg.target_fps), cam["rtsp_url"]
        if video:
            return FileCameraStream(camera_id=camera_id, file_path=video, target_fps=self.cfg.target_fps, loop=True), ""
        url = self.cfg.rtsp_url or fallback_rtsp
        return RTSPCameraStream(camera_id, url, self.cfg.target_fps), url

    def _init_default_cameras(self) -> None:
        entry_vid, exit_vid = self._get_default_videos()

        # Camera 1: Entry
        cam_entry_id = "cam-entry"
        stream_entry, entry_url = self._stream_for(cam_entry_id, entry_vid, "rtsp://localhost:554/entry")

        self.pipelines[cam_entry_id] = VisionPipeline(
            config=self.cfg,
            camera_stream=stream_entry,
            backend_client=self.backend,
            vehicle_detector=self.vehicle_detector,
            plate_detector=self.plate_detector,
            ocr_engine=self.ocr_engine,
            camera_id=cam_entry_id,
            camera_name=self.backend_cams.get(cam_entry_id, {}).get("name") or "Kirish Yo'lagi Kamerasi (Lane 1)",
            camera_direction=self._direction(cam_entry_id, "ENTRY"),
            current_video_file=mask_url(entry_url) if entry_url else os.path.basename(entry_vid),
        )
        self.pipelines[cam_entry_id].source_url = entry_url

        # Camera 2: Exit
        cam_exit_id = "cam-exit"
        stream_exit, exit_url = self._stream_for(cam_exit_id, exit_vid, "rtsp://localhost:554/exit")

        self.pipelines[cam_exit_id] = VisionPipeline(
            config=self.cfg,
            camera_stream=stream_exit,
            backend_client=self.backend,
            vehicle_detector=self.vehicle_detector,
            plate_detector=self.plate_detector,
            ocr_engine=self.ocr_engine,
            camera_id=cam_exit_id,
            camera_name=self.backend_cams.get(cam_exit_id, {}).get("name") or "Chiqish Yo'lagi Kamerasi (Lane 2)",
            camera_direction=self._direction(cam_exit_id, "EXIT"),
            current_video_file=mask_url(exit_url) if exit_url else os.path.basename(exit_vid),
        )
        self.pipelines[cam_exit_id].source_url = exit_url

        for code, pipeline in self.pipelines.items():
            cam = self.backend_cams.get(code)
            if cam:
                pipeline.set_geometry(cam.get("lane_zone"), cam.get("confirm_line"))

    def _direction(self, camera_id: str, default: str) -> str:
        """Lane direction from the admin panel, else the lane's default."""
        d = str(self.backend_cams.get(camera_id, {}).get("direction") or "").upper()
        return d if d in ("ENTRY", "EXIT") else default

    def apply_rtsp(self, camera_id: str, url: str, fps: Optional[int] = None) -> bool:
        """Point a lane at an RTSP stream (admin panel / config API)."""
        pipeline = self.pipelines.get(camera_id)
        if not pipeline:
            return False
        pipeline.stream.stop()
        stream = RTSPCameraStream(camera_id=camera_id, rtsp_url=url, target_fps=fps or self.cfg.target_fps)
        stream.start()
        pipeline.stream = stream
        pipeline.source_url = url
        pipeline.current_video_file = mask_url(url)
        logger.info(f"Camera {camera_id} -> {mask_url(url)}")
        return True

    async def sync_loop(self) -> None:
        """Follow camera changes made in the admin panel."""
        interval = self.cfg.camera_sync_seconds
        warned = set()
        while True:
            await asyncio.sleep(interval)
            cams = await asyncio.to_thread(fetch_backend_cameras, self.cfg.backend_url, self.cfg.backend_token)
            if cams is None:
                continue
            for code, cam in by_code(cams).items():
                pipeline = self.pipelines.get(code)
                if pipeline is None:
                    if code not in warned:
                        logger.warning(f"Backend camera '{code}' has no lane here (lanes: {', '.join(self.pipelines)})")
                        warned.add(code)
                    continue
                if cam.get("name"):
                    pipeline.camera_name = cam["name"]
                direction = str(cam.get("direction") or "").upper()
                if direction in ("ENTRY", "EXIT") and pipeline.camera_direction != direction:
                    logger.info(f"Camera {code}: direction {pipeline.camera_direction} -> {direction}")
                    pipeline.camera_direction = direction
                    pipeline.state_machine.direction = direction
                pipeline.set_geometry(cam.get("lane_zone"), cam.get("confirm_line"))
                if getattr(pipeline, "source_url", "") != cam["rtsp_url"]:
                    self.apply_rtsp(code, cam["rtsp_url"])

    async def start_all(self) -> None:
        for cam_id, pipeline in self.pipelines.items():
            await pipeline.start()
        logger.info(f"CameraManager started {len(self.pipelines)} camera pipelines.")

    async def stop_all(self) -> None:
        for cam_id, pipeline in self.pipelines.items():
            await pipeline.stop()
        logger.info("CameraManager stopped all camera pipelines.")

    def get_pipeline(self, camera_id: str) -> Optional[VisionPipeline]:
        if camera_id in self.pipelines:
            return self.pipelines[camera_id]
        # Return entry pipeline by default if not found
        return self.pipelines.get("cam-entry")

    def list_available_videos(self) -> List[Dict[str, Any]]:
        videos = sorted(glob.glob(os.path.join(self.videos_dir, "*.mp4")))
        results = []
        for v in videos:
            name = os.path.basename(v)
            size_mb = round(os.path.getsize(v) / (1024 * 1024), 2)
            results.append({
                "filename": name,
                "full_path": v,
                "size_mb": size_mb,
            })
        return results

    def list_cameras_info(self) -> List[Dict[str, Any]]:
        cameras_info = []
        for cam_id, pipeline in self.pipelines.items():
            stream = pipeline.stream
            status = stream.status.value if stream else "OFFLINE"
            fps = stream.last_fps if stream else 0.0
            cameras_info.append({
                "id": pipeline.camera_id,
                "name": pipeline.camera_name,
                "direction": pipeline.camera_direction,
                "parking_id": self.cfg.parking_id,
                "status": status,
                "fps": round(fps, 1),
                "target_fps": pipeline.cfg.target_fps,
                "state": "ACTIVE" if status == "ONLINE" else "IDLE",
                "current_video": pipeline.current_video_file,
                "last_recognition": pipeline.last_confirmed_plate or "",
            })
        return cameras_info

    async def switch_video(self, camera_id: str, video_filename: str) -> bool:
        """Switch video file source for a specific camera pipeline."""
        pipeline = self.pipelines.get(camera_id)
        if not pipeline:
            return False

        full_path = os.path.join(self.videos_dir, video_filename)
        if not os.path.exists(full_path):
            logger.error(f"Video file not found for switch: {full_path}")
            return False

        # Stop old stream
        old_stream = pipeline.stream
        old_stream.stop()

        # Create new stream
        new_stream = FileCameraStream(
            camera_id=camera_id,
            file_path=full_path,
            target_fps=self.cfg.target_fps,
            loop=True,
        )
        new_stream.start()
        pipeline.stream = new_stream
        pipeline.current_video_file = video_filename
        logger.info(f"Camera {camera_id} switched video source to: {video_filename}")
        return True

