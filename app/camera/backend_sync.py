"""Camera settings from parking-backend.

The admin panel stores each lane camera (code, IP, RTSP port, login, stream)
in the backend; GET /api/v1/anpr/capture-cameras returns them with a ready
RTSP URL. The capture-service reads that list at start-up and every
CAMERA_SYNC_SECONDS, so a camera added or changed in the admin panel is used
without touching this service.
"""

import re
from typing import Dict, List, Optional

import httpx

from app.utils.logging import logger

_CREDS = re.compile(r"(rtsp://[^:/@]+:)[^@]*@")


def mask_url(url: str) -> str:
    """Hide the password in rtsp://user:pass@host URLs for logs and the API."""
    return _CREDS.sub(r"\1***@", url or "")


def fetch_backend_cameras(base_url: str, token: Optional[str], timeout: float = 3.0) -> Optional[List[Dict]]:
    """Capture cameras configured in the backend, or None if it is unreachable."""
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/v1/anpr/capture-cameras", headers=headers, timeout=timeout)
    except Exception as exc:  # backend down / not started yet
        logger.warning(f"Backend camera list unavailable: {exc}")
        return None
    if resp.status_code != 200:
        logger.warning(f"Backend camera list: HTTP {resp.status_code}")
        return None
    data = resp.json().get("data") or []
    return [c for c in data if c.get("code")]


def by_code(cameras: Optional[List[Dict]]) -> Dict[str, Dict]:
    return {c["code"]: c for c in (cameras or []) if c.get("rtsp_url")}
