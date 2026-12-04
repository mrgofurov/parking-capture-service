import time
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.diagnostic import router


def client(age: float = 0.0, frame=np.full((720, 1280, 3), 90, np.uint8)) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    lane = SimpleNamespace(
        latest_frame=frame,
        stream=SimpleNamespace(last_frame_time=time.time() - age),
    )
    app.state.camera_manager = SimpleNamespace(pipelines={"cam-entry": lane})
    return TestClient(app)


def test_snapshot_is_scaled_to_width():
    res = client().get("/api/v1/cameras/cam-entry/snapshot?width=640")
    assert res.status_code == 200
    assert cv2.imdecode(np.frombuffer(res.content, np.uint8), 1).shape == (360, 640, 3)


def test_unknown_camera_does_not_get_another_lanes_picture():
    assert client().get("/api/v1/cameras/cam-exit/snapshot").status_code == 404


def test_frozen_camera_is_not_shown_as_live():
    assert client(age=30).get("/api/v1/cameras/cam-entry/snapshot").status_code == 503


def test_camera_that_never_sent_a_frame_is_not_unknown():
    assert client(frame=None).get("/api/v1/cameras/cam-entry/snapshot").status_code == 503
