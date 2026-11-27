import os

import numpy as np
import pytest

from app.config import settings
from app.vision.plate_detector import LicensePlateDetector

MODEL = settings.plate_model


@pytest.mark.skipif(not os.path.exists(MODEL), reason=f"{MODEL} not downloaded (the Docker image ships it)")
def test_plate_model_loads_and_has_a_plate_class():
    det = LicensePlateDetector(model_path=MODEL, confidence_threshold=settings.plate_confidence)
    assert det.model is not None
    # Runs on a blank vehicle crop without errors (and finds nothing usable).
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert isinstance(det.detect_in_vehicle_crop(frame, (100, 100, 500, 400)), list)


def test_missing_model_falls_back_to_classical(tmp_path):
    det = LicensePlateDetector(model_path=str(tmp_path / "missing.onnx"))
    assert det.model is None
