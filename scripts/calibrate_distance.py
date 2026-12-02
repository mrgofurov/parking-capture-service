"""Calibrate a lane camera for plate distance (PLATE_FOCAL_PX).

Stand a car in front of the camera, measure the distance from the camera lens
to the front plate with a tape (metres), take a frame (or a snapshot from the
camera's web page) and run:

    PYTHONPATH=.venv/lib/python3.12/site-packages ~/.local/bin/python3.12 \
        -m scripts.calibrate_distance frame.jpg 4.5 [more.jpg 7.0 ...]

It finds the plate, measures its height in pixels (from the plate corners when
they are found, else the detector box) and prints the focal length in pixels.
Several images at different distances give a more reliable average; the spread
shows how good the estimate is. Put the result in PLATE_FOCAL_PX.
"""
from __future__ import annotations

import os
import statistics
import sys

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import cv2  # noqa: E402


def main(argv) -> int:
    if len(argv) < 2 or len(argv) % 2:
        print(__doc__)
        return 2
    from app.config import Settings
    from app.vision.detector import VehicleDetector
    from app.vision.distance import focal_from_measurement
    from app.vision.plate_detector import LicensePlateDetector
    from app.vision.preprocessing import plate_ocr_crop
    from app.vision.rectify import plate_pixel_height, rectify_plate

    cfg = Settings()
    veh = VehicleDetector(model_path=cfg.vehicle_model, confidence_threshold=cfg.vehicle_confidence)
    plates = LicensePlateDetector(model_path=cfg.plate_model, confidence_threshold=cfg.plate_confidence)
    focals = []
    for path, dist in zip(argv[0::2], argv[1::2]):
        frame = cv2.imread(path)
        if frame is None:
            print(f"{path}: cannot read")
            continue
        boxes = [d.bbox for d in veh.detect(frame)] or [(0, 0, frame.shape[1], frame.shape[0])]
        found = [p for b in boxes for p in plates.detect_in_vehicle_crop(frame, b)]
        if not found:
            print(f"{path}: no plate found")
            continue
        best = max(found, key=lambda p: p.confidence)
        rect = rectify_plate(plate_ocr_crop(frame, best.bbox))
        if rect.rectified:
            h, src = plate_pixel_height(rect.corners), "corners"
        else:
            h, src = float(best.bbox[3] - best.bbox[1]), "box"
        f = focal_from_measurement(h, float(dist))
        focals.append(f)
        print(f"{path}: plate height {h:.1f} px ({src}) at {float(dist):.2f} m -> f = {f:.0f} px")
    if not focals:
        return 1
    mean = statistics.mean(focals)
    spread = (statistics.pstdev(focals) / mean * 100) if len(focals) > 1 else 0.0
    print(f"\nPLATE_FOCAL_PX={mean:.0f}" + (f"   (spread ±{spread:.1f}% over {len(focals)} images)" if len(focals) > 1 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
