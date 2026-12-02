"""Distance from the camera to a vehicle, from its licence plate.

Pinhole camera: an object of real height H at distance Z appears h pixels tall,
h = f * H / Z, so Z = f * H / h. The plate is the one object of known size on
every car (Uzbek plate 520 x 112 mm). Its *height* is used, not its width: a car
arriving at an angle shrinks the plate's width by cos(yaw) but hardly its
height, so the height keeps the distance right for side-on cars.

f (focal length in pixels) is per camera and fixed for a fixed lens; get it
once with `scripts/calibrate_distance.py` (a car at a measured distance).
With f unknown (0), only relative closeness (plate pixel height) is available.
"""
from __future__ import annotations

from typing import Optional

PLATE_HEIGHT_M = 0.112


def distance_m(plate_height_px: float, focal_px: float) -> Optional[float]:
    """Metres to the plate, or None when it can't be computed."""
    if focal_px <= 0 or plate_height_px <= 1:
        return None
    return focal_px * PLATE_HEIGHT_M / plate_height_px


def focal_from_measurement(plate_height_px: float, known_distance_m: float) -> float:
    """f in pixels from one plate seen at a measured distance."""
    if plate_height_px <= 0 or known_distance_m <= 0:
        raise ValueError("plate height and distance must be positive")
    return plate_height_px * known_distance_m / PLATE_HEIGHT_M
