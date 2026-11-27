import numpy as np

from app.vision.preprocessing import plate_ocr_crop


def test_margin_and_border():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    crop = plate_ocr_crop(frame, (50, 40, 150, 60))  # 100x20 plate
    assert crop.shape[:2] == (24, 108)
    # at the frame edge the missing margin is filled, size stays the same
    edge = plate_ocr_crop(frame, (0, 0, 100, 20))
    assert edge.shape[:2] == (24, 108)
