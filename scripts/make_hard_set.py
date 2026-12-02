"""Make a "hard" test set from labelled frames: side angles and motion blur.

Real side-on / fast-car footage is the real test; until enough of it is
labelled, this stresses the same failure modes on frames whose plate is known:
each source frame is warped as if the camera looked at the car from the side
(a horizontal perspective squeeze around the plate) and/or smeared by
horizontal motion blur.

    python -m scripts.make_hard_set --src snapshots --labels bench_out/snapshots_labels.csv \
        --out bench_out/hard --per-plate 12

Writes the images and `<out>/labels.csv` for scripts/bench_plates.py.
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def side_angle(img: np.ndarray, strength: float, rng: random.Random) -> np.ndarray:
    """Perspective as if the camera were rotated sideways: one vertical edge of
    the image shrinks. strength 0..1 (0.35 ~ 30-35 deg of yaw on the plate)."""
    h, w = img.shape[:2]
    s = strength * h / 2
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    if rng.random() < 0.5:   # left side farther
        dst = np.float32([[0, s], [w, 0], [w, h], [0, h - s]])
    else:                    # right side farther
        dst = np.float32([[0, 0], [w, s], [w, h - s], [0, h]])
    # and the far side looks narrower
    squeeze = strength * w * 0.45
    if dst[0][1] > 0:
        dst[[0, 3], 0] += squeeze
    else:
        dst[[1, 2], 0] -= squeeze
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def motion_blur(img: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-plate", type=int, default=12, help="source frames per distinct plate")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    by_plate = defaultdict(list)
    with args.labels.open() as f:
        for row in csv.DictReader(f):
            if row["plates"]:
                by_plate[row["plates"]].append(row["file"])
    args.out.mkdir(parents=True, exist_ok=True)
    variants = [
        ("yaw25", lambda im: side_angle(im, 0.25, rng)),
        ("yaw40", lambda im: side_angle(im, 0.40, rng)),
        ("blur9", lambda im: motion_blur(im, 9, rng.uniform(-10, 10))),
        ("blur15", lambda im: motion_blur(im, 15, rng.uniform(-10, 10))),
        ("yaw30_blur11", lambda im: motion_blur(side_angle(im, 0.30, rng), 11, rng.uniform(-10, 10))),
    ]
    rows = []
    for plate, files in sorted(by_plate.items()):
        rng.shuffle(files)
        for name in files[: args.per_plate]:
            img = cv2.imread(str(args.src / name))
            if img is None:
                continue
            stem = Path(name).stem
            for tag, fn in variants:
                out_name = f"{plate}__{stem}__{tag}.jpg"
                cv2.imwrite(str(args.out / out_name), fn(img), [cv2.IMWRITE_JPEG_QUALITY, 90])
                rows.append([out_name, plate, tag])
    with (args.out / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "plates", "notes"])
        w.writerows(rows)
    print(f"{len(rows)} images in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
