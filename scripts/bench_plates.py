"""Plate-reading benchmark on local photos and videos.

Runs the live code path over a folder of test media and reports accuracy and
latency, so a vision change (new plate model, OCR, rectification, distance
gate) can be compared before/after on the same data.

    PYTHONPATH=.venv/lib/python3.12/site-packages ~/.local/bin/python3.12 \
        -m scripts.bench_plates --data testdata --out bench_out [--labels testdata/labels.csv]

Images: vehicle YOLO -> plate detector -> OCR -> assemble -> normalizer, one
frame, per-stage latency. Videos: `VisionPipeline._process_ai_sync` (tracker,
consensus, everything the live lane does) fed like a live camera: after each
processed frame the next one is the frame the stream would show by then, so
slow processing skips frames exactly as on the edge PC.

labels.csv (human-verified ground truth): `file,plates,notes` — `file` relative
to --data, `plates` the expected plate(s), `;`-separated for a video with
several cars, empty when there is no readable plate. Files without a label
row are reported as "unlabeled" and listed in `<out>/labels_todo.csv` with the
prediction prefilled and a crop in `<out>/crops/` for checking.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".ts"}


def pct(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def norm_label(text: str) -> str:
    return "".join(ch for ch in text.upper() if ch.isalnum())


TAGS: Dict[str, List[str]] = {}  # file -> ["angle:strong", "night", ...] from labels.csv extra columns


def load_labels(path: Optional[Path]) -> Dict[str, List[str]]:
    labels: Dict[str, List[str]] = {}
    if not path or not path.exists():
        return labels
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = (row.get("file") or "").strip()
            if not name:
                continue
            plates = [norm_label(p) for p in (row.get("plates") or "").split(";") if norm_label(p)]
            labels[name] = plates
            tags = [f"angle:{row['angle']}"] if row.get("angle") else []
            tags += [f"type:{row['plate_type']}"] if row.get("plate_type") else []
            tags += [c for c in (row.get("conditions") or "").split(";") if c]
            TAGS[name] = tags
    return labels


@dataclass
class ImageResult:
    file: str
    pred: str = ""
    valid: bool = False
    raw: str = ""
    ocr_conf: float = 0.0
    plate_conf: float = 0.0
    plate_w: int = 0
    plate_h: int = 0
    sharpness: float = 0.0
    vehicles: int = 0
    rectified: bool = False
    corners: bool = False
    region_recovered: bool = False
    height_px: float = 0.0
    dist_m: Optional[float] = None
    t_vehicle: float = 0.0
    t_plate: float = 0.0
    t_ocr: float = 0.0
    t_total: float = 0.0
    crop: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class VideoResult:
    file: str
    confirmed: List[str]
    first_confirm_s: List[float]
    frames_total: int
    frames_processed: int
    fps: float
    proc_ms: List[float]


class Bench:
    def __init__(self, vehicle_model: Optional[str], plate_model: Optional[str], rectify: str = "off",
                 focal_px: float = 0.0, region_recovery: bool = False):
        from app.config import Settings
        from app.vision.detector import VehicleDetector
        from app.vision.ocr import get_ocr_engine
        from app.vision.plate_detector import LicensePlateDetector

        self.cfg = Settings()
        if vehicle_model:
            self.cfg.vehicle_model = vehicle_model
        if plate_model:
            self.cfg.plate_model = plate_model
        self.cfg.plate_rectify = rectify
        self.cfg.plate_focal_px = focal_px
        self.cfg.plate_region_recovery = region_recovery
        self.vehicle = VehicleDetector(model_path=self.cfg.vehicle_model, confidence_threshold=self.cfg.vehicle_confidence)
        self.plate = LicensePlateDetector(model_path=self.cfg.plate_model, confidence_threshold=self.cfg.plate_confidence)
        self.ocr = get_ocr_engine()

    # ---- single images -------------------------------------------------
    def read_image(self, name: str, frame: np.ndarray) -> ImageResult:
        from app.vision.preprocessing import plate_ocr_crop

        res = ImageResult(file=name)
        t0 = time.perf_counter()
        dets = self.vehicle.detect(frame, camera_id="bench")
        t1 = time.perf_counter()
        res.vehicles = len(dets)
        # No vehicle found (tight crop of a car / plate photo): try the whole frame.
        boxes = [d.bbox for d in dets] or [(0, 0, frame.shape[1], frame.shape[0])]
        plates = []
        for box in boxes:
            plates.extend(self.plate.detect_in_vehicle_crop(frame, box, camera_id="bench"))
        t2 = time.perf_counter()
        from app.vision.plate_read import read_plate

        best_norm = None
        if plates:
            best = max(plates, key=lambda p: p.confidence)
            x1, y1, x2, y2 = best.bbox
            res.plate_conf, res.plate_w, res.plate_h = float(best.confidence), x2 - x1, y2 - y1
            res.crop = plate_ocr_crop(frame, best.bbox)
            try:
                gray = cv2.cvtColor(best.crop, cv2.COLOR_BGR2GRAY)
                res.sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            except Exception:
                pass
            pr = read_plate(frame, best.bbox, self.ocr, mode=self.cfg.plate_rectify,
                            focal_px=self.cfg.plate_focal_px, camera_id="bench",
                            region_recovery=self.cfg.plate_region_recovery)
            res.region_recovered = pr.region_recovered
            res.rectified, res.corners, res.height_px, res.dist_m = pr.rectified, pr.corners_found, pr.plate_height_px, pr.distance_m
            if pr.best is not None:
                res.raw, res.ocr_conf = pr.best.text, float(pr.best.confidence)
                if pr.norm is not None and pr.norm.is_valid:
                    best_norm = pr.norm
        t3 = time.perf_counter()
        if best_norm is not None:
            res.valid, res.pred = True, best_norm.normalized
        res.t_vehicle, res.t_plate, res.t_ocr, res.t_total = (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3
        return res

    # ---- videos, like a live lane ----------------------------------------
    def read_video(self, name: str, path: Path, max_seconds: float) -> VideoResult:
        from app.vision.pipeline import VisionPipeline

        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        pipe = VisionPipeline(self.cfg, camera_stream=None, backend_client=None,
                              vehicle_detector=self.vehicle, plate_detector=self.plate, ocr_engine=self.ocr,
                              camera_id="bench", camera_direction="EXIT")
        pipe._loop = None  # no dispatch: confirmations are read from the pipeline state
        confirmed: List[str] = []
        first_s: List[float] = []
        proc: List[float] = []
        video_t = 0.0
        idx = -1
        seen_tracks: set = set()
        while True:
            target = int(video_t * fps)
            if total and target >= total:
                break
            frame = None
            while idx < target:
                ok, frame = cap.read()
                idx += 1
                if not ok:
                    frame = None
                    break
            if frame is None or (max_seconds and video_t > max_seconds):
                break
            t0 = time.perf_counter()
            pipe._process_ai_sync(frame)
            dt = time.perf_counter() - t0
            proc.append(dt * 1e3)
            for tid in pipe.emitted_tracks - seen_tracks:
                confirmed.append(pipe.last_confirmed_plate or "?")
                first_s.append(round(idx / fps, 2))
            seen_tracks = set(pipe.emitted_tracks)
            # the stream moved on while we were busy (at least one frame)
            video_t = max(video_t + dt, (idx + 1) / fps)
        cap.release()
        return VideoResult(name, confirmed, first_s, total, len(proc), fps, proc)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="folder with photos / videos (searched recursively)")
    ap.add_argument("--labels", type=Path, help="labels.csv (default: <data>/labels.csv)")
    ap.add_argument("--out", type=Path, default=Path("bench_out"))
    ap.add_argument("--vehicle-model", help="override VEHICLE_MODEL")
    ap.add_argument("--plate-model", help="override PLATE_MODEL")
    ap.add_argument("--rectify", default="off", choices=["off", "on", "fallback", "dual"], help="PLATE_RECTIFY variant")
    ap.add_argument("--region-recovery", action="store_true", help="PLATE_REGION_RECOVERY=true")
    ap.add_argument("--focal-px", type=float, default=0.0, help="PLATE_FOCAL_PX: report distance in metres")
    ap.add_argument("--max-video-seconds", type=float, default=0, help="stop each video after this many seconds")
    ap.add_argument("--filename-labels", action="store_true",
                    help="take the plate from names like *_01A123BC.jpg (snapshots/: UNVERIFIED, may be wrong reads)")
    args = ap.parse_args()

    labels = load_labels(args.labels or args.data / "labels.csv")
    files = sorted(p for p in args.data.rglob("*") if p.suffix.lower() in IMAGE_EXT | VIDEO_EXT)
    if not files:
        print(f"No photos/videos under {args.data}")
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "crops").mkdir(exist_ok=True)

    bench = Bench(args.vehicle_model, args.plate_model, args.rectify, args.focal_px, args.region_recovery)
    print(f"vehicle={bench.cfg.vehicle_model} plate={bench.cfg.plate_model} rectify={args.rectify} "
          f"region_recovery={args.region_recovery} files={len(files)}")
    # Warm-up: the first inference of each model is several times slower.
    first_img = next((cv2.imread(str(p)) for p in files if p.suffix.lower() in IMAGE_EXT), None)
    if first_img is not None:
        bench.read_image("warmup", first_img)
    unreadable: List[str] = []

    images: List[ImageResult] = []
    videos: List[VideoResult] = []
    for p in files:
        name = str(p.relative_to(args.data))
        if p.suffix.lower() in IMAGE_EXT:
            frame = cv2.imread(str(p))
            if frame is None:
                unreadable.append(name)
                continue
            r = bench.read_image(name, frame)
            images.append(r)
            if r.crop is not None and r.crop.size:
                cv2.imwrite(str(args.out / "crops" / (name.replace(os.sep, "__") + ".jpg")), r.crop)
            print(f"  {name}: {r.pred or '-'} ({r.raw}) {r.t_total:.0f} ms")
        else:
            v = bench.read_video(name, p, args.max_video_seconds)
            videos.append(v)
            print(f"  {name}: {v.confirmed or '-'} at {v.first_confirm_s} s, {v.frames_processed}/{v.frames_total} frames")

    def truth(name: str) -> Optional[List[str]]:
        if name in labels:
            return labels[name]
        if args.filename_labels and Path(name).suffix.lower() in IMAGE_EXT:
            stem = Path(name).stem.rsplit("_", 1)[-1]
            return [norm_label(stem)] if stem else None
        return None

    # ---- images: score ---------------------------------------------------
    exact = wrong = missed = unl = none_ok = invented = 0
    todo = []
    with (args.out / "images.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "truth", "pred", "verdict", "raw", "ocr_conf", "plate_conf", "plate_w", "plate_h",
                    "sharpness", "vehicles", "corners", "rectified", "region_recovered", "plate_height_px", "distance_m",
                    "ms_vehicle", "ms_plate", "ms_ocr", "ms_total"])
        for r in images:
            t = truth(r.file)
            if t is None:
                verdict = "unlabeled"
                unl += 1
                todo.append([r.file, r.pred, "image"])
            elif not t:
                # no fully legible plate: reading one anyway is an invented plate
                verdict = "invented" if r.valid else "ok-none"
                invented += r.valid
                none_ok += not r.valid
            elif r.valid and r.pred in t:
                verdict = "exact"
                exact += 1
            elif r.valid:
                verdict = "WRONG"
                wrong += 1
            else:
                verdict = "missed"
                missed += 1
            w.writerow([r.file, ";".join(t or []), r.pred, verdict, r.raw, f"{r.ocr_conf:.2f}", f"{r.plate_conf:.2f}",
                        r.plate_w, r.plate_h, f"{r.sharpness:.0f}", r.vehicles, int(r.corners), int(r.rectified), int(r.region_recovered),
                        f"{r.height_px:.1f}", "" if r.dist_m is None else f"{r.dist_m:.2f}", f"{r.t_vehicle:.1f}",
                        f"{r.t_plate:.1f}", f"{r.t_ocr:.1f}", f"{r.t_total:.1f}"])

    # ---- images: breakdown by label tags (angle, plate type, conditions) ----
    verdicts: Dict[str, str] = {}
    with (args.out / "images.csv").open() as f:
        for row in csv.DictReader(f):
            verdicts[row["file"]] = row["verdict"]
    breakdown: Dict[str, Dict[str, int]] = {}
    for name, v in verdicts.items():
        for tag in TAGS.get(name, []):
            b = breakdown.setdefault(tag, {"exact": 0, "WRONG": 0, "missed": 0, "ok-none": 0, "invented": 0})
            b[v] = b.get(v, 0) + 1

    # ---- videos: score ---------------------------------------------------
    v_ok = v_wrong = v_missed = v_unl = 0
    with (args.out / "videos.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "truth", "confirmed", "first_confirm_s", "matched", "wrong", "missed",
                    "frames_processed", "frames_total", "ms_median", "ms_p90"])
        for v in videos:
            t = truth(v.file)
            got = [norm_label(c) for c in v.confirmed]
            if t is None:
                v_unl += 1
                todo.append([v.file, ";".join(got), "video"])
                m = wr = mi = ""
            else:
                left = list(t)
                m = wr = 0
                for g in got:
                    if g in left:
                        left.remove(g)
                        m += 1
                    else:
                        wr += 1
                mi = len(left)
                v_ok, v_wrong, v_missed = v_ok + m, v_wrong + wr, v_missed + mi
            w.writerow([v.file, ";".join(t or []), ";".join(got), ";".join(map(str, v.first_confirm_s)), m, wr, mi,
                        v.frames_processed, v.frames_total, f"{pct(v.proc_ms, .5):.0f}", f"{pct(v.proc_ms, .9):.0f}"])

    if todo:
        with (args.out / "labels_todo.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "plates", "notes"])
            for name, pred, kind in todo:
                w.writerow([name, pred, f"{kind}: check/correct the prefilled prediction"])

    # ---- summary -----------------------------------------------------------
    tot = [r.t_total for r in images]
    print("\n== Images ==")
    if images and args.rectify != "off":
        print(f"plate corners found {sum(r.corners for r in images)}/{sum(r.plate_w > 0 for r in images)}, "
              f"read from the flattened plate {sum(r.rectified for r in images)}")
    if images and args.region_recovery:
        print(f"region code read from its own box {sum(r.region_recovered for r in images)}")
    print(f"exact {exact}  WRONG {wrong}  missed {missed}  | no legible plate: ok {none_ok}, INVENTED {invented}"
          f"  | unlabeled {unl}  (of {len(images)})"
          + (f"  unreadable files {len(unreadable)}" if unreadable else ""))
    if tot:
        for label, vals in (("vehicle", [r.t_vehicle for r in images]), ("plate", [r.t_plate for r in images]),
                            ("ocr", [r.t_ocr for r in images]), ("total", tot)):
            print(f"  {label:8s} median {statistics.median(vals):6.1f} ms   p90 {pct(vals, .9):6.1f} ms")
    if breakdown:
        print("  by label tag (exact / WRONG / missed; no-plate: ok / invented):")
        for tag in sorted(breakdown):
            b = breakdown[tag]
            print(f"    {tag:22s} {b['exact']:4d} / {b['WRONG']:3d} / {b['missed']:3d}    {b['ok-none']:3d} / {b['invented']:3d}")
    if videos:
        allp = [x for v in videos for x in v.proc_ms]
        print("== Videos (live-like) ==")
        print(f"cars matched {v_ok}  WRONG {v_wrong}  missed {v_missed}  unlabeled videos {v_unl}  (of {len(videos)})")
        print(f"  per processed frame: median {pct(allp, .5):.0f} ms  p90 {pct(allp, .9):.0f} ms")
    print(f"\nDetails: {args.out}/images.csv, {args.out}/videos.csv" + (f", to label: {args.out}/labels_todo.csv" if todo else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
