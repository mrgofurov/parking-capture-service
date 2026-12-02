---
name: benchmark
description: Measure plate-reading accuracy and latency of parking-capture-service before and after a vision change, on saved snapshots and test videos.
---
# Benchmark

Goal: numbers, not impressions. Run the same measurement on the base commit and on the change.

1. **Accuracy on snapshots:** the saved crops/frames in `snapshots/` (filenames end in `_{PLATE}.jpg`, the confirmed plate). Run the live code path (detector → plate detector → OCR → assemble → normalizer) over them with a small script in the scratchpad and count exact matches, wrong plates (worst), and misses. Baseline (commit `c8f2b0b`): 453/456 exact.
2. **Latency:** per-frame median and p90 on the same set, single process, `OCR_CPU_THREADS=1`. Baseline: median ~151 ms, p90 ~280 ms.
3. **Videos:** `../test-videos/*.mp4` through the pipeline; confirmed plates per video. Note: `scripts/test_video.py` uses an older flow — prefer driving `VisionPipeline` code directly.
4. Report a before/after table: exact, wrong, missed, median ms, p90 ms. A change that adds any **wrong** plate is a regression even if total accuracy rises.
