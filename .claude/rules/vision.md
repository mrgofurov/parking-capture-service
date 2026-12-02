---
paths:
  - "app/vision/**"
  - "app/parking/**"
  - "models/**"
---
# Vision pipeline

- Accuracy beats recall: a missed read is recovered by the next frame or the operator; a wrong plate charges the wrong car.
- Normalizer: formats individual / legal / special; known regions only (unless `PLATE_REGIONS`); max 2 positional corrections; a read missing its region is rejected; foreign plates must not look like misread Uzbek plates. Update `tests/test_normalizer.py` with every rule change.
- Consensus thresholds (`MIN_CONSENSUS_COUNT`, `MIN_FINAL_CONFIDENCE`) and dedup window are product decisions — change them only with benchmark evidence and the user's agreement.
- Any change to detection, OCR, assembly, normalizer or consensus requires `/benchmark` before/after numbers in the summary.
- Model files are gitignored; the Dockerfile downloads the plate model by pinned revision + sha256. The plate model is AGPL-3.0 — flag licensing for any new model.
