---
name: verify
description: SDLC test step for parking-capture-service. Run after every change and before any commit.
---
# Verify

1. `python -m compileall -q app scripts` (CI gate).
2. `pytest tests/ -v` in the venv. `test_live_parking_backend_integration` needs a backend on :8085 — skip it with `-k "not live"` unless one is running.
3. New behaviour → new test; bug fix → a test that failed before.
4. Vision change → also run `/benchmark`.
5. Docker-affecting change → `docker build .` from a clean checkout state (no ignored files relied on).
Report commands and results verbatim on failure.
