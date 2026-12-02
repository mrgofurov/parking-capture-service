---
paths:
  - "app/**/*.py"
  - "tests/**/*.py"
  - "scripts/**/*.py"
---
# Python code

- Python 3.11, type hints, pydantic v2 / pydantic-settings. Settings only through `app/config.py` (`settings`), never `os.environ` in new code.
- Blocking work (inference, OpenCV) runs in threads (`asyncio.to_thread`); schedule coroutines back with `asyncio.run_coroutine_threadsafe(…, self._loop)`. Keep references to created tasks and handle their errors.
- Models are loaded once in `CameraManager` and shared; `OCREngine` is a singleton.
- Logging via `app/utils/logging.py` (JSON). Mask URLs with `mask_url`. Add Prometheus metrics in `app/utils/metrics.py` for new stages.
- Tests: pytest, stub detectors with `SimpleNamespace`, build pipelines with `VisionPipeline.__new__` like existing tests. Every bug fix gets a test.
- Comments explain why, with measured numbers when performance is the reason.
