# parking-capture-service

Python edge service that reads parking lane cameras over RTSP, detects vehicles and plates, reads Uzbek (and foreign) plates with OCR, confirms them over several frames and sends plate events to the backend.
Runs on the branch PC next to the device-agent (`BACKEND_URL=http://host.docker.internal:8090`). Backend: `../parking-backend`. System design: `../parking-backend/docs/HLD.md`; this service: `../parking-backend/docs/LLD.md` §9.

## Commands

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cp .env.example .env
python -m app.main                                   # :8086
pytest tests/ -v                                     # needs torch, ultralytics, paddle installed
python -m compileall -q app scripts                  # what CI runs
docker compose -f docker-compose.edge.yml up -d      # on the branch PC
```

## Architecture in 30 seconds

- `app/main.py` lifespan → `CameraManager` loads models once and runs two fixed lanes `cam-entry` / `cam-exit`; RTSP URLs come from the backend (`GET /api/v1/anpr/capture-cameras`, every `CAMERA_SYNC_SECONDS`).
- Per lane `VisionPipeline`: reader thread → stream loop (MJPEG) + AI worker (`asyncio.to_thread`): vehicle YOLO → IoU tracker → plate YOLO (ONNX, OpenCV fallback) → PaddleOCR `PP-OCRv6_small_rec` → assemble → normalizer → consensus → dedup (60 s sliding) → `POST /api/v1/anpr/event`; `POST /api/v1/anpr/lane-clear` when the car leaves.
- The backend decides everything else (sessions, payments, barriers). This service only reports plates.

## Rules that matter most

- **Never invent a plate.** Reject a read rather than guess a region or make more than 2 character swaps. A wrong plate bills the wrong car.
- **Demo videos must never reach a real barrier:** `USE_TEST_VIDEOS=false` on the edge PC.
- **Never log credentials:** RTSP URLs go through `mask_url`.
- Performance: keep `OMP_WAIT_POLICY=PASSIVE` (set in `app/__init__.py` before torch loads) and `OCR_CPU_THREADS=1`; models load once and are shared. Measure (`/benchmark`) before and after any vision change.
- New setting → `app/config.py` (alias) + `.env.example` + LLD §9.7.
- Payload changes must stay compatible with `ANPREventRequest` in `../parking-backend/internal/service/anpr_service.go`.
- Language: code, comments, docs, commits in English; log/API messages for operators may be Uzbek like the surrounding code.

Path rules: `.claude/rules/`. Skills: `/plan-change`, `/verify`, `/benchmark`, `/release-edge`. Agents: `vision-reviewer`, `code-reviewer`.

## Development life cycle

1. **Plan** — `/plan-change`: requirement, pipeline stage(s) touched, accuracy/latency risk, payload/backend impact.
2. **Design** — for normalizer/consensus/OCR changes get the `vision-reviewer` agent's opinion first; prefer config over code when possible.
3. **Implement** — follow `.claude/rules/`.
4. **Test** — `/verify` (pytest), and `/benchmark` for any vision change (accuracy on saved snapshots + per-frame latency, before vs after).
5. **Review** — `code-reviewer` on the diff.
6. **Release** — VPS copy: push to `master` (CI deploys). Branch PC: `/release-edge` (manual). Only when asked.
7. **Operate** — on the PC: `docker logs parking_capture_service`, `GET /api/v1/cameras`, `/metrics`; plates missing → check camera IP/port 554 in the admin panel and the agent's `/health`.

## Git

Default branch `master`. Commit/push only when asked. Imperative subject, why in the body. Never commit `.env`, `snapshots/`, `*.pt`, `*.onnx`, `.venv/`.
