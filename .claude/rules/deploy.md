---
paths:
  - "Dockerfile"
  - "docker-compose*.yml"
  - ".github/**"
  - "requirements.txt"
---
# Build and deploy

- Three compose files: dev (`docker-compose.yml`), VPS test copy (`docker-compose.prod.yml`, CI-deployed), branch PC (`docker-compose.edge.yml`, manual). Keep `USE_TEST_VIDEOS=false` in the edge file.
- The image must build from a clean git checkout (CI/VPS): do not `COPY` gitignored files (`*.pt`, `*.onnx`) — download them with a pinned revision and checksum instead. The deploy rsync uses `--delete` and only protects `/models`.
- CPU torch wheels by default (`TORCH_INDEX_URL`); the image is ~3 GB. Keep the PaddleOCR model pre-fetch at build time (the PC's DNS is unreliable at runtime).
- `requirements.txt` uses lower bounds; when a dependency breaks the build, pin it with a comment saying why.
