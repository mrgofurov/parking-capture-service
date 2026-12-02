---
name: release-edge
description: Deploy parking-capture-service to a branch PC (manual edge release). Use only when the user asks to update a branch.
---
# Release to a branch PC

Prerequisites: changes committed and verified; the laptop is on the branch LAN (PC `user@192.168.1.45`, key-based SSH).

1. Check the PC: `ssh user@192.168.1.45 'docker ps; systemctl is-active parking-agent; curl -s localhost:8090/health'`.
2. Copy the code: `rsync -az --exclude .git --exclude .venv --exclude .env --exclude snapshots ./ user@192.168.1.45:parking-capture-service/` (keep the PC's `.env` and models).
3. Build in the background (10–20 min first time; the PC's DNS can time out — retry): `ssh user@192.168.1.45 'cd ~/parking-capture-service && docker compose -f docker-compose.edge.yml build'`.
4. Restart: `docker compose -f docker-compose.edge.yml up -d`. Confirm `USE_TEST_VIDEOS=false` in the running container env.
5. Verify: `docker logs --tail 50 parking_capture_service` (models loaded, cameras opened), `curl -s localhost:8086/api/v1/cameras`, a real car or the operator watching the next plates in the admin panel.
6. Rollback: the previous image tag (`docker image ls parking-capture-service`) → `docker tag <old> parking-capture-service:edge && docker compose -f docker-compose.edge.yml up -d`.
Never point a test video at a real lane.
