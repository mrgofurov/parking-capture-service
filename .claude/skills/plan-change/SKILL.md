---
name: plan-change
description: SDLC plan + design step for parking-capture-service. Use before changing the pipeline, camera handling, backend client or deployment.
---
# Plan a change

1. Restate the requirement and the observable effect (plates read, latency, events sent, CPU).
2. Read `../parking-backend/docs/LLD.md` §9 and the modules involved.
3. List: pipeline stages / modules touched; settings added (config.py + .env.example); payload or endpoint changes and their backend counterpart (`ANPREventRequest`, `/anpr/*` routes); deployment impact (image size, models, edge compose).
4. Risks: wrong plates, missed plates, latency/CPU on the branch PC (16 threads, two lanes), demo videos reaching barriers, memory growth.
5. Evidence plan: which tests, and for vision changes the `/benchmark` comparison.
6. For normalizer / consensus / OCR / model changes, ask the `vision-reviewer` agent to check the plan.
