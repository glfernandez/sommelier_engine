# DEV_MESSAGE

## Mission
Build a lightweight AI sommelier recommendation engine MVP that learns customer taste from purchase history and returns top-N wine recommendations.

## Working Style (Spec-Driven)
1. Read `SPEC_INDEX.md` first.
2. Pick a spec and implement only accepted scope.
3. Keep iterations small and runnable.
4. Prefer simple ranking quality over model complexity.

## Design Principle
Accuracy is not the goal. Relative preference ranking is.

## MVP Guardrails
- Do build: preprocessing, wine vectors, customer profiles, recommendations, simple evaluation.
- Do not build: UI, real-time serving, scraping, production APIs.

## Local Run
Use `python3 scripts/run_mvp.py`.

