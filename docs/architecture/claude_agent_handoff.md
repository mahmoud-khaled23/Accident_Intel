# Claude Agent Handoff — Accident-Intel Checkpoint

**Purpose:** Continue Accident-Intel development safely from a reviewed Git checkpoint.
**Do not start implementation until you have inspected Git status and this document.**

---

## 1. Project purpose

Accident-Intel is an AI-assisted traffic-accident **video analysis research prototype** (may evolve into a product).

Current priority: **video understanding reliability and measurable performance**.

High-level pipeline:

```text
Upload video
  → vehicle detection/tracking (YOLO11x + BoT-SORT)
  → shared frame sampling
  → VLM description (local Qwen2-VL or hosted vision API)
  → traffic-law RAG (NY VTL)
  → LLM liability-style reasoning
  → SQLite + React UI
```

Hybrid deployment: local CV/decoding where suitable; hosted APIs for VLM/reasoning when configured.

This is **not** legal advice. Keep visual observations separate from liability conclusions.

---

## 2. Git checkpoint (fill after push)

| Field | Value |
|---|---|
| Remote | `https://github.com/mahmoud-khaled23/Accident_Intel` |
| Branch | `main` |
| Baseline before checkpoint | `6066c08` (`first baseline workflow`) |
| Phase 0–1B commit | `bfebc87` |
| M0 audit/templates commit | `b0dab4c` |
| M0 baseline metadata commit | `7cc0b69` |
| Checkpoint HEAD | use `git rev-parse HEAD` on `main` (checkpoint series starts at `bfebc87`, handoff at `7aa7fa9`) |
| Upstream | `origin/main` |

**Before any work:**

```bash
git status
git branch --show-current
git log --oneline -5
```

Preserve all existing modifications. Never `git reset --hard`, `git clean`, force-push, or discard user work.

---

## 3. Completed work (verified in repository)

### Phase 0 — Audit
Docs:
- `docs/PROJECT_UNDERSTANDING.md`
- `docs/video-pipeline-audit.md`
- `docs/video-pipeline-architecture.md`
- `docs/phase-0-recommendations.md`

Outcome: mapped real pipeline, classified capabilities, identified timestamp/sampling/provenance gaps.

### Phase 1A — Canonical frame index
Code: `src/video_index/` (`models`, `probe`, `builder`, `retrieval`)
Docs: `docs/canonical-frame-index.md`
Tests: `tests/test_frame_index.py`

- Prefers ffprobe PTS (`exact` / `best_effort`)
- Falls back to OpenCV estimated / unavailable timestamps
- Persists `frame_index.json` beside uploads
- Tracking payloads gain `frame_id`, `timestamp_ms`, `timestamp_quality`

### Phase 1B — Shared VLM sampler
Code: `src/video_index/sampler.py` + VLM adapter wiring
Docs: `docs/shared-vlm-sampler.md`
Tests: `tests/test_shared_sampler.py`

- Strategies: `uniform`, `dense`, `event_biased`, `auto`
- Uniform fallback always reserved
- Local and hosted providers consume the same selected `frame_id`s
- Failed retrieval raises explicitly (no silent skips)
- Event windows from tracking candidates are **heuristics**, not confirmed collisions

### M0 — Repository stabilization & baseline
Docs/templates:
- `docs/architecture/m0_repository_audit.md`
- `evaluation/video/README.md`
- `evaluation/video/datasets/manifest.example.jsonl`
- `evaluation/video/baselines/README.md`
- `evaluation/video/reports/m0_baseline_template.md`
- `evaluation/video/reports/m0_baseline_20261202.md`

Experiment metadata (no private video committed):
- `evaluation/video/experiments/m0_baseline_20261202/*.json`

---

### M1 — Video ingestion & preprocessing (branch `feature/m1-video-ingestion`)
Report: `docs/architecture/m1_video_ingestion.md`
Measurements: `evaluation/video/reports/m1_preprocessing_20261202.md`
Tests: `tests/test_m1_ingestion.py` (42)

- Richer probe metadata (pix_fmt, start time, container format, streams, declared frame count, decoder warnings); cover-art-safe stream selection
- `src/video_index/validation.py`: truncated/empty/garbage/audio-only/tiny/absurd-FPS uploads rejected via `VideoValidationError(ValueError)` → existing HTTP 400 path
- Sampler: dense timeline fix for non-zero PTS start; optional `start_seconds`/`end_seconds`
- `src/video_index/export.py`: sampled frames + provenance manifest
- Full pytest suite still to be confirmed on the owner's `.venv` (cloud host could not install FastAPI/torch)

---

## 4. M0 measured results (actual)

### Tests
```text
.venv/bin/python -m pytest -q
120 passed, 0 failed, 0 skipped
```

### Preprocessing experiment (`m0_baseline_20261202`)
| Stage | Result |
|---|---|
| Decode | **0.1985 s** |
| Frame indexing | **0.6458 s** (ffprobe; 210 exact timestamps) |
| Shared sampler | **0.1262 s** (8 frames materialized) |
| Frames indexed | **210** |
| Frames sampled | **8** |
| Tracking | **skipped** |
| VLM | **skipped** |
| RAG | **skipped** |
| Reasoning | **skipped** |

Reasons skipped: no paid API calls; CUDA unavailable on M0 host; heavy YOLO/VLM not approved during M0.

**Do not claim mocked/simulated evaluation outputs are real inference.** The older `evaluation/stages/vehicle_tracking.py` path historically simulates predictions.

---

## 5. Architecture map (current)

| Area | Location |
|---|---|
| API entry / health | `src/api/main.py` |
| Settings | `src/api/config.py` |
| Upload / analyze routes | `src/api/routers/accidents.py` |
| Pipeline orchestration | `src/api/services/accident_service.py` |
| Tracking adapter | `src/api/services/tracking_service.py` |
| VLM adapter | `src/api/services/vlm_service.py` |
| Frame index + sampler | `src/video_index/` |
| YOLO + BoT-SORT | `src/vehicle_tracking/tracker.py` |
| Candidate heuristics | `src/vehicle_tracking/accident_candidates.py` |
| Local/hosted VLM | `src/video_understanding/` |
| RAG / reasoning | `src/rag/`, `src/reasoning/` |
| Frontend upload/results | `frontend/src/pages/NewAnalysisPage.tsx`, `AnalysisDetailsPage.tsx` |
| Frontend API mapping | `frontend/src/services/accidentService.ts` |

Frontend note: there is **no** `AnalysisResultsPage.tsx`; results are in `AnalysisDetailsPage.tsx`. Mapping currently drops some evidence/timeline arrays to `[]`.

---

## 6. Known limitations / outstanding issues

1. Local Qwen requires CUDA; M0 host had none.
2. Default `VLM_N_FRAMES=4` remains conservative for hosted budgets.
3. VLM output is still free text (structured observations = later work).
4. Track IDs in prompts are not guaranteed to appear consistently in free-text VLM output.
5. Pixel-space candidates ≠ confirmed collisions; no km/h without calibration.
6. Jobs use in-process FastAPI BackgroundTasks + inference lock; restarts fail active jobs.
7. Frontend evidence/timeline provenance mapping is incomplete.
8. Private uploaded videos under `data/accidents/` are gitignored and must stay out of Git.
9. Dual VLM config namespaces (`VIDEO_VLM_*` vs damage `VLM_API`) can confuse operators.

---

## 7. How to run tests

```bash
cd /path/to/Accident_Intel
uv sync   # only if needed; do not upgrade casually
.venv/bin/python -m pytest -q
```

Use mocks/doubles; do **not** call paid APIs or download large weights without approval.

---

## 8. Environment constraints

- Python 3.13 + `uv`
- Node/npm for frontend
- CUDA may be unavailable depending on host
- Never print `.env` secrets
- Never force-push or rewrite shared history without approval

---

## 9. Next milestone: M1 — Video ingestion & preprocessing

### In scope (typical M1 goals — confirm with owner before coding)
- Harden ingest/preprocess path on top of the existing frame index
- Improve reproducibility of preprocessing baselines
- Address remaining timestamp/orientation edge cases where evidence exists
- Expand measurable preprocessing benchmarks with approved sample videos

### Out of scope unless explicitly approved
- Replacing YOLO11x or BoT-SORT
- Camera calibration / real-world speed
- New VLM providers
- Structured VLM observation schema redesign beyond agreed M1 scope
- RAG/liability prompt rewrites
- Frontend redesign
- Durable job queues / DB migrations
- Damage-module rework

### Acceptance criteria (draft — confirm before implementation)
1. Existing pytest suite still passes (or regressions explained).
2. Preprocessing produces canonical frame metadata with explicit timestamp quality.
3. Failures are explicit (no silent skips of required frames).
4. Docs/tests updated for any contract changes.
5. No secrets or private videos committed.
6. Real vs mock outputs clearly labeled.

---

## 10. Agent operating rules

1. Inspect `git status` and preserve existing work first.
2. Prefer source + tests over stale narrative docs.
3. Do not invent metrics or claim skipped stages ran.
4. Do not treat mock/demo outputs as real inference.
5. Ask before paid API calls, large downloads, or destructive Git actions.
6. Stop at milestone boundaries and request approval for the next milestone.
