# Accident-Intel — Project & Workflow Report for ChatGPT

**Purpose of this document:** Give another AI assistant (ChatGPT) enough verified context to understand the Accident-Intel project, what already existed, what was done in recent phases, how the workflow is organized, and what must **not** be changed without approval.

**Date:** 2026-12-02
**Repository:** Accident-Intel
**Branch:** `main` (HEAD historically around `6066c08 first baseline workflow` at audit start)
**Current test baseline after Phase 1B:** **120 passed** (`uv run pytest tests/`)

> Rule for ChatGPT: **treat source code + tests as the source of truth**. Prefer the Phase 0/1 docs under `docs/` over older notes. Do not invent benchmarks, claim GPU verification if CUDA was unavailable, or start later phases without explicit approval.

---

## 1. What the project is

**Accident-Intel** is an AI-powered traffic-accident analysis prototype.

Long-term goal:
1. Analyze accident videos.
2. Detect/track vehicles and reconstruct event timelines.
3. Describe what is visually observable with a Vision-Language Model (VLM).
4. Retrieve relevant traffic laws (RAG).
5. Produce an evidence-grounded liability-style reasoning report.
6. Optionally estimate vehicle damage/repair cost from photos (separate workflow).

**Current development priority: VIDEO UNDERSTANDING.**
Legal reasoning, damage estimation, and commercial polish are secondary to making the video pipeline trustworthy.

This is a **research prototype**, not a finished commercial product or legal advice system.

---

## 2. High-level system architecture (existing product)

```text
React frontend (Vite)
    │  upload video / poll status / show tracking + report
    ▼
FastAPI backend (src/api)
    │
    ├── upload + validate video
    ├── vehicle tracking (YOLO11x + BoT-SORT)
    ├── VLM description (local Qwen2-VL or hosted vision API)
    ├── traffic-law RAG
    └── LLM liability reasoning
```

### Main pipeline (video analysis)

```text
Upload video
  → inspect + store
  → YOLO11x detection + BoT-SORT tracking
  → shared frame sampling (Phase 1B)
  → VLM scene description
  → RAG law retrieval
  → LLM reasoning report
  → results in SQLite + React UI
```

Damage/cost estimation is a **sibling** photo workflow (`src/car_damage_cost/`), not part of the video timeline.

### Persistence

- SQLite JSON-blob DB: `data/accident_intel.db`
- Uploaded videos + artifacts: `data/accidents/<accident_id>/`
- Frame index JSON: `data/accidents/<accident_id>/frame_index.json`
- Law corpus/index: configured via `RAG_OUT_DIR`

### Runtime notes

- Python **3.13**, package manager **uv**
- FastAPI + Uvicorn, recommend `--workers 1`
- Inference serialized with an in-process lock
- Background jobs = FastAPI `BackgroundTasks` (not Celery)
- Local Qwen2-VL requires CUDA; hosted VLM uses OpenAI-compatible APIs
- Frontend: React 18 + Vite + Tailwind

---

## 3. Important existing modules

| Path | Role |
|---|---|
| `src/api/` | FastAPI app, routers, settings, SQLite models, services |
| `src/vehicle_tracking/` | YOLO11x + BoT-SORT tracking + accident-candidate heuristics |
| `src/video_understanding/` | Local/hosted VLM adapters, prompts, contact sheets |
| `src/video_index/` | **New** Phase 1A/1B: canonical frame index + shared sampler |
| `src/rag/` | Traffic-law chunking + retrieval |
| `src/reasoning/` | Fact extraction + liability report generation |
| `src/car_damage_cost/` | Separate damage segmentation / cost estimate path |
| `frontend/` | React UI |
| `tests/` | pytest contract/unit tests (mostly doubles; no paid APIs required) |
| `evaluation/` | Evaluation framework (tracking eval stage is partly simulated) |

Empty / scaffold dirs may exist (`src/perception`, `app`, etc.) — do not assume they contain real logic.

---

## 4. Technology stack (actual)

- Backend: FastAPI, Pydantic Settings, SQLite
- CV: OpenCV, Ultralytics YOLO11x, BoT-SORT, Supervision
- Local VLM: Qwen2-VL-7B-Instruct (transformers/torch)
- Hosted VLM: OpenAI-compatible chat.completions + contact sheets
- Reasoning LLM: OpenAI-compatible (often OpenRouter-style config)
- RAG: Chroma + BM25 / hybrid + optional rerank
- Frontend: React, React Router, Axios, Vite
- Tests: pytest

Weights present:
- `weights/vehicle_tracking/yolo11x.pt`
- `weights/car_damage_cost/*.pt`

---

## 5. Workflow philosophy used in this engagement

The work was done in **approved phases**, with hard stop gates:

1. **Understand first** — audit code, do not rewrite.
2. **Preserve existing work** — never reset/clean/overwrite unfinished files.
3. **Prove with tests** — record baseline, keep suite green.
4. **Incremental foundation first** — timestamps/frame identity before richer VLM structure.
5. **Do not start the next phase automatically.**

### Engineering rules (mandatory)

- Do not replace YOLO11x or BoT-SORT without evidence.
- Do not invent km/h speed without camera calibration.
- Track IDs are video-local hypotheses, not real-world identity.
- Keep observation separate from legal conclusions.
- Preserve timestamps/frame references through the pipeline.
- Keep local + hosted AI providers configurable.
- No hardcoded secrets or machine-specific paths.
- Do not fabricate test results or benchmarks.

---

## 6. Work completed: Phase 0 — Project understanding & video pipeline audit

### Goal
Understand the repository and audit the existing video pipeline. **Documentation only; no major implementation.**

### Deliverables created
- `docs/PROJECT_UNDERSTANDING.md`
- `docs/video-pipeline-audit.md`
- `docs/video-pipeline-architecture.md`
- `docs/phase-0-recommendations.md`

### Key findings from Phase 0

**What already worked**
- End-to-end upload → tracking → VLM → RAG → reasoning wiring
- YOLO11x + BoT-SORT tracking implementation
- Local/hosted/mock VLM backends
- Observation-cautious prompts
- Partial result persistence and retry/claim semantics
- Strong API contract tests with doubles

**Critical gaps**
1. Timestamps were mostly `frame_index / fps` (not PTS)
2. Hosted VLM default sampling was sparse (`VLM_N_FRAMES=4`) and used fragile OpenCV seeks
3. Local and hosted VLM used different sampling/prompt paths
4. VLM output was unstructured free text → provenance loss into RAG/reasoning/UI
5. Tracking evaluation stage was simulated (not real YOLO metrics)
6. No camera calibration / real-world speed

**Phase 0 test baseline at that time:** 98 passed

**Git hygiene:** preserved untracked `src/vehicle_tracking/README.md` and did not discard work.

---

## 7. Work completed: Phase 1A — Canonical video frame index

### Goal
Create a reliable shared frame representation with best-available timestamps.

### Implementation package
`src/video_index/`

Main pieces:
- `models.py` — `CanonicalFrame`, `FrameIndex`, `TimestampQuality`
- `probe.py` — ffprobe metadata/PTS extraction
- `builder.py` — build/save/load index; OpenCV fallback
- `retrieval.py` — decode frame by `frame_id` (sequential, not inaccurate seeks)

### Timestamp quality values
- `exact` — PTS from ffprobe
- `best_effort` — best-effort decoder timestamp
- `estimated` — derived (often `frame_index / fps`)
- `unavailable` — no usable time (do not invent)

### Integration
- Upload builds/persists `frame_index.json`
- Tracking uses index for `timestamp`, plus additive `frame_id`, `timestamp_ms`, `timestamp_quality`
- Contact-sheet path moved away from OpenCV random seeks toward sequential decode + index times
- Legacy metadata keys preserved (`fps`, `frame_count`, `width`, `height`, `duration_seconds`)

### Docs / tests
- `docs/canonical-frame-index.md`
- `tests/test_frame_index.py`
- Updated upload metadata assertions in `tests/test_video_pipeline.py`

### Result
- Baseline before 1A: 98 passed
- After 1A: **109 passed**

### Explicit non-goals of 1A
No shared sampler yet, no structured VLM JSON, no tracker replacement, no calibration/speed.

---

## 8. Work completed: Phase 1B — Shared VLM frame sampler

### Goal
Make local and hosted VLMs use the **same selected frames** for identical configuration.

### Implementation
`src/video_index/sampler.py`

Supports:
- **Uniform** sampling
- **Dense** sampling (interval-based)
- **Event-biased** sampling around tracking candidate heuristics
- **Uniform fallback** always reserved
- Deterministic selection
- Explicit `FrameRetrievalError` on decode failure (no silent skips)

### Config (provider-independent)
- `VLM_N_FRAMES` (max frames)
- `VIDEO_VLM_SAMPLE_STRATEGY=auto|uniform|dense|event_biased`
- dense interval / event pre-post windows / frames per window
- min uniform frames + min uniform coverage

### Provider integration
- `vlm_service` runs shared sampler **once**, then dispatches
- Hosted adapter formats contact sheets from materialized shared frames
- Local Qwen receives selected RGB frames as a frame list (does **not** re-sample via file `nframes`)
- Qwen may pad last frame for even-frame model constraint; selected `frame_id`s remain authoritative

### Docs / tests
- `docs/shared-vlm-sampler.md`
- `tests/test_shared_sampler.py`
- Updated local VLM contract assertions in `tests/test_video_pipeline.py`
- `.env.example` and `src/api/config.py` updated

### Result
- Baseline before 1B: 109 passed
- After 1B: **120 passed**

### Explicit non-goals of 1B
No structured VLM observations (Phase 1C), no YOLO/BoT-SORT replacement, no calibration/speed, no frontend redesign, no RAG/reasoning rewrite.

---

## 9. Intended upcoming phases (NOT started unless approved)

From Phase 0 recommendations / architecture docs:

### Phase 1C (likely next)
Structured VLM observations with:
- vehicle IDs
- frame refs / timestamps
- confidence / uncertainty
- observation vs inference separation
- machine-readable schema for downstream RAG/reasoning/UI

### Later
- Deeper accident event detection / fusion
- Real tracker/VLM evaluation on labeled clips
- Optional ByteTrack vs BoT-SORT bake-off (benchmark first)
- Camera calibration / physical speed (only with calibration)
- Durable job queue / scaling
- Frontend evidence provenance mapping improvements

**Do not begin Phase 1C/1D/2 automatically.**

---

## 10. Current known limitations (honest)

1. Default hosted frame budget is still conservative (`VLM_N_FRAMES=4`).
2. Event-biased sampling depends on tracking heuristics; candidates ≠ confirmed collisions.
3. VLM output is still mostly free text until Phase 1C.
4. Local Qwen path may pad one duplicate frame for model constraints.
5. Rotation metadata is recorded, not auto-applied to pixels.
6. Jobs are in-process BackgroundTasks (fragile across restarts).
7. Evaluation tracking stage historically simulated predictions; do not trust those numbers as real model performance.
8. No calibrated real-world speed.
9. Frontend historically dropped some evidence arrays during mapping (`evidence: []`) — still a known seam.

---

## 11. How to run the project (operator workflow)

```bash
# Python deps
uv sync

# API (one worker)
uv run accident-intel --host 0.0.0.0 --port 8000
# or: uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1

# Frontend
cd frontend
npm ci
npm run dev
```

Configure `.env` from `.env.example`:
- `VIDEO_VLM_API=auto|local|openai`
- hosted vision credentials if needed
- reasoning API credentials
- `TRACKING_MODEL_PATH=weights/vehicle_tracking/yolo11x.pt`
- RAG corpus path

Mocks for development:
- `TRACKING_MOCK`, `VLM_MOCK`, `RAG_MOCK`, `REASONING_MOCK`, `DAMAGE_MOCK`

Tests:
```bash
uv run pytest tests/ -q
```

---

## 12. Suggested workflow for ChatGPT when helping this project

When asked to continue development, follow this sequence:

1. **Read** `docs/PROJECT_UNDERSTANDING.md`, latest phase docs, and relevant source.
2. **Run** `git status` and preserve all modified/untracked files.
3. **Run** the test suite and record the actual baseline.
4. **Inspect code paths**; do not trust folder names or stale docs alone.
5. Implement only the approved phase scope.
6. Add/adjust tests without requiring GPU/API credentials where possible.
7. Update docs for the phase.
8. Re-run full pytest and report real results.
9. **Stop** at the phase boundary and wait for approval.

### If asked to “improve video understanding”
Prefer, in order:
1. Structured observations / provenance (Phase 1C)
2. Better event windows + evaluation on real clips
3. Only then consider tracker changes or calibration

### If asked for speed in km/h
Refuse unless camera calibration exists. Pixel motion is not physical speed.

---

## 13. Files ChatGPT should prioritize

### Must-read docs
- `docs/PROJECT_UNDERSTANDING.md`
- `docs/video-pipeline-audit.md`
- `docs/canonical-frame-index.md`
- `docs/shared-vlm-sampler.md`
- `docs/phase-0-recommendations.md`
- `docs/video-pipeline-architecture.md`
- This file: `docs/CHATGPT_PROJECT_WORKFLOW_REPORT.md`

### Must-read code for video pipeline
- `src/api/services/accident_service.py`
- `src/api/services/tracking_service.py`
- `src/api/services/vlm_service.py`
- `src/api/services/video_service.py`
- `src/vehicle_tracking/tracker.py`
- `src/vehicle_tracking/accident_candidates.py`
- `src/video_index/` (entire package)
- `src/video_understanding/analyze_video.py`
- `src/video_understanding/hosted.py`
- `src/video_understanding/contact_sheet.py`

### Key tests
- `tests/test_video_pipeline.py`
- `tests/test_frame_index.py`
- `tests/test_shared_sampler.py`
- `tests/test_pipeline_configuration.py`

---

## 14. One-paragraph summary you can paste

Accident-Intel is a FastAPI + React prototype for traffic-accident video analysis: YOLO11x/BoT-SORT tracking, local or hosted VLM description, traffic-law RAG, and LLM reasoning. Recent work completed Phase 0 (full audit), Phase 1A (canonical frame index with PTS-aware timestamps via ffprobe/OpenCV), and Phase 1B (shared deterministic VLM sampler so local and hosted providers use identical frame IDs, with event-biased sampling and uniform fallback). The current pytest baseline is 120 passed. Next approved step should be Phase 1C structured VLM observations; do not replace trackers, invent km/h speeds, or rewrite legal/damage modules unless explicitly requested. Preserve existing git work and keep observation separate from liability conclusions.

---

## 15. Status checklist

| Item | Status |
|---|---|
| Project audit (Phase 0) | Done |
| Canonical frame index (Phase 1A) | Done |
| Shared VLM sampler (Phase 1B) | Done |
| Structured VLM observations (Phase 1C) | Not started |
| Tracker replacement | Not started / not approved |
| Camera calibration / speed | Not started / not approved |
| Full suite passing after 1B | Yes — 120 passed |
