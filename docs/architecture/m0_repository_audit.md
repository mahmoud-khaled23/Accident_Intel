# M0 — Repository & Video Pipeline Audit

**Milestone:** M0 Repository Stabilization & Baseline Establishment
**Date:** 2026-12-02
**Git branch:** `main`
**Git commit:** `6066c08fac6b0e39b626a27b3e164688543cd5f4` (`first baseline workflow`)
**Source of truth:** implementation + tests (not older docs alone)

---

## 0. Working-tree warning (do not discard)

At M0 start, the working tree already contained **uncommitted Phase 0 / 1A / 1B work**. M0 did **not** overwrite or revert it.

### Modified (tracked)
- `.env.example`
- `src/api/config.py`
- `src/api/routers/accidents.py`
- `src/api/services/{tracking,video,vlm}_service.py`
- `src/video_understanding/{analyze_video,contact_sheet,hosted}.py`
- `tests/test_video_pipeline.py`

### Untracked (important)
- `src/video_index/` (canonical frame index + shared sampler)
- `tests/test_frame_index.py`, `tests/test_shared_sampler.py`
- Phase 0/1 docs under `docs/`
- `src/vehicle_tracking/README.md`

M0 only added audit/benchmark documentation and an isolated experiment directory.

---

## 1. Environment baseline

| Item | Measured value |
|---|---|
| Python | 3.13.13 (`.venv`) |
| Dependency manager | `uv` (`pyproject.toml` + `uv.lock`) |
| Node.js | v24.22.1 |
| npm | 11.20.0 |
| Frontend package manager | npm (`frontend/package-lock.json`) |
| CUDA / GPU | `torch.cuda.is_available() == False`; `nvidia-smi` unavailable |
| Backend tests | **120 passed**, 0 failed, 0 skipped (`.venv/bin/python -m pytest -q`) |

### Configuration variable NAMES only (no secrets)

Mocks: `TRACKING_MOCK`, `VLM_MOCK`, `RAG_MOCK`, `REASONING_MOCK`, `DAMAGE_MOCK`
Video VLM: `VIDEO_VLM_API`, `VLM_MODEL_ID`, `VIDEO_VLM_BASE_URL`, `VIDEO_VLM_MODEL`, `VIDEO_VLM_API_KEY`, `VLM_N_FRAMES`, `VLM_MAX_IMAGES`, `VLM_MAX_TOKENS`, `VIDEO_VLM_SAMPLE_*`, `VIDEO_VLM_EXTRA_PARAMS`
Reasoning: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `REASONING_MODEL`
Paths: `DATA_DIR`, `DB_PATH`, `RAG_OUT_DIR`, `TRACKING_MODEL_PATH`, `MAX_UPLOAD_MB`, `CORS_ORIGINS`
Damage (separate): `DAMAGE_WEIGHTS`, `PARTS_WEIGHTS`, `PRICES_PATH`, `VLM_API`, `GEMINI_API_KEY`, …

Frontend: `VITE_USE_MOCK`, `VITE_API_BASE_URL`

---

## 2. Architecture overview

```text
React (Vite) ──/api──► FastAPI (src/api)
                           │
                           ├─ accidents router (upload/analyze/status/results)
                           ├─ accident_service.run_analysis_pipeline
                           │     ├ tracking_service → vehicle_tracking
                           │     ├ vlm_service → video_index sampler + video_understanding
                           │     ├ law_service → rag
                           │     └ reasoning_service → reasoning
                           ├ SQLite (data/accident_intel.db)
                           └ disk artifacts (data/accidents/<id>/)
```

Hybrid inference:
- Local: decoding, frame index, sampling, YOLO/BoT-SORT, optional local Qwen2-VL (CUDA required)
- Hosted: OpenAI-compatible vision + reasoning APIs when configured
- Mocks: per-stage `*_MOCK` flags return canned outputs and set demo indicators

---

## 3. Module responsibilities

### Backend core

| Module | Responsibility | Inputs | Outputs | Dependencies | Limitations | Inference mode |
|---|---|---|---|---|---|---|
| `src/api/main.py` | App factory, CORS, routers, health, startup recovery | settings | FastAPI app | routers, models | single-process recovery only | N/A |
| `src/api/config.py` | Env-backed Settings | env / `.env` | typed settings | pydantic-settings | dual VLM namespaces (video vs damage) | N/A |
| `src/api/models.py` | SQLite CRUD, claim/recovery | db path, JSON blobs | accident/damage records | sqlite3 | JSON-blob schema, no ORM | N/A |
| `src/api/routers/accidents.py` | Upload/analyze/status/artifact APIs | multipart + query | AccidentResponse / FileResponse | video_service, accident_service | BackgroundTasks only | N/A |
| `src/api/services/accident_service.py` | Sequential pipeline + lock | accident_id, video_path, settings | status updates + persisted stages | tracking/vlm/law/reasoning | one job at a time; restart fails in-flight | orchestrator |
| `src/api/services/tracking_service.py` | Tracker adapter + trajectory normalize | video, accident_id | tracking JSON + candidates | vehicle_tracking, video_index | mock schema thinner than real | real YOLO or mock |
| `src/api/services/vlm_service.py` | Shared sample + local/hosted/mock VLM | video, tracking, settings | free-text description | video_index.sampler, video_understanding | free-text only (no structured observations yet) | real/mock |
| `src/api/services/law_service.py` | RAG adapter | VLM text | law passages | src.rag | corpus must be provisioned | real/mock |
| `src/api/services/reasoning_service.py` | Liability adapter + validation | description, tracking, laws | ReasoningReport JSON | src.reasoning | structural validation ≠ factual grounding | real/mock |
| `src/api/services/video_service.py` | Inspect + persist frame index | video path | metadata + `frame_index.json` | video_index | legacy still requires usable fps for some consumers | local decode/probe |

### Video / tracking / index

| Module | Responsibility | Inputs | Outputs | Limitations | Mode |
|---|---|---|---|---|---|
| `src/vehicle_tracking/tracker.py` | YOLO11x + BoT-SORT every frame | video | tracked MP4 + raw trajectories | class frozen on first hit; no PTS inside tracker | real |
| `src/vehicle_tracking/accident_candidates.py` | Pixel-space collision heuristics | trajectories | candidate pairs | not calibrated probability; not confirmed collision | heuristic |
| `src/video_index/` | Canonical frames + shared sampler (Phase 1A/1B) | video | FrameIndex, SampleResult | long videos: ffprobe listing cost | local |
| `src/video_understanding/analyze_video.py` | Local Qwen adapter | selected frames | text | CUDA required; may pad last frame for even count | real local |
| `src/video_understanding/hosted.py` | Hosted vision adapter | selected frames | text | needs credentials; contact-sheet formatting | real hosted |
| `src/video_understanding/contact_sheet.py` | Uniform shared sampling helper / sheets | video / frames | images | CLI/helper path | local |

### Frontend (note naming)

There is **no** `AnalysisResultsPage.tsx`. Results live in:

| Module | Responsibility | Notes |
|---|---|---|
| `frontend/src/pages/NewAnalysisPage.tsx` | Upload + analyze trigger | blocks demo mode; checks `/api/health` |
| `frontend/src/pages/AnalysisDetailsPage.tsx` | Status poll + results tabs | actual results page |
| `frontend/src/services/apiClient.ts` | Axios + `VITE_USE_MOCK` | demo mode is explicit |
| `frontend/src/services/accidentService.ts` | API mapping | **drops** report `evidence` arrays / VLM `timeline` to `[]` |
| `frontend/src/components/analysis/` | Report/VLM/backend UI | depends on mapped types |
| `frontend/src/components/tracking/` | Overlay player | uses trajectory timestamps vs video `currentTime` |

### Tests

| Area | Files | Nature |
|---|---|---|
| Video pipeline contracts | `test_video_pipeline.py`, `test_frame_index.py`, `test_shared_sampler.py`, `test_pipeline_configuration.py` | doubles; no paid APIs |
| API / laws / damage / cost / eval helpers | remaining `tests/` | mostly unit/integration with mocks |

---

## 4. Actual video pipeline flow (verified)

```text
POST /api/accidents/upload
  accidents._save_video
    → size/format validation (.mp4/.mov/.webm)
    → persist video under data/accidents/<id>/
    → video_service.persist_frame_index_for_video → frame_index.json
    → create_accident(status=uploaded, video_metadata, frame_index_path)

POST /api/accidents/{id}/analyze
  claim_analysis(status=processing)
  BackgroundTasks → accident_service.run_analysis_pipeline
    1) tracking_service.run_tracking
         load/build FrameIndex
         vehicle_tracking.tracker.process_video (or TRACKING_MOCK)
         accident_candidates.identify_accident_candidates
         persist tracking_data (trajectories with frame/frame_id/timestamp/quality)
    2) vlm_service.analyze_video
         shared sampler (uniform/dense/event_biased/auto)
         materialize selected frames (fail loudly on decode miss)
         mock | hosted.analyze_hosted | local analyze_video.analyze
         persist vlm_description (free text)
    3) law_service.retrieve_laws(description)
         persist laws
    4) reasoning_service.analyze_accident(...)
         persist report, status=completed
    on error: status=failed, failed_stage, error; prior stage outputs kept

GET /api/accidents/{id} (+ /tracking /description /laws /report /video)
  frontend AnalysisDetailsPage polls status and renders overlays/report
```

### Stage checklist

| Stage | File / function | Artifacts | Timestamps | Mockable | Independently testable |
|---|---|---|---|---|---|
| Upload/storage | `accidents._save_video` | `video-*.mp4` | N/A | N/A | yes |
| Preprocess / index | `video_service` + `video_index.builder` | `frame_index.json` | PTS preferred via ffprobe | N/A | yes |
| Detection/tracking | `tracker.process_video` | `*_tracked.mp4`, `*_trajectories.json` | added in tracking_service from index | `TRACKING_MOCK` | yes (heavy if real) |
| Trajectories | tracking_service normalize | DB `tracking_data` | `timestamp` + quality | mock | yes |
| Frame sampling | `video_index.sampler` | selection in memory / experiment JSON | from FrameIndex | N/A | yes |
| VLM | `vlm_service` + adapters | DB `vlm_description` | captions use selected frame times | `VLM_MOCK` | yes with doubles |
| RAG | `law_service` | DB `laws` | N/A | `RAG_MOCK` | yes |
| Reasoning | `reasoning_service` | DB `report` | N/A | `REASONING_MOCK` | yes |
| Frontend | AnalysisDetailsPage | UI state | overlay by seconds | `VITE_USE_MOCK` | limited |

### Attention answers (M0)

1. **Frame timestamps vs original video:** Phase 1A index prefers ffprobe PTS (`exact`). Fallback is estimated `frame_index/fps`. M0 experiment on a real upload copy measured **210/210 exact** PTS frames.
2. **VLM sampling strategy:** Shared sampler (`auto` → event-biased if candidates else uniform). Defaults still often sparse (`VLM_N_FRAMES=4`).
3. **Track IDs into VLM:** Tracking IDs are injected into VLM prompts as context; VLM output is free text and may not reliably preserve IDs.
4. **Trajectory JSON sufficiency:** Contains id/class/per-frame bbox/confidence/timestamp/frame_id (+ candidates). Enough for later motion work in pixel space; **not** calibrated speed.
5. **Consistent frame indices:** Sampler and tracking both use canonical `frame_index` / `frame_id` after Phase 1A/1B.
6. **Missing vs empty:** Empty VLM description fails the stage; mocks return non-empty canned text; failed jobs keep partial results.
7. **Fallback mistaken for real:** Frontend/backend demo flags exist (`is_demo_data`, health `demo` modes). Some historical damage fallbacks are separate; video path tests reject silent demo substitution when credentials missing.

---

## 5. Existing limitations (verified)

1. Working tree has large uncommitted Phase 0/1A/1B changes — needs review/commit decision.
2. No CUDA on M0 host → local Qwen cannot be executed here.
3. In-process BackgroundTasks + inference lock; restart marks jobs failed.
4. VLM output still unstructured free text (structured observations = later milestone).
5. Frontend mapping drops evidence/timeline arrays.
6. Evaluation framework’s vehicle-tracking stage historically simulates predictions (do not treat as real YOLO metrics).
7. Pixel-space candidate scores are heuristics, not collision proof.
8. Default VLM frame budget remains conservative.
9. Damage workflow is separate and out of M0 scope.
10. Docs naming drift: results page is `AnalysisDetailsPage.tsx`, not `AnalysisResultsPage.tsx`.

---

## 6. Tests executed (M0)

```bash
.venv/bin/python -m pytest -q
# 120 passed in 35.70s
```

No paid API calls. No dependency upgrades. No lockfile regeneration.

---

## 7. Safe baseline experiment (M0)

Isolated directory:

`evaluation/video/experiments/m0_baseline_20261202/`

Measured (decode + frame index + shared sampler only):

| Metric | Value |
|---|---|
| Video | copy of existing upload `video-8cec61e105ef46d9b3a7fe9e3ae39608.mp4` |
| Resolution | 640×360 |
| FPS (OpenCV) | ~29.97 |
| Frames decoded | 210 |
| Duration estimate | ~7.01 s |
| Full decode | 0.1985 s |
| Frame index | 0.6458 s (`ffprobe`, 210 exact timestamps) |
| Shared sampler | 0.1262 s (uniform, 8 frames materialized) |
| Tracking / VLM | **not executed** (no paid APIs; no unapproved heavy YOLO/VLM run; CUDA unavailable) |
| Total measured | 0.9706 s |

Details: `evaluation/video/experiments/m0_baseline_20261202/m0_experiment_report.json`

---

## 8. Items requiring approval before next work

1. Commit or selectively stage the existing Phase 0/1A/1B uncommitted files.
2. Whether to run **real YOLO tracking** baseline on sample videos (local weights present; still heavy).
3. Whether to run **hosted VLM/reasoning** baseline (paid APIs).
4. Whether to provision/use a labeled video benchmark set for M1+.
5. Start of next milestone (do **not** start M1 in M0).
