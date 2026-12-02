# Accident-Intel — Project Understanding Report

**Generated:** 2026-12-01
**Branch / HEAD:** `main` / `6066c08 first baseline workflow`
**Git working tree at audit time:** clean except untracked `src/vehicle_tracking/README.md` (preserved; not overwritten)
**Source of truth:** repository source code and executed tests. README / prior handoff docs are secondary.

> Distinction rule used throughout: **Verified** = observed in source or confirmed by a test run. **Assumption** = reasonable inference not executed end-to-end with real models/GPU. **Recommendation** = Phase 0 advice, not current behavior.

---

## A. Project overview

Accident-Intel is a research prototype for AI-assisted traffic-accident video analysis. The current product surface is a FastAPI backend plus a React/Vite frontend that runs this pipeline:

1. Upload accident video (MP4 / MOV / WebM).
2. Detect and track vehicles (YOLO11x + BoT-SORT).
3. Describe the scene with a Vision-Language Model (local Qwen2-VL or hosted OpenAI-compatible vision API).
4. Retrieve New York Vehicle and Traffic Law passages (hybrid / BM25 RAG).
5. Produce a structured liability-style reasoning report from an LLM.
6. Persist intermediate and final results in SQLite and on-disk artifacts.

A separate photo-based car-damage / repair-cost workflow exists and is intentionally not part of the video pipeline.

**Current development priority (from product direction):** video understanding. Legal RAG and liability reasoning exist and consume VLM text, but they should not drive near-term architecture work over the vision/tracking stack.

The system is **not** a finished commercial product. It has real model adapters, mock flags for development, in-process background jobs, structural validation of reasoning outputs, and limited real-model evaluation for tracking/VLM.

---

## B. Technology stack

Versions below are from the locked environment on 2026-12-01 (`.venv` / `uv.lock` / `package-lock.json`), unless noted.

| Layer | Technology | Version / note |
|---|---|---|
| Language | Python | 3.13 (`.python-version`, `requires-python >=3.13`) |
| Package manager | uv | `pyproject.toml` + `uv.lock` |
| API | FastAPI | 0.143.0 |
| ASGI | Uvicorn / Starlette | 0.54.0 / 1.7.0 |
| Settings / schemas | Pydantic / pydantic-settings | 2.13.5 |
| Persistence | SQLite JSON-blob tables | `data/accident_intel.db` |
| Detection | Ultralytics YOLO11x | ultralytics 8.4.177; weights `weights/vehicle_tracking/yolo11x.pt` |
| Tracking | BoT-SORT (`botsort.yaml`) | Ultralytics default tracker config; ReID off |
| Annotation | Supervision | 0.30.9 |
| Video I/O | OpenCV | opencv-python 5.0.0.93 |
| Local VLM | Qwen2-VL-7B-Instruct | transformers 5.18.0, torch 2.14.1, qwen-vl-utils 0.0.14, decord 0.6.0 |
| Hosted VLM | OpenAI-compatible chat.completions | openai 3.29.0 |
| Reasoning LLM | OpenAI-compatible (OpenRouter-style defaults in `.env.example`) | configurable `REASONING_MODEL` |
| RAG | Chroma + BM25 + sentence-transformers | chromadb 1.5.9, sentence-transformers 6.1.0 |
| Damage CV | YOLO segmentation weights | `damage_segmentation.pt`, `parts_segmentation.pt` |
| Frontend | React 18.3.1, React Router 6.30.6, Vite 5.x, TypeScript 5.6, Tailwind 3.4, Axios | `frontend/` |
| Tests | pytest 9.1.1 (backend); vitest (frontend format util) | — |
| GPU | CUDA expected for local Qwen2-VL | **Not available in this audit environment** (`torch.cuda.is_available() == False`) |

FFmpeg is **not** used in the video pipeline. There is no Celery/RQ durable queue.

---

## C. Architecture map

```mermaid
flowchart TD
    UI["React frontend<br/>frontend/src"] -->|POST /api/accidents/upload| API["FastAPI<br/>src/api/main.py"]
    UI -->|POST /api/accidents/{id}/analyze| API
    UI -->|poll status / fetch results| API

    API --> DB[("SQLite<br/>accidents + damage_assessments")]
    API --> Disk[("data/accidents/{id}/*")]

    API --> Pipe["accident_service.run_analysis_pipeline<br/>serialized by _inference_lock"]

    Pipe --> Track["tracking_service<br/>→ YOLO11x + BoT-SORT"]
    Pipe --> VLM["vlm_service<br/>local Qwen2-VL or hosted contact sheets"]
    Pipe --> Laws["law_service<br/>→ src/rag retrieval"]
    Pipe --> Reason["reasoning_service<br/>→ src/reasoning"]

    Track --> Traj["trajectories + accident_candidates"]
    Traj --> VLM
    Traj --> Reason
    VLM --> Desc["vlm_description text"]
    Desc --> Laws
    Desc --> Reason
    Laws --> Passages["retrieved law passages"]
    Passages --> Reason
    Reason --> Report["structured report JSON"]

    UI2["Damage UI"] -->|POST /api/damage/upload| Dmg["car_damage_cost<br/>separate path"]
```

### Component roles

| Component | Role |
|---|---|
| Frontend | Upload UI, backend selection (`auto` / `local` / `openai`), status polling, tracking overlay player, report/laws/damage pages |
| API routers | HTTP contracts; upload validation; BackgroundTasks trigger |
| `accident_service` | Sequential pipeline orchestration + GPU lock |
| `vehicle_tracking` | Detection, tracking, annotated MP4, trajectory JSON, candidate heuristics |
| `video_understanding` | Local/hosted VLM adapters, prompts, contact-sheet sampling |
| `rag` | Chunking + hybrid/BM25 retrieval over NY VTL corpus |
| `reasoning` | Two-stage LLM fact extraction + liability JSON |
| `car_damage_cost` | Independent image damage/cost path |
| SQLite + disk | Job state, payloads, videos, tracked artifacts |

---

## D. Video processing flow

### End-to-end call path (verified)

```text
NewAnalysisPage
  → POST /api/accidents/upload
      → accidents._save_video()          # suffix + size + inspect_video
      → models.create_accident(status=uploaded)
  → POST /api/accidents/{id}/analyze?video_vlm_api=...
      → models.claim_analysis(status=processing)
      → BackgroundTasks → accident_service.run_analysis_pipeline()
            → tracking_service.run_tracking()
                  → video_service.inspect_video()
                  → vehicle_tracking.tracker.process_video()
                  → accident_candidates.identify_accident_candidates()
            → vlm_service.analyze_video()
                  → mock | hosted.analyze_hosted | analyze_video.analyze
            → law_service.retrieve_laws(description)
            → reasoning_service.analyze_accident(description, tracking, laws, ...)
            → status=completed | failed
  → poll GET /api/accidents/{id}/status
  → GET /api/accidents/{id} (+ /tracking, /description, /laws, /report)
```

### Important implementation details

- Upload accepts only `.mp4`, `.mov`, `.webm`; default size limit `MAX_UPLOAD_MB=500`.
- Video metadata comes from OpenCV (`fps`, `frame_count`, `width`, `height`); duration = `frame_count / fps`.
- Timestamps in tracking and hosted VLM paths are `frame_index / fps` — **not PTS**.
- Tracking processes **every decoded frame** (no temporal sampling).
- Hosted VLM default sampling: `VLM_N_FRAMES=4`, `VLM_MAX_IMAGES=1` (often one contact sheet).
- Local VLM passes the video path into Qwen with `nframes`; sampling is inside `qwen_vl_utils.process_vision_info`.
- Results are stored as JSON fields inside the accident `data` blob; tracked MP4 is written to disk but not served by a dedicated route (UI overlays boxes on the original upload).

---

## E. Existing capabilities

| Capability | Classification | Evidence |
|---|---|---|
| Video upload + format/size validation | Implemented and verified | `accidents._save_video`; tests in `test_video_pipeline.py` |
| OpenCV metadata + decode check | Implemented and verified | `video_service.inspect_video`; upload tests |
| YOLO11x vehicle detection | Implemented but not verified on real GPU/video in this audit | `tracker.process_video`; weights present; no real-model benchmark run here |
| BoT-SORT tracking + trajectory JSON | Implemented but not verified on real GPU/video in this audit | `tracker.py`; API normalization in `tracking_service` |
| Accident-candidate heuristics | Implemented and verified (unit-level) | `accident_candidates.py`; `test_braking_alone_does_not_implicate_unrelated_vehicle` |
| Pixel-space motion / deceleration signals | Partially implemented | Speeds are pixels/frame; no calibration; intentionally not exposed as km/h |
| Camera calibration / real-world speed | Not implemented | No homography/calibration code in `src/` |
| Local Qwen2-VL analysis | Implemented but not verified here | CUDA required; audit host has no CUDA |
| Hosted vision API via contact sheets | Implemented and verified (adapter + tests with doubles) | `hosted.py`, `vlm_service`; pipeline tests mock adapters |
| Configurable VLM backend (`auto`/`local`/`openai`) | Implemented and verified | `backend.py`, config tests |
| RAG law retrieval | Implemented but not verified end-to-end without corpus | Requires provisioned `RAG_OUT_DIR`; BM25 path tested with fixtures |
| Liability reasoning + citation/track-ID validation | Partially implemented | Schema/citation validation verified; factual grounding not measured |
| Damage / cost estimation | Implemented separately | Not part of video pipeline |
| Durable job queue | Not implemented | FastAPI BackgroundTasks + in-process lock |
| PTS-accurate timestamps / VFR support | Not implemented | OpenCV FPS + frame index only |
| Video rotation metadata handling | Not implemented | No `CAP_PROP_ORIENTATION` / rotation handling found |
| Frontend evidence arrays from report | Partially implemented / information loss | `accidentService.mapReport` sets `evidence: []` |
| Evaluation of real YOLO/BoT-SORT | Not implemented (simulated) | `evaluation/stages/vehicle_tracking.py` jitters GT boxes |

---

## F. Important source files

| Path | Responsibility |
|---|---|
| `src/api/main.py` | App factory, CORS, routers, health, startup recovery |
| `src/api/config.py` | Environment-backed `Settings` |
| `src/api/models.py` | SQLite schema/CRUD, `claim_analysis`, recovery |
| `src/api/routers/accidents.py` | Upload, analyze, status, artifact endpoints |
| `src/api/services/accident_service.py` | Pipeline orchestration + inference lock |
| `src/api/services/tracking_service.py` | Tracker adapter + trajectory normalization/summary |
| `src/api/services/vlm_service.py` | VLM dispatch, prompts, tracking context injection |
| `src/api/services/video_service.py` | Upload inspect/metadata |
| `src/api/services/law_service.py` | RAG adapter |
| `src/api/services/reasoning_service.py` | Reasoning adapter + validation |
| `src/vehicle_tracking/tracker.py` | YOLO11x + BoT-SORT every-frame tracking |
| `src/vehicle_tracking/accident_candidates.py` | Pixel-space collision-candidate heuristics |
| `src/video_understanding/analyze_video.py` | Local Qwen2-VL inference |
| `src/video_understanding/hosted.py` | Hosted contact-sheet vision API |
| `src/video_understanding/contact_sheet.py` | Even frame sampling via OpenCV seek |
| `src/video_understanding/backend.py` | Backend selection (`auto`/`local`/`openai`) |
| `src/video_understanding/prompts.py` | Observation-first prompts |
| `src/rag/retrieval/report_retrieval.py` | Report-oriented law retrieval |
| `src/reasoning/reasoning_accident.py` | Fact extraction + liability generation |
| `frontend/src/pages/NewAnalysisPage.tsx` | Upload + analyze trigger |
| `frontend/src/services/accidentService.ts` | API client + response mapping |
| `frontend/src/components/tracking/*` | Tracking player / overlays |
| `tests/test_video_pipeline.py` | Primary video pipeline contract tests |
| `tests/test_pipeline_configuration.py` | Backend/config/citation/heuristic tests |

Empty / unused scaffold dirs observed: `app/`, `database/`, `scripts/`, `src/perception/`, `src/ui/`, `src/utils/data_utils/`.

---

## G. Existing technical problems

Only problems supported by source evidence are listed.

### G1. Timestamps are `frame_index / fps`, not PTS
- **File / function:** `contact_sheet.sample_frames`; `tracking_service.run_tracking` normalization; `video_service.inspect_video`
- **Description:** Duration and timestamps rely on OpenCV container FPS and frame indices. No presentation timestamp (PTS) path exists.
- **Why it matters:** Variable-frame-rate and seek-inaccurate compressed videos can misalign events, overlays, and VLM time labels.
- **Severity:** High for video-understanding correctness
- **Recommended solution:** Introduce PTS-aware indexing (FFmpeg/ffprobe or accurate decoder) and store `(frame_id, pts_seconds)` as the canonical time key.

### G2. OpenCV random-access seeks for hosted sampling are fragile
- **File / function:** `contact_sheet.sample_frames` (`CAP_PROP_POS_FRAMES`)
- **Description:** Failed seeks are silently skipped; fewer frames than requested may reach the VLM.
- **Why it matters:** Critical moments can be omitted without an explicit error.
- **Severity:** High
- **Recommended solution:** Sequential decode with index selection, or FFmpeg extract; fail loudly if yield < requested minus tolerance.

### G3. Default hosted VLM sampling is sparse
- **File / function:** `.env.example` / `Settings` defaults `VLM_N_FRAMES=4`, `VLM_MAX_IMAGES=1`
- **Description:** Four uniformly spaced frames (often one sheet) are the default hosted evidence set.
- **Why it matters:** Short impact events can fall between samples.
- **Severity:** High for event understanding
- **Recommended solution:** Raise defaults for analysis runs; add event-biased sampling using tracking candidates (Phase 1).

### G4. Local and hosted VLM paths diverge
- **File / function:** `vlm_service._analysis_prompt`, `analyze_video.analyze`, `hosted.analyze_hosted`
- **Description:** Different samplers, prompts (`TRAFFIC_ANALYSIS_PROMPT` vs `_HOSTED_ANALYSIS_PROMPT`), and evidence formats.
- **Why it matters:** Backend choice changes observation quality and report shape; comparisons are unfair.
- **Severity:** Medium–High
- **Recommended solution:** Shared frame index + shared structured observation schema; keep provider adapters thin.

### G5. Accident-candidate score is boolean-weighted and temporally loose
- **File / function:** `accident_candidates.identify_accident_candidates`
- **Description:** Score uses boolean flags (overlap / closing / deceleration). Signals need not co-occur in time. Pixel speeds drive deceleration.
- **Why it matters:** False candidate context can bias VLM/reasoning.
- **Severity:** Medium
- **Recommended solution:** Require temporal co-occurrence windows; keep candidates clearly labeled as heuristics.

### G6. Track class frozen on first detection
- **File / function:** `tracker.process_video`
- **Description:** Class name is set only when a track ID is first created.
- **Why it matters:** Early misclassification persists for the whole track.
- **Severity:** Low–Medium
- **Recommended solution:** Majority vote or confidence-weighted class over the track lifetime.

### G7. Non-durable in-process jobs
- **File / function:** `accident_service.run_analysis_pipeline` + FastAPI `BackgroundTasks`; `recover_interrupted_analyses`
- **Description:** Restart marks active jobs failed. `--workers 1` required. Lock is process-local.
- **Why it matters:** Long video jobs are fragile on reload/crash; cannot scale horizontally.
- **Severity:** Medium (prototype), High (productization)
- **Recommended solution:** Keep for prototype; plan durable queue later. Do not block Phase 1 video-understanding on this.

### G8. Frontend drops report evidence arrays
- **File / function:** `frontend/src/services/accidentService.ts` `mapReport`
- **Description:** `evidence` and `conflictingEvidence` are forced to `[]`; VLM `timeline` is `[]`.
- **Why it matters:** Provenance visible in backend may never reach the UI.
- **Severity:** Medium
- **Recommended solution:** Map real evidence fields once backend schema is stabilized.

### G9. Evaluation stage does not run the real tracker
- **File / function:** `evaluation/stages/vehicle_tracking.py`
- **Description:** Predictions are jittered copies of GT with synthetic latency.
- **Why it matters:** Reported tracking metrics are not model measurements.
- **Severity:** High for benchmarking honesty
- **Recommended solution:** Wire evaluation to `process_video` on labeled clips before trusting numbers.

### G10. No video rotation / VFR handling
- **File / function:** `video_service.inspect_video`, tracker/contact sheet
- **Description:** No orientation or VFR logic found.
- **Why it matters:** Phone videos often carry rotation tags; VFR breaks `frame/fps` time.
- **Severity:** Medium
- **Recommended solution:** Normalize orientation during ingest; prefer PTS timeline.

---

## H. Existing tests

### Inventory

| File | Focus |
|---|---|
| `tests/test_api_integration.py` | Health, upload, analyze, list/delete, aliases |
| `tests/test_video_pipeline.py` | Upload/playback/validation, adapter wiring, failure/retry, claim races, contact sheets, malformed reports |
| `tests/test_pipeline_configuration.py` | Backend auto selection, paths, BM25, frame sampling, candidates, citations, damage no-fake-prices |
| `tests/test_reasoning_provider.py` | Provider URL/model resolution, truncation handling |
| `tests/test_laws_api.py` | Browse/search/facets/corpus errors |
| `tests/test_damage_*` | Formatting, overlays, image serving |
| `tests/test_model_cost.py` | Usage/cost accounting |
| `tests/test_evaluation_framework.py` | Metrics helpers, router, validators |
| `frontend/src/utils/format.test.ts` | Small frontend util test |

### Results (executed 2026-12-01)

```text
uv run pytest tests/ -v
98 passed in 9.45s
```

### Limitations

- Tests use doubles/mocks for YOLO, VLM, RAG, and reasoning; they do **not** prove real GPU inference quality.
- No integration test loads `yolo11x.pt` against a real accident video in CI.
- No PTS/VFR correctness tests.
- No measured tracking ID-switch / MOTA suite against real predictions.
- Audit host had **no CUDA**, so local Qwen2-VL could not be smoke-tested.

---

## I. Risks and technical debt

1. **Video-understanding quality is gated by sparse/uneven sampling and approximate timestamps.**
2. **Observation vs inference boundaries can blur** when heuristic candidates and free-text VLM/LLM outputs are chained without structured provenance.
3. **Backend-dependent VLM behavior** makes model comparison and regression tracking difficult.
4. **Synthetic evaluation** risks false confidence if README/eval artifacts are treated as measured performance.
5. **Dual VLM config namespaces** (`VIDEO_VLM_*` vs damage `VLM_API`) confuse operators.
6. **Empty scaffold directories and stale docs** increase onboarding risk; prefer code + this Phase 0 set.
7. **Single-process inference lock** will become a bottleneck once video jobs get heavier (dense tracking + temporal VLM).
8. **Untracked `src/vehicle_tracking/README.md`** already documents tracking honestly; should be kept and eventually committed with Phase 0 docs.

---

## J. Recommended next steps

### Address in Phase 0 (this audit) — done / documentation only
- Map actual pipeline and classify capabilities.
- Document timestamp, sampling, tracking, VLM, and integration gaps.
- Preserve existing unfinished work; do not rewrite modules.

### Phase 1 progress
1. ~~Canonical frame index with reliable timestamps (PTS where possible).~~ **Done in Phase 1A** (`src/video_index/`, `docs/canonical-frame-index.md`).
2. ~~Shared sampling interface for local and hosted VLM.~~ **Done in Phase 1B** (`src/video_index/sampler.py`, `docs/shared-vlm-sampler.md`).
3. Structured video observations (vehicle IDs, frame refs, timestamps, confidence, uncertainty) *(next)*.
4. Event-biased frame selection using tracking candidates without treating them as proven collisions. *(partially covered by Phase 1B sampler; deeper event detection remains later)*.
5. Real tracker/VLM evaluation harness on labeled clips.

### Postpone
- Replacing BoT-SORT with ByteTrack (benchmark first).
- Camera calibration / km/h speed claims.
- Durable distributed queues.
- Legal-reasoning prompt redesign unrelated to video evidence quality.
- Damage-module cleanup (except avoiding confusion with video VLM config).

See also:
- `docs/video-pipeline-audit.md`
- `docs/video-pipeline-architecture.md`
- `docs/phase-0-recommendations.md`
