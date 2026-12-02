# Phase 0 Recommendations

**Date:** 2026-12-01
**Status:** Phase 0 complete. Phase 1A (canonical frame index) and Phase 1B (shared VLM sampler) implemented — see `docs/canonical-frame-index.md` and `docs/shared-vlm-sampler.md`.
**Companion docs:** `PROJECT_UNDERSTANDING.md`, `video-pipeline-audit.md`, `video-pipeline-architecture.md`, `canonical-frame-index.md`, `shared-vlm-sampler.md`

---

## 1. Current architecture assessment

Accident-Intel already has a coherent prototype pipeline:

**upload → YOLO11x+BoT-SORT tracking → VLM description → RAG laws → LLM reasoning → React UI**

The skeleton is sound for a research prototype:

- Real CV and VLM adapters exist (not only mocks).
- Backend selection for local vs hosted VLM is configurable.
- Pipeline stages persist partial results and expose status to the UI.
- Tests (98 passing) cover API contracts, failure modes, and several heuristics with doubles.

The main weakness is **video understanding depth and provenance**, not absence of modules:

- Timestamps are approximate (`frame / fps`), not PTS-based.
- Hosted VLM defaults sample too few frames.
- Local and hosted VLM paths diverge in sampling and prompts.
- VLM output is free text, so later stages lose frame/vehicle-linked structure.
- Tracking/VLM quality is largely unmeasured on real labeled footage.
- Jobs are in-process and single-threaded for inference.

Verdict: **preserve the pipeline topology; harden the video-understanding core before expanding legal or commercial features.**

---

## 2. Existing capabilities worth preserving

1. `accident_service.run_analysis_pipeline` stage machine and partial persistence.
2. YOLO11x + BoT-SORT tracking implementation and trajectory schema.
3. Explicit pixel-space limitations in `summarize_tracking`.
4. Observation-cautious VLM prompts.
5. `VIDEO_VLM_API` auto/local/openai selection and React override.
6. Atomic `claim_analysis` / retry / restart recovery behavior.
7. Reasoning citation and track-ID validation guards.
8. Tracking overlay UX on the original video.
9. Separation of damage workflow from video pipeline.
10. Existing pytest video-pipeline contract suite.

Do **not** rewrite these solely for stylistic preference.

---

## 3. Critical issues to fix (Phase 1 priority)

Ordered by impact on video-understanding correctness:

| Priority | Issue | Why critical |
|---|---|---|
| P0 | Canonical frame timeline (prefer PTS; always store `frame_id`) | Every downstream claim depends on time alignment |
| P0 | Shared sampling interface for local + hosted VLM | Backend choice must not silently change evidence |
| P0 | Increase / adapt temporal sampling beyond default 4 frames | Impact events are easy to miss |
| P0 | Structured VLM observations with vehicle IDs, frame refs, timestamps, uncertainty | Stops provenance loss into RAG/reasoning/UI |
| P1 | Fail loudly on under-sampled hosted extraction | Silent skipped seeks hide missing evidence |
| P1 | Real evaluation clips for detection/tracking/VLM recall of events | Prevents optimizing on vibes or simulated metrics |
| P1 | Keep candidate heuristics clearly labeled; tighten temporal co-occurrence | Reduces false context injection |
| P2 | Map frontend evidence fields instead of dropping them | Makes provenance reviewable |
| P2 | Track-class majority vote | Small quality win |

---

## 4. Improvements that can wait

- Replacing BoT-SORT with ByteTrack (benchmark first; no evidence yet that replacement is required).
- Camera calibration and km/h speed estimation.
- Durable distributed job queue / multi-GPU workers.
- Serving annotated tracked MP4 (overlay path is fine for now).
- Deep legal-reasoning prompt redesign unrelated to better visual evidence.
- Damage-module cleanup (except documenting `VLM_API` vs `VIDEO_VLM_*` confusion).
- Database migration off SQLite.
- Filling empty scaffold directories (`perception/`, `ui/`, etc.) without a concrete need.

---

## 5. Recommended technical architecture for Phase 1

Build on the current pipeline; insert structure rather than replacing stages.

```mermaid
flowchart TD
    A[Video ingestion] --> B[Video preprocessing]
    B --> C[Frame indexing]
    C --> D[Vehicle detection]
    D --> E[Vehicle tracking]
    E --> F[Motion and trajectory analysis]
    F --> G[Accident event detection]
    G --> H[Temporal VLM analysis]
    H --> I[Event and evidence fusion]
    I --> J[Structured accident reconstruction]
    J --> K[Existing legal reasoning]
```

### Phase 1 design rules

1. Keep YOLO11x and BoT-SORT unless benchmarks show a clear failure mode.
2. Introduce a `FrameIndex` abstraction: `frame_id`, `pts_seconds` (or best-effort timestamp + quality flag), optional thumbnail path.
3. Event detection starts from existing `accident_candidates`, but outputs **time windows**, not liability.
4. VLM provider interface:
   - input: selected frames/clips + tracking context + prompt profile
   - output: structured observations (JSON schema) + raw text for audit
5. Fusion writes a reconstruction object consumed by current reasoning with minimal API breakage (add fields first; deprecate free-text-only later).
6. Never emit calibrated speed without calibration metadata.
7. Keep local and hosted providers configurable; no hardcoded keys/paths.

### Proposed Phase 1 deliverables (implementation, after approval)

1. Frame index + timestamp quality flags.
2. Shared sampler used by hosted path and (where practical) aligned with local `nframes` selection policy.
3. Structured observation schema + VLM output parser/validator.
4. Event-window sampling strategy driven by tracking candidates + uniform coverage backup.
5. Evaluation harness that runs **real** tracker (and optionally VLM) on a small labeled set.
6. Documentation updates and regression tests for new contracts.

---

## 6. Dependencies and blockers

| Dependency | Notes |
|---|---|
| NVIDIA GPU + CUDA | Required to validate local Qwen2-VL path; unavailable during this Phase 0 host audit |
| Hosted vision credentials | Required to validate hosted path against real providers |
| Labeled accident clips | Needed for event-recall and tracking quality measurement |
| Law corpus (`RAG_OUT_DIR`) | Needed for full end-to-end runs; not required for pure CV/VLM Phase 1 core |
| Decision on structured observation schema | Product/engineering agreement before changing API response shapes |
| Preserve untracked `src/vehicle_tracking/README.md` | Already valuable; commit with Phase 0 docs when ready |

---

## 7. Estimated implementation effort

Rough engineering estimates for one experienced engineer familiar with the repo. Not calendar commitments.

| Workstream | Effort | Notes |
|---|---|---|
| Frame indexing + ingest timestamp hardening | 3–5 days | Includes tests; FFmpeg optional |
| Shared sampling + under-sample failure handling | 2–4 days | |
| Structured VLM observations + schema validation | 4–7 days | Largest design surface |
| Event-window selection using candidates | 2–3 days | |
| Real tracking evaluation harness (small set) | 3–5 days | Data prep may dominate |
| Frontend provenance mapping | 1–2 days | After schema stable |
| Docs + regression tests | 2–3 days | |

**Phase 1 core (indexing + sampling + structured observations + tests):** roughly **2–3 weeks**.
Calibration, tracker replacement bake-off, and durable queues: separate later phases.

---

## 8. Suggested implementation order

```text
1. Agree Phase 1 scope and observation schema (review meeting)
2. FrameIndex + timestamp quality on ingest/tracking normalization
3. Shared sampler + raise analysis defaults + fail on under-sampling
4. Structured VLM output path (parser + DB field) while keeping raw text
5. Event-window sampling using accident_candidates + uniform backbone
6. Wire reasoning to prefer structured observations (compat with text)
7. Real tracker evaluation smoke harness
8. Frontend mapping of evidence/timeline fields
9. Only then consider tracker bake-off / calibration experiments
```

Stop conditions before each step: preserve existing APIs or document contract changes; do not remove mock modes; do not block damage workflow.

---

## 9. Explicit non-goals until approved

- No Phase 1 coding in this Phase 0 pass.
- No YOLO/BoT-SORT replacement.
- No provider lock-in to a single hosted model.
- No claiming km/h speeds.
- No treating track IDs as real-world identity.
- No rewriting RAG/legal modules ahead of video evidence quality.

---

## 10. Review checklist for stakeholders

- [ ] Confirm video understanding remains the top priority over legal/damage work.
- [ ] Approve structured observation schema direction.
- [ ] Confirm whether FFmpeg may be introduced for PTS/orientation preprocessing.
- [ ] Identify 5–20 labeled clips for evaluation.
- [ ] Confirm GPU machine for local VLM validation.
- [ ] Approve that Phase 1 may add API fields without breaking existing clients.
- [ ] Decide when to commit Phase 0 docs + existing `src/vehicle_tracking/README.md`.
