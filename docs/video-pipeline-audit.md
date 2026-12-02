# Phase 0 — Existing Video Pipeline Audit

**Date:** 2026-12-01
**Scope:** Audit and assessment only. No model replacement, no API contract changes, no Phase 1 implementation.
**Method:** Source-code tracing, config inspection, and existing pytest execution. Real YOLO/Qwen inference was **not** benchmarked in this environment (CUDA unavailable).

---

## 4.1 Video ingestion

### What exists (verified)

| Check | Finding |
|---|---|
| Upload entry | `POST /api/accidents/upload` and `POST /api/accidents/{id}/video` in `src/api/routers/accidents.py` |
| Validation | Extension allow-list `.mp4` / `.mov` / `.webm`; streamed write with size cap `MAX_UPLOAD_MB` (default 500); empty file rejected |
| Decode check | `video_service.inspect_video()` opens with OpenCV, requires finite positive fps/frame_count/width/height, reads one frame |
| Storage | `data/accidents/<id>/video-<uuid>.<ext>`; atomic `.part` → rename |
| Metadata stored | fps, frame_count, width, height, duration_seconds (`frame_count / fps`) |
| Retrieval | `GET /api/accidents/{id}/video` via `FileResponse` (range support via Starlette) |
| Corrupted / unsupported | Unsupported suffix → 415; undecodable → 400 and temp file cleaned |

### Gaps

| Check | Finding |
|---|---|
| Codecs | Extension-only gate; codec compatibility left to OpenCV/browser |
| Rotation | **Not handled.** No orientation metadata normalization found |
| Variable frame rate | **Not handled.** Assumes constant OpenCV FPS |
| PTS timestamps | **Not used.** All times derive from `frame_index / fps` |
| Accurate duration | Relies on `CAP_PROP_FRAME_COUNT` / `CAP_PROP_FPS`, which can be wrong for some containers |

### Timestamp preservation verdict

**The system does not preserve presentation timestamps.** Tracking overlays and hosted VLM captions use approximate times. For CFR videos with trustworthy container metadata this is often acceptable; for VFR / poorly muxed phone video it is not reliable.

---

## 4.2 Frame extraction and sampling

### Libraries

- Tracking path: OpenCV sequential `cap.read()` every frame.
- Hosted VLM path: OpenCV `CAP_PROP_POS_FRAMES` seeks in `contact_sheet.sample_frames`.
- Local VLM path: video path handed to Qwen via `qwen_vl_utils.process_vision_info` (torchvision/decord backends); even frame count enforced.

### Sampling strategy

| Path | Strategy | Default |
|---|---|---|
| Tracking | No sampling — all decoded frames | N/A |
| Hosted VLM | Uniform indices `round(i * (total-1)/(n-1))` | `VLM_N_FRAMES=4` |
| Local VLM | Even `nframes` into Qwen video sampler | API uses same `vlm_n_frames` setting (default 4); CLI defaults to 32 |

### Identifiers and provenance

- Tracking frames keyed by integer `frame_idx` starting at 0.
- API trajectories add `timestamp = frame / fps`.
- Hosted sheets label panels with approximate seconds.
- No stable content hash / media UUID beyond accident id + file name.
- Failed hosted seeks are **silently skipped** → possible under-sampling without error.

### Repeated decoding

- Upload inspect decodes metadata + 1 frame.
- Tracking re-opens and decodes the full video.
- VLM (hosted or local) opens/decodes again independently.
- **Verified inefficiency:** full decode at least twice per analysis (tracking + VLM), plus upload inspect.

### Missed-event risk

**High for hosted default (4 frames).** Uniform sampling can miss short collisions. Tracking candidates are appended to prompts as text context, but the VLM may still lack visual evidence of the impact frames if they were not sampled.

---

## 4.3 Vehicle detection

| Item | Value | Status |
|---|---|---|
| Implementation | `ultralytics.YOLO` in `tracker.process_video` | Implemented |
| Weights | `weights/vehicle_tracking/yolo11x.pt` (~115 MB present) | Present on disk |
| Model family | YOLO11x | Verified in code/comments |
| Classes | COCO `[2,3,5,7]` → car, motorcycle, bus, truck | Verified |
| Confidence | `CONF = 0.25` | Verified |
| NMS IoU | `0.5` | Verified |
| Inference size | `IMGSZ = 1024` | Verified |
| Device | No explicit `device=`; Ultralytics/PyTorch auto | Assumption: CUDA if available |
| GPU utilization (this host) | CUDA unavailable during audit | Not measured |
| Latency | Not measured on real video here | Unknown |
| Poor lighting / occlusion / camera motion | No labeled robustness suite wired to real model | Unknown / unevaluated |

**Phase 0 rule:** do not replace YOLO11x. Benchmark later if needed.

---

## 4.4 Vehicle tracking

| Question | Answer |
|---|---|
| Is tracking implemented? | **Yes** — real Ultralytics `model.track(... persist=True, tracker="botsort.yaml")` |
| Algorithm | **BoT-SORT** (Ultralytics packaged `botsort.yaml`), not ByteTrack |
| ReID | Default config has `with_reid: False` (Ultralytics package default; no custom yaml in repo) |
| Track ID source | `result.boxes.id` from Ultralytics |
| Stability | Persist within one `process_video` call; fresh YOLO load per job → IDs not stable across retries |
| Lost-track recovery | Delegated to BoT-SORT buffer (Ultralytics defaults; `track_buffer: 30` in packaged yaml) |
| ID switches | Possible under occlusion; not measured on real outputs |
| Persistence | Raw JSON on disk + normalized `tracking_data` in SQLite; annotated MP4 on disk |
| Identity meaning | **Video-local hypothesis only** — not real-world vehicle identity |

ByteTrack / BoT-SORT bake-off is appropriate later; **do not replace now**.

---

## 4.5 Motion and trajectory analysis

### Implemented

- Per-frame bbox + center + detector confidence per track.
- Pixel speed = center displacement / frame_delta (`calculate_speeds`).
- Abrupt deceleration heuristic (≥ 50% relative pixel-speed drop).
- Relative closing heuristic (≥ 15% distance shrink over lookback=5).
- Pair suspicion score combining overlap / closing / deceleration booleans.
- `summarize_tracking()` explicitly refuses to invent physical speeds.

### Not implemented

- Trajectory smoothing (Kalman/spline beyond tracker internals).
- Acceleration as a first-class exported feature for API/UI.
- Camera calibration / homography / ground plane.
- Perspective correction.
- Real-world speed in km/h.

### Critical rule (confirmed by code)

**Pixel-space movement must not be presented as accurate real-world km/h.** Current backend summary text respects this. Any future UI/API that shows “speed” without calibration would be incorrect.

---

## 4.6 VLM integration

### Providers

| Mode | Provider / model | Trigger |
|---|---|---|
| Mock | Hard-coded narrative | `VLM_MOCK=true` |
| Local | `Qwen/Qwen2-VL-7B-Instruct` (configurable `VLM_MODEL_ID`) | `VIDEO_VLM_API=local` or `auto` with CUDA |
| Hosted | OpenAI-compatible vision chat model (`VIDEO_VLM_MODEL`) | `VIDEO_VLM_API=openai` or `auto` without CUDA |

Local execution is architecturally supported (`device_map="auto"`, CUDA required). It could not be executed on the audit machine (no CUDA).

### Inputs

- Local: native video tensor path + text prompt (+ optional full tracking summary JSON).
- Hosted: JPEG contact sheets / thumbnails + compact tracking context JSON.
- Prompts instruct observation-only behavior and use of “unclear” for missing evidence (`prompts.py`, `_HOSTED_ANALYSIS_PROMPT`).

### Outputs

- Free-text sectioned report (`Scene Overview`, `Chronological Events`, …).
- **Not** a validated structured JSON schema in the API path.
- CLI supports `--prompt-mode json` checklist-style prompt; API path does not use it.

### Operational characteristics

| Topic | Finding |
|---|---|
| Timestamps in output | Requested in prompts; grounded only as well as sampled frame labels |
| Vehicle ID consistency | Tracking IDs injected into prompt; model told to use only when correspondence is clear |
| Observation vs inference | Prompted, but free text is not machine-enforced |
| Retries | Hosted client `max_retries=1`, timeout 180s |
| Cost | `record_usage` instrumentation present for hosted/local stages |
| Latency / cost numbers | Not measured in Phase 0 |
| Configurable provider interface | Present at settings/backend level; local vs hosted adapters already split |

### Sampling sufficiency

**Current default hosted sampling is insufficient for reliable temporal event understanding.** Local quality depends on `n_frames` and Qwen’s internal sampler; API default of 4 is thin for accidents.

Hybrid direction (local + hosted + comparable interface) matches the existing skeleton and should be refined in Phase 1 without discarding adapters.

---

## 4.7 Video-to-reasoning integration

```text
tracking_data ──► VLM prompt context
vlm_description ──► RAG query ──► laws
vlm_description + summarize_tracking(tracking) + laws + user context ──► reasoning report
```

### What is preserved

- Track IDs and sampled bboxes into reasoning via `summarize_tracking`.
- Accident candidates (heuristic) into VLM/reasoning context.
- Retrieved law passages into reasoning.
- Partial stage results on failure (tracking/VLM/laws kept when later stage fails).

### What is lost or weakened

| Issue | Evidence |
|---|---|
| No structured event timeline object | VLM output is prose string `vlm_description` |
| Weak frame provenance into legal stage | Laws retrieve on free text, not frame-linked observations |
| Frontend evidence wipe | `mapReport` sets `evidence: []`, `conflictingEvidence: []` |
| Frontend VLM timeline empty | `timeline: []` in mapping |
| Confidence not calibrated | Reasoning `confidence` is model-reported; validated structurally, not empirically |
| Unsupported conclusions possible in free text | Validator checks schema, citation membership, known track IDs — not factual grounding of each claim |
| Mock tracking schema divergence | Mock trajectories omit timestamps / candidates / dimensions |

### Separation of concerns

Prompts attempt to keep visual observations separate from legal conclusions, but the stored intermediate between VLM and reasoning is unstructured text. That is the main information-loss seam for Phase 1 to fix.

---

## 4.8 Performance and reliability

| Area | Assessment |
|---|---|
| CPU / GPU utilization | Not profiled. Local VLM requires CUDA; tracking can run CPU but will be slow at imgsz 1024 every frame |
| Memory | Local Qwen2-VL-7B FP16 is memory-heavy; serialized by `_inference_lock` intentionally |
| Processing time | Unknown on real videos here |
| Frame extraction bottlenecks | Full-video decode for tracking; seek-based hosted sampling; second decode for VLM |
| Background jobs | In-process BackgroundTasks; restart → failed; one job at a time |
| Error handling | Stage-tagged failures persisted; empty VLM stops before RAG/reasoning (tested) |
| Large videos | 500 MB upload cap; every-frame tracking cost grows linearly with frames |
| Scalability | Single worker assumption; not multi-tenant ready |

### Reliability positives (verified by tests)

- Atomic analysis claim prevents duplicate jobs.
- Retry clears stale results.
- Invalid uploads cleaned up.
- Malformed reasoning fails closed rather than crashing the API contract.
- Local-without-GPU fails with partial tracking preserved.

---

## Audit summary table

| Area | Works now? | Main risk |
|---|---|---|
| Ingestion | Yes for common CFR MP4/WebM | Rotation/VFR/PTS |
| Tracking | Yes in code | Unmeasured ID quality; every-frame cost |
| Trajectories | Yes (pixel space) | Misread as physical speed |
| VLM | Yes adapters | Sparse sampling; free-text only; backend divergence |
| Reasoning bridge | Yes wiring | Provenance loss; unstructured observations |
| Evaluation | Metrics code exists | Tracking eval is simulated |

---

## What Phase 0 deliberately did **not** change

- No YOLO / tracker replacement.
- No VLM provider migration.
- No database schema redesign.
- No frontend rebuild.
- No destruction of existing untracked `src/vehicle_tracking/README.md`.
