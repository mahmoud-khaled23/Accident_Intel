# Shared VLM Frame Sampler (Phase 1B)

**Status:** Implemented
**Date:** 2026-12-02
**Module:** `src/video_index/sampler.py`

Phase 1B makes frame selection **provider-independent**. Local Qwen and hosted OpenAI-compatible vision paths consume the same canonical frame IDs for identical sampler configuration.

---

## Architecture

```text
FrameIndex (Phase 1A)
    │
    ▼
sample_frame_refs(index, SamplerConfig, tracking_data?)
    │  deterministic SampleResult + frame_ids + reasons
    ▼
materialize_frames(index, sample)
    │  explicit FrameRetrievalError on decode failure
    ▼
┌──────────────────────┬──────────────────────────┐
│ local Qwen adapter   │ hosted vision adapter    │
│ (frame list → video) │ (contact sheets/images)  │
└──────────────────────┴──────────────────────────┘
```

Entry point in production:

`src/api/services/vlm_service.py` → `_prepare_shared_sample()` once per analysis → dispatch to local or hosted adapter.

The sampler decides **which** frames. Providers only format and infer.

---

## Sampling strategies

Configured by `VIDEO_VLM_SAMPLE_STRATEGY` / `vlm_sample_strategy`:

| Strategy | Behavior |
|---|---|
| `uniform` | Evenly spaced indices across the full clip |
| `dense` | Fixed interval (`vlm_dense_interval_seconds`) across the timeline, capped by `vlm_n_frames` |
| `event_biased` | Dense samples around heuristic candidate times + reserved uniform coverage |
| `auto` | `event_biased` when candidates exist, otherwise `uniform` |

### Event sources

Candidate times are extracted from tracking `accident_candidates`:

- `overlap_frame`
- `relative_motion.frame`
- deceleration frames

These are labeled `candidate_*` and documented as **not confirmed collisions**.

### Uniform fallback

Even in event-biased mode, the sampler reserves:

- at least `vlm_min_uniform_frames`
- and at least `ceil(vlm_n_frames * vlm_min_uniform_coverage)`

so coverage does not collapse to a single heuristic window.

---

## Configuration

| Setting / env | Default | Meaning |
|---|---|---|
| `VLM_N_FRAMES` | `4` | Max selected frames |
| `VIDEO_VLM_SAMPLE_STRATEGY` | `auto` | Strategy |
| `VIDEO_VLM_DENSE_INTERVAL_SECONDS` | `0.5` | Dense cadence |
| `VIDEO_VLM_EVENT_PRE_SECONDS` | `1.0` | Seconds before candidate |
| `VIDEO_VLM_EVENT_POST_SECONDS` | `1.5` | Seconds after candidate |
| `VIDEO_VLM_EVENT_FRAMES_PER_WINDOW` | `4` | Samples per candidate window |
| `VIDEO_VLM_MIN_UNIFORM_FRAMES` | `2` | Minimum uniform anchors |
| `VIDEO_VLM_MIN_UNIFORM_COVERAGE` | `0.25` | Fraction of max frames reserved for uniform |

Sampling is independent of `VIDEO_VLM_API` (`local` / `openai` / `auto`).

---

## Selected-frame metadata

Each selected frame carries:

- `frame_id`
- `frame_index`
- `timestamp_seconds` / `timestamp_ms`
- `timestamp_quality`
- `reason` (`uniform`, `uniform_fallback`, `dense`, `event_window`, …)
- optional `event_label`

---

## Provider integration

### Hosted

`hosted.analyze_hosted(..., materialized_frames=..., sample_meta=...)`

- No provider-side sampling.
- Builds contact sheets / thumbnails from shared frames.
- Captions include timestamps (or `unavailable`) and `frame_id`.

### Local Qwen

`analyze_video.analyze(..., materialized_frames=..., sample_meta=...)`

- Passes selected RGB frames as a Qwen video **frame list**.
- Does **not** pass `"nframes"` against the original file path (that would re-sample).
- May pad the last frame once to satisfy Qwen’s even-frame factor. Padding is model adaptation only; `SampleResult.frame_ids` remain unchanged.

CLI still supports the legacy file+`nframes` path when materialized frames are omitted.

---

## Error handling

- Empty selection → error.
- Failed decode of any selected frame → `FrameRetrievalError` with `missing_frame_ids`.
- No silent skipping of selected frames.
- Unavailable timestamps remain `None` / quality `unavailable` (not invented as fake seconds in metadata).

---

## Limitations

1. Structured VLM observations (JSON schema) are **not** implemented (Phase 1C).
2. Local Qwen may duplicate the last selected frame in the tensor for FRAME_FACTOR alignment; the shared ID list is still authoritative.
3. Event windows depend on tracking heuristics and can miss events when candidates are empty or wrong.
4. Default `VLM_N_FRAMES=4` remains conservative for hosted token budgets; raise it for denser analysis.
5. Contact-sheet CLI path uses uniform shared sampling only.

---

## Tests

`tests/test_shared_sampler.py` covers:

- uniform / dense / event-biased
- uniform fallback and overlapping windows
- short / long videos
- missing timestamps
- failed retrieval
- deterministic selection
- identical frame IDs for local vs hosted adapters (mocked providers, no GPU/API)

Related pipeline tests updated for the Qwen frame-list contract.
