# M1 — Video Ingestion & Preprocessing: Completion Report

**Date:** 2026-12-02
**Branch:** `feature/m1-video-ingestion` (from `main` @ `3e384a4`)
**Status:** Implemented and tested in isolation. The full suite still needs to be run on the owner's `.venv` (see §6).

---

## 1. Starting point

Phase 1A/1B already provided most of the M1 foundation in `src/video_index/`:

- ffprobe PTS-based canonical frame index with `exact` / `best_effort` / `estimated` / `unavailable` quality
- VFR detection, rotation metadata, stable `frame_id = {video_id}:{frame_index:08d}`
- shared deterministic sampler (`uniform`, `dense`, `event_biased`, `auto`) with explicit `FrameRetrievalError`
- upload pipeline: `.part` temp file → atomic rename → `inspect_video` → `frame_index.json`; `ValueError` → HTTP 400 with cleanup

M1 hardens this layer. It does not replace it.

## 2. Gaps found (reproduced with synthetic files before any change)

| # | Gap | Evidence on `main` |
|---|---|---|
| 1 | Truncated uploads accepted silently | MP4 cut to 60 %: 25 of 40 frames indexed, `duration_seconds=4.0` while frames end at 2.4 s; ffprobe `partial file` errors discarded |
| 2 | Dense sampling broken for non-zero PTS start | MPEG-TS clip with PTS 4.9–6.8 s: `dense`, `max_frames=5` → `[0]` |
| 3 | Audio-only file → vague error | `"The uploaded file is not a readable video."` with the ffprobe reason dropped |
| 4 | Metadata missing | No pixel format, start time, container format, stream list, declared frame count, decoder warnings |
| 5 | Cover-art streams | `-select_streams v:0` could index an embedded cover image |
| 6 | No resolution / FPS sanity checks | 16×16 clip accepted |
| 7 | No time-range sampling; no on-disk frame export with provenance | — |

## 3. What was implemented

### M1.1 Metadata (`probe.py`, `models.py`, `builder.py`)

- One stream probe over **all** streams; selects the first video stream that is not `attached_pic`; frames probed with its absolute index.
- New optional `FrameIndex` fields: `pixel_format`, `container_format`, `start_time_seconds`, `container_frame_count`, `stream_index`, `streams`, `timestamps_monotonic`, `decode_warnings`, `source_file_size_bytes`.
- ffprobe stderr from the frame pass is kept (capped at 20 lines) instead of being discarded.
- New `limitations` entries: non-zero start time, decoder warnings, declared-vs-decoded frame mismatch, non-monotonic PTS.
- `NoVideoStreamError` names the streams found. Empty files are rejected before probing. ffprobe error text has the server directory removed.
- The OpenCV fallback records FourCC and the header frame count.
- `legacy_metadata()` gains these fields as additive keys.

### M1.2 Timestamp-preserving extraction (`export.py`)

`export_sampled_frames(index, sample, output_dir)` reuses `materialize_frames` and writes `frame_{frame_index:08d}.png` (default, lossless, byte-reproducible) or `.jpg`, plus `frames_manifest.json`. For each frame the manifest records `frame_id`, `video_id`, `frame_index`, `pts_seconds`, `timestamp_seconds`, `timestamp_ms`, `timestamp_quality`, `sample_reason`, `event_label`, relative `image_path` and size. At the top level it records the source path and size, probe backend, timing mode, sampler config and limitations. Decode failures raise. No manifest is written for a partial result, and the source video is never modified.

### M1.3 Sampling (`sampler.py`)

- `dense` walks `[first frame timestamp, last frame timestamp]` instead of `[0, duration]` (fixes gap 2).
- `SamplerConfig.start_seconds` / `end_seconds` (optional, inclusive) give time-range sampling for every strategy. Out-of-range candidate events are dropped and reported. Missing timestamps or an empty range raise `ValueError`.
- `_select_uniform` maps positions through the (possibly filtered) frame list. `FrameIndex.by_index` falls back to a source-index search for filtered views. Behaviour on full indexes is unchanged.

### M1.4 Validation (`validation.py`, `video_service.py`)

`validate_frame_index(index, policy) → VideoValidationReport(errors, warnings)`, each issue with a stable `code`. `inspect_video` calls `validate_or_raise` before metadata is returned or persisted and adds `metadata["validation"]`.

| Code | Kind | Rule (default `VideoValidationPolicy`) |
|---|---|---|
| `no_decodable_frames` / `too_few_frames` | error | decoded frames < `min_frames` (1) |
| `resolution_too_low` | error | width < 32 or height < 32 |
| `implausible_fps` | error | fps outside 0.1–1000 |
| `incomplete_video` | error | decoded < declared by > 1 frame **and** > 5 % |
| `decoder_warnings` | warning | ffprobe printed decoder/demuxer messages |
| `frame_count_mismatch` | warning | decoded > declared |
| `very_short_video` | warning | duration < 1 s |
| `duration_unavailable`, `fps_unavailable` | warning | metadata missing |
| `low_resolution` | warning | below 320×180 |
| `unusual_fps` | warning | outside 5–240 fps |
| `variable_frame_rate` | warning | VFR detected |
| `timestamps_not_exact` | warning | any `estimated` / `unavailable` timestamps |
| `non_monotonic_timestamps` | warning | PTS repeat or go backwards |

`VideoValidationError` subclasses `ValueError`, so the existing router already returns **HTTP 400** with the message and removes the stored file and `frame_index.json`. **No router, schema, DB or frontend change was needed.**

Rejection of truncated files is a deliberate decision: continuing would persist a duration and frame references that do not match the file. To accept damaged footage instead, relax `max_missing_frame_ratio` in the policy.

## 4. Reused modules

`build_frame_index`, `CanonicalFrame` / `FrameIndex`, `materialize_frames`, `SamplerConfig` / `sample_frame_refs`, `inspect_video` / `persist_frame_index_for_video`, the router's `ValueError → 400` cleanup path, and the existing ffmpeg-fixture test style.

## 5. Files changed

| File | Change |
|---|---|
| `src/video_index/probe.py` | All-stream probe, cover-art-safe selection, `pix_fmt` / `start_time` / `format_name`, stderr capture, `NoVideoStreamError` |
| `src/video_index/models.py` | Optional M1 fields (+ JSON round-trip), additive `legacy_metadata` keys, `by_index` filtered-view fallback |
| `src/video_index/builder.py` | Populate M1 fields, new limitations, empty-file check, clearer and path-free errors, monotonicity helper |
| `src/video_index/sampler.py` | Dense timeline fix, time-range sampling, uniform over filtered views; removed now-unused `_timeline_duration` |
| `src/video_index/validation.py` | **New** — policy, report, `VideoValidationError` |
| `src/video_index/export.py` | **New** — frame export + manifest |
| `src/video_index/__init__.py` | Export new public names |
| `src/api/services/video_service.py` | Validate before returning/persisting metadata; add `validation` |
| `tests/test_m1_ingestion.py` | **New** — 42 tests |
| `evaluation/video/m1_preprocessing_benchmark.py` | **New** — reproducible benchmark |
| `evaluation/video/experiments/m1_preprocessing_20261202/` | **New** — measured JSON + README (no media) |
| `evaluation/video/reports/m1_preprocessing_20261202.md` | **New** — measurement report |
| `docs/canonical-frame-index.md`, `docs/shared-vlm-sampler.md`, `evaluation/video/README.md`, `docs/architecture/claude_agent_handoff.md` | M1 sections added |

Untouched: tracking, VLM, RAG, reasoning, damage estimation, routers, schemas, DB, frontend, all M0 artifacts.

## 6. Tests

`tests/test_m1_ingestion.py` (42 tests, synthetic fixtures only, ffmpeg-dependent tests skip if ffmpeg is missing) covers the 12 required areas:

| Requirement | Tests |
|---|---|
| CFR video | `test_cfr_metadata_is_complete_and_valid`, `test_inspect_video_returns_additive_validation_and_metadata` |
| VFR video | `test_vfr_uses_presentation_timestamps` (exact PTS 0/0.05/0.30/0.40/0.80; nominal FPS proven wrong), `test_vfr_sampling_keeps_source_timestamps` |
| Missing / unusual timestamps | `test_nonzero_start_time_...`, `test_non_monotonic_timestamps_flagged`, `test_unavailable_timestamps_warn_and_block_time_range_sampling` |
| Invalid / corrupted | `test_garbage_bytes_rejected_without_leaking_server_path`, `test_truncated_upload_rejected`, `test_audio_only_file_reports_missing_video_stream`, cover-art tests |
| Empty files | `test_empty_file_rejected`, `test_empty_index_cannot_be_sampled_or_validated_as_valid` |
| Frame-index consistency | `test_frame_index_consistency_between_index_retrieval_and_export` (frame *i* has gray level 10·*i*; verified via `get_frame_bgr` and exported PNGs; OpenCV count = ffprobe count) |
| Timestamp consistency | `test_timestamp_consistency_across_fields` |
| Sampling limits | `test_sampling_never_exceeds_max_frames` (4 strategies × 4 limits) |
| Uniform behaviour | `test_uniform_sampling_expected_positions` |
| Very short videos | `test_single_frame_video_is_accepted_with_warning` |
| Missing metadata / thresholds | `test_validation_thresholds`, `test_validation_policy_rejects_bad_configuration` |
| Backward compatibility | `test_pre_m1_frame_index_json_still_loads`, `test_default_sampler_config_is_unchanged`, plus unchanged results of existing tests |

Mutation check: with the pre-M1 `_select_dense` the non-zero-start test fails, and with the pre-M1 `video_service.py` the truncated-upload test fails. Both pass with M1.

### Results on this host (measured)

The full suite could **not** be run here: the cloud host cannot install FastAPI, pydantic-settings, httpx, aiofiles or torch. That blocks `conftest.py` and the API, reasoning, cost and pipeline-config test modules.

| Scope | Result |
|---|---|
| `tests/test_m1_ingestion.py` | **42 passed**, 0 failed, 0 skipped |
| Existing tests importable here (`test_frame_index`, `test_shared_sampler`, `test_evaluation_framework`, `test_damage_*`, `test_model_cost`), run with a local fixture shim | **35 passed**, 16 failed, 4 errors — **identical** to `main` @ `3e384a4` under the same command; all 20 failures/errors are `ModuleNotFoundError` / missing `test_client` fixture |
| Not runnable here | `test_api_integration`, `test_video_pipeline`, `test_laws_api`, `test_pipeline_configuration`, `test_reasoning_provider` |
| `ruff check` (project config) on changed files | clean |

**Required before merge:** on the M0 host, run `.venv/bin/python -m pytest -q`. The expected total is 120 + 42 = 162 if nothing regressed. The upload API tests exercise the new validation path (their 160×96 fixture passes with a `low_resolution` warning).

## 7. Measurements

See `evaluation/video/reports/m1_preprocessing_20261202.md`. Summary: synthetic M0-shaped clip, medians are decode 0.152 s, index 0.226 s, validation 0.0001 s, sampler 0.158 s, export 0.199 s. A same-host A/B against `main` shows **no speed-up** (M1 within noise, medians +7.6 % / +11.2 %). The M0 numbers come from a different host and video and are **not comparable**.

## 8. Supported / unsupported cases

| Case | Behaviour |
|---|---|
| CFR MP4/MOV/WebM, any codec ffprobe + OpenCV decode | Supported; `exact` PTS |
| VFR | Supported; per-frame PTS, `variable_frame_rate` warning |
| Non-zero start PTS (MPEG-TS, trimmed files) | Supported; timestamps kept on source timeline, limitation noted |
| Cover art / extra audio streams | Supported; real video stream chosen |
| Single-frame / < 1 s clips | Accepted with warning |
| Low resolution (≥ 32 px, < 320×180) | Accepted with warning |
| Missing PTS for some frames | Estimated from cadence, marked `estimated` (Phase 1A) |
| No ffprobe on host | OpenCV fallback, `estimated` timestamps; truncation detection only via OpenCV header count, no decoder warnings |
| Truncated / partially uploaded files | **Rejected** (`incomplete_video`) when a header frame count exists |
| Empty, garbage, audio-only, < 32 px, absurd FPS | **Rejected** with HTTP 400 |
| Rotation | Recorded only; pixels not rotated (unchanged) |

## 9. Known limitations

1. Truncation detection needs a container frame count (`nb_frames`). WebM/MKV and MPEG-TS usually lack it, so truncated files of those types are only *warned* about via decoder messages.
2. Retrieval (`materialize_frames`, `get_frame_bgr`) still decodes with OpenCV and assumes its frame order and count match ffprobe. This is verified for test fixtures, but not re-checked at upload (that would cost one extra full decode).
3. Validation thresholds are library defaults, not `Settings` values.
4. Time-range sampling is library-level and not yet exposed through API settings.
5. Timestamps are on the container's timeline. A browser `<video>.currentTime` usually starts at 0, so frontend alignment for non-zero-start files needs `start_time_seconds` (M2+/frontend work).
6. Pre-existing `event_biased` truncation can drop the last uniform anchor (documented in `shared-vlm-sampler.md`; not changed).
7. Very long videos: full ffprobe `-show_frames` decode remains O(frames) and was not benchmarked.

## 10. Recommended next step before M2

1. Run the full suite on the M0 host and confirm 162 passed (or investigate).
2. Re-run the benchmark with `--video` on the M0 clip for a like-for-like M0/M1 comparison.
3. Try a few real dashcam/phone uploads (VFR phone video, WebM, rotated) and confirm no false `incomplete_video` rejections.
4. Then merge `feature/m1-video-ingestion` and start M2 planning.
