# Canonical Video Frame Index (Phase 1A)

**Status:** Implemented
**Date:** 2026-12-02
**Package:** `src/video_index/`

This document describes the shared frame representation introduced after Phase 0. It is the foundation for later Phase 1 work (shared VLM sampler, structured observations). It does **not** replace YOLO, BoT-SORT, or VLM adapters.

---

## Schema

### `CanonicalFrame`

| Field | Type | Meaning |
|---|---|---|
| `frame_id` | `str` | Stable id: `{video_id}:{frame_index:08d}` |
| `video_id` | `str` | Owning video / accident id |
| `frame_index` | `int` | Zero-based decode order index |
| `pts_seconds` | `float \| None` | Best available presentation time in seconds |
| `timestamp_ms` | `int \| None` | Same time in integer milliseconds |
| `width` / `height` | `int` | Stored/coded frame size |
| `source.video_path` | `str` | Path used for retrieval |
| `source.retrieval` | `str` | Currently `sequential_index` |
| `timestamp_quality` | enum | See below |
| `rotation_degrees` | `int` | Container/display rotation metadata (pixels not rewritten) |
| `display_width` / `display_height` | `int \| None` | Size after accounting for 90°/270° rotation tags |

### `FrameIndex`

Container-level object holding ordered `CanonicalFrame` values plus:

- `fps`, `fps_is_reliable`
- `timing_mode`: `constant_fps` | `variable_fps` | `unknown`
- `duration_seconds`
- `rotation_degrees`, codec, `probe_backend`
- `limitations`: human-readable caveats

Persisted as JSON at:

```text
data/accidents/<accident_id>/frame_index.json
```

---

## Timestamp extraction strategy

Preference order:

1. **ffprobe** (`ffprobe -show_frames`) when installed and able to read the stream.
   - Prefer `pts_time` (or `pkt_pts_time`) → quality `exact`
   - Else `best_effort_timestamp_time` → quality `best_effort`
2. **OpenCV sequential decode** fallback.
   - `timestamp = frame_index / fps` when FPS is valid → quality `estimated`
   - Missing/invalid FPS → quality `unavailable` (null times)

Additional rules:

- Missing individual PTS values may be filled from neighboring PTS cadence or FPS and marked `estimated`.
- VFR is detected from `avg_frame_rate` vs `r_frame_rate` disagreement and/or irregular PTS deltas.
- Rotation is read from stream tags / displaymatrix (ffprobe) or OpenCV orientation metadata when present.
- **Pixels are not auto-rotated** in Phase 1A; rotation is recorded and listed under `limitations`.

OpenCV `CAP_PROP_POS_FRAMES` seeking is **not** used for canonical indexing or contact-sheet sampling anymore. Sampling now decodes sequentially and selects by index.

---

## Timestamp quality semantics

| Value | Meaning | Safe use |
|---|---|---|
| `exact` | Decoder/container provided PTS | Align events, overlays, VLM captions |
| `best_effort` | Only best-effort timestamp available | Prefer over estimate; still not guaranteed |
| `estimated` | Derived (often `frame_index / fps`) | Acceptable for CFR demos; mark uncertainty |
| `unavailable` | No usable time | Do not invent wall-clock claims |

Downstream stages must not treat `estimated` / `unavailable` as exact real-world timing.

---

## M1 additions (video ingestion & preprocessing)

All additive and optional; pre-M1 `frame_index.json` files load with these fields as `None`/empty.

| `FrameIndex` field | Source | Meaning |
|---|---|---|
| `pixel_format` | ffprobe `pix_fmt` | e.g. `yuv420p` |
| `container_format` | ffprobe `format_name` | e.g. `mov,mp4,m4a,3gp,3g2,mj2`, `mpegts` |
| `start_time_seconds` | ffprobe stream `start_time` | Timestamps are **not** shifted to 0; a non-zero start is listed under `limitations` |
| `container_frame_count` | ffprobe `nb_frames` / OpenCV `CAP_PROP_FRAME_COUNT` | Header-declared count; compared with decoded frames by validation |
| `stream_index`, `streams` | ffprobe | Chosen video stream + summary of all streams (`codec_type`, `codec_name`, `attached_pic`) |
| `timestamps_monotonic` | computed | `False` when PTS repeat or decrease (decode order is kept) |
| `decode_warnings` | ffprobe stderr | Decoder/demuxer messages (e.g. `partial file`), capped at 20 lines |
| `source_file_size_bytes` | filesystem | Size of the indexed source file |

Other M1 behaviour:

- **Stream selection:** the first video stream that is *not* cover art (`disposition.attached_pic`) is indexed; `-select_streams` uses its absolute index.
- **No video stream:** `NoVideoStreamError` from the probe; `build_frame_index` raises `ValueError("The uploaded file is not a readable video. (ffprobe: The file contains no video stream (streams found: audio).)")`.
- **Empty file:** `build_frame_index` raises `ValueError("The video file is empty (0 bytes).")` before probing.
- **Error messages** strip the server directory from ffprobe output so API clients never see filesystem paths.
- **OpenCV fallback** now records the FourCC (`codec_name`, e.g. `fmp4`) and `container_frame_count`.
- **Validation** (`src/video_index/validation.py`) and **frame export** (`src/video_index/export.py`) build on the index; see `docs/architecture/m1_video_ingestion.md`.

`legacy_metadata()` (upload metadata stored in the DB) gains `codec_name`, `pixel_format`, `container_format`, `start_time_seconds`, `container_frame_count`, `timestamps_monotonic`, `decode_warning_count`, `streams`; `inspect_video` also adds `validation`.

---

## Frame retrieval

```python
from src.video_index import build_frame_index, get_frame_bgr

index = build_frame_index("clip.mp4", video_id="accident-123")
frame = index.get("accident-123:00000004")
image_bgr = get_frame_bgr(index, frame.frame_id)
```

Retrieval walks the file sequentially to the requested `frame_index`. This is slower than seek APIs but avoids inaccurate random access on compressed video.

---

## How existing modules consume the index

| Module | Integration |
|---|---|
| `api/services/video_service.py` | `inspect_video` / upload persistence builds index + additive metadata |
| `api/routers/accidents.py` | Upload writes `frame_index.json`; stores `frame_index_path` |
| `api/services/tracking_service.py` | Loads/builds index; trajectory points gain `frame_id`, `timestamp_ms`, `timestamp_quality` while keeping `timestamp` |
| `video_understanding/contact_sheet.py` | Uses index timestamps; sequential decode instead of OpenCV seek |
| `video_understanding/analyze_video.py` | `get_video_duration` prefers index duration when available |
| Frontend tracking player | Still uses `timestamp` seconds; additive fields are backward compatible |

### Compatibility notes

- Legacy metadata keys remain: `fps`, `frame_count`, `width`, `height`, `duration_seconds`.
- Additive keys: `timing_mode`, `fps_is_reliable`, `rotation_degrees`, `display_*`, `probe_backend`, `timestamp_quality_summary`, `limitations`, `frame_index_path`.
- Tracking frame objects keep `frame` + `timestamp` and add provenance fields.
- No tracker/VLM/API contract breakage intended for existing clients that ignore unknown fields.

---

## Known limitations

1. Full ffprobe frame listing on very long videos can be slow (prototype trade-off for accuracy).
2. If ffprobe is missing or cannot decode a codec, the system falls back to estimated OpenCV timing.
3. Rotation metadata is recorded, not applied to pixel buffers.
4. ~~Local Qwen2-VL still samples via `qwen_vl_utils` internally.~~ **Resolved in Phase 1B:** both providers consume shared sampler frames (`docs/shared-vlm-sampler.md`).
5. Legacy consumers that still require a positive `fps` will reject videos where FPS cannot be recovered or estimated (`legacy_metadata()` raises).
6. Annotated tracker MP4 writing still uses container FPS from Ultralytics/OpenCV path inside `tracker.py` (unchanged intentionally).

---

## Test coverage

File: `tests/test_frame_index.py`

Covers:

1. Stable frame IDs
2. Timestamp ms/seconds conversion
3. Constant-FPS video
4. Variable-FPS fixture via ffmpeg concat (skipped if ffmpeg/ffprobe cannot create/read it)
5. Missing timestamps → estimated fill
6. Missing FPS metadata → unavailable + legacy rejection
7. Rotation metadata (displaymatrix)
8. Compatibility with `sample_frames` / inspect metadata
9. Retrieval by `frame_id`
10. Upload persistence of `frame_index.json`

Also updated: `tests/test_video_pipeline.py` upload metadata assertion for additive fields.

**Suite result (2026-12-02):** `109 passed` (`uv run pytest tests/`).

---

## Public API

```python
from src.video_index import (
    build_frame_index,
    load_frame_index,
    save_frame_index,
    load_or_build_frame_index,
    get_frame_bgr,
    CanonicalFrame,
    FrameIndex,
    TimestampQuality,
    TimingMode,
)
```
