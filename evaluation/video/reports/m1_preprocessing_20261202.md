# M1 Preprocessing Report — 2026-12-02

Preprocessing only: decode, canonical frame index, validation, shared sampler, frame export.
**No** tracking, VLM, RAG, reasoning, paid API calls, model downloads or CUDA.

## 1. Environment

| Field | Value |
|---|---|
| Host | Claude cloud workspace (Linux x86_64, 2 shared vCPU) — **not** the M0 host |
| Python | 3.13.18 (system, not `.venv`) |
| OpenCV | 5.0.0 |
| ffmpeg / ffprobe | 6.1.1 |
| Git branch | `feature/m1-video-ingestion` (base `3e384a4`) |
| Paid API calls | no |
| Model weight downloads | no |

## 2. Inputs

| Run | Video | Notes |
|---|---|---|
| Benchmark | Synthetic `testsrc2`, 640×360, 30000/1001 fps, 210 frames, H.264 (libx264 veryfast, crf 23), yuv420p | Same shape as the M0 clip; generated at run time, not committed |
| A/B | A second synthetic clip with the same spec | Used for both `main` and M1 code |

The M0 clip is a private upload that is not in the repository, so **M0's own numbers cannot be reproduced here**.

## 3. Results — benchmark (measured, 5 runs after 1 warm-up)

Source: `experiments/m1_preprocessing_20261202/m1_preprocessing_report.json`

| Stage | Median (s) | Min (s) | Max (s) | Status |
|---|---|---|---|---|
| Full OpenCV decode (210 frames) | 0.1523 | 0.1294 | 0.1727 | measured |
| Frame index (`build_frame_index`, ffprobe) | 0.2264 | 0.2054 | 0.2482 | measured |
| Validation (`validate_frame_index`) — new | 0.0001 | 0.0001 | 0.0001 | measured |
| Shared sampler (8 frames, select + decode) | 0.1582 | 0.1489 | 0.1644 | measured |
| Export (8 PNG + manifest) — new | 0.1989 | 0.1946 | 0.2192 | measured |

Video facts (measured): 210 frames indexed = 210 decoded by OpenCV = 210 declared by the container; timestamps `exact=210`; `constant_fps`; 29.97 fps; 7.007 s; codec `h264`; `yuv420p`; validation valid with no warnings.
Selected frames: indices 0, 30, 60, 90, 119, 149, 179, 209. These are the same positions M0 recorded for its 210-frame clip, which shows deterministic uniform selection.

## 4. Same-host A/B: `main` (pre-M1) vs M1 (measured)

Source: `experiments/m1_preprocessing_20261202/ab_main_vs_m1.json` — 3 interleaved rounds × 5 runs per version.

| Stage | `main` median (s) | M1 median (s) | Δ median |
|---|---|---|---|
| Frame index | 0.2057 | 0.2213 | +7.6 % |
| Shared sampler (8 frames) | 0.1496 | 0.1664 | +11.2 % |

**Interpretation:** no performance improvement is claimed. The per-run ranges overlap heavily (e.g. frame index `main` 0.196–0.254 s vs M1 0.206–0.290 s). M1 still makes the same two ffprobe calls, and the sampler's decode path is unchanged. The difference is therefore within the noise of a shared 2-vCPU host. M1's goal was correctness (validation, metadata, timestamp handling), not speed.

## 5. Comparison with M0

| Stage | M0 (2026-12-02, M0 host, private clip) | M1 (this host, synthetic clip) | Comparable? |
|---|---|---|---|
| Full decode | 0.1985 s | 0.1523 s (median) | **No** — different host, video content and possibly codec |
| Frame index | 0.6458 s | 0.2264 s (median) | **No** — same reason; M0 was a single run |
| Shared sampler (8) | 0.1262 s | 0.1582 s (median) | **No** — same reason |
| Validation | not applicable (did not exist) | 0.0001 s | — |
| Export | not applicable (did not exist) | 0.1989 s | — |

Do not read the M0→M1 differences above as speed-ups or regressions. For a valid comparison, run on the M0 host with the M0 clip:

```bash
uv run python -m evaluation.video.m1_preprocessing_benchmark \
    --video data/accidents/<id>/video-<...>.mp4 \
    --output-dir evaluation/video/experiments/m1_preprocessing_<YYYYMMDD>_m0video
```

## 6. Unavailable / unsupported measurements

- Full backend pytest suite: **not run on this host** (FastAPI, pydantic-settings, httpx, aiofiles and torch could not be installed). See the completion report.
- Long-video (> 1 min) and high-resolution (1080p+) preprocessing times: **not measured**.
- Real-world dashcam footage: **not measured** (no approved dataset in the repo).

## 7. Artifacts

- `evaluation/video/m1_preprocessing_benchmark.py`
- `evaluation/video/experiments/m1_preprocessing_20261202/`
- Completion report: `docs/architecture/m1_video_ingestion.md`
