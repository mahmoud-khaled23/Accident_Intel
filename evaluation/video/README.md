# Video Benchmark Methodology (Accident-Intel)

This directory is the **video-pipeline benchmark home** for Accident-Intel.

It complements the broader `evaluation/` framework (RAG/tracking/damage/reasoning stages) with a focused, reproducible structure for video understanding baselines.

> Related existing framework: `evaluation/README.md`
> Do not treat historical `evaluation/results/` tracking charts as real YOLO measurements unless a run explicitly executed the real tracker.

---

## Goals

1. Make video pipeline performance **measurable**.
2. Separate **real**, **mock**, and **decode-only** experiments.
3. Keep dataset metadata explicit (license, annotation status, version).
4. Provide templates that later milestones (event detection, structured VLM, tracker bake-offs) can fill with measured numbers only.

---

## Layout

```text
evaluation/video/
├── README.md
├── datasets/
│   └── manifest.example.jsonl
├── baselines/
│   └── README.md
├── m1_preprocessing_benchmark.py      # M1: reproducible preprocessing benchmark
├── reports/
│   ├── m0_baseline_template.md
│   ├── m0_baseline_20261202.md
│   └── m1_preprocessing_20261202.md
└── experiments/
    ├── m0_baseline_20261202/          # isolated M0 decode/index/sample run
    └── m1_preprocessing_20261202/     # M1 benchmark + same-host A/B vs main
```

`evaluation/datasets/video/video_benchmark.json` already exists for the older evaluation runner. Prefer extending or linking that dataset rather than duplicating conflicting schemas. The `manifest.example.jsonl` here is the **canonical video-benchmark schema going forward**.

---

## Dataset structure

Use JSONL manifests (one video per line). Required/expected fields are documented in `datasets/manifest.example.jsonl`.

Recommended media storage (when approved):

```text
evaluation/video/datasets/
  raw/                 # original clips (gitignored if large/restricted)
  manifests/
    v1.jsonl
```

Do **not** commit copyrighted videos without clear license/usage rights.

---

## Reproduction instructions

### 1) Environment

```bash
cd /path/to/Accident_Intel
uv sync
.venv/bin/python -m pytest -q
```

Record:
- git commit SHA
- Python version
- CUDA availability
- which mocks are enabled (`*_MOCK`)

### 2) Decode / frame-index / sampler baseline (no paid APIs)

Example pattern used in M0:

```bash
.venv/bin/python - <<'PY'
# build_frame_index + sample_and_materialize on a copied clip
# write artifacts under evaluation/video/experiments/<run_id>/
PY
```

See `experiments/m0_baseline_20261202/m0_experiment_report.json`.

M1 replaces the ad-hoc script with a reproducible one (synthetic M0-shaped clip by default, or `--video` for your own file, read in place):

```bash
uv run python -m evaluation.video.m1_preprocessing_benchmark \
    --output-dir evaluation/video/experiments/m1_preprocessing_<YYYYMMDD>
```

See `reports/m1_preprocessing_20261202.md`.

### 3) Full pipeline baseline (requires approval)

Only after explicit approval:

- Real tracking: local `weights/vehicle_tracking/yolo11x.pt`
- Hosted VLM/reasoning: configured API credentials (may incur cost)
- Local VLM: CUDA + Qwen2-VL weights download/load

Always isolate outputs under `evaluation/video/experiments/<run_id>/` and never overwrite `data/accidents/` production records intentionally.

### 4) Report

Copy `reports/m0_baseline_template.md` to:

```text
evaluation/video/reports/m0_baseline_<YYYYMMDD>.md
```

Fill only measured fields. Mark skipped stages as skipped.

---

## Metric honesty rules

- Report only metrics that were measured.
- Label every run: `real` | `mock` | `decode_only` | `partial`.
- Candidate/event heuristics are **not** confirmed collisions.
- Pixel motion is **not** km/h without calibration.
- If a stage failed, record `failed_stage` and error text.

---

## Relationship to Phase 1A/1B work

Current code already includes (in the working tree):

- Canonical frame index (`src/video_index/`)
- Shared VLM sampler (`src/video_index/sampler.py`)

M0 documents and baselines these foundations; it does not redesign them.
