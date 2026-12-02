# M0 / Video Baseline Report Template

Copy this file to `m0_baseline_YYYYMMDD.md` and fill measured values only.

## 1. Environment

| Field | Value |
|---|---|
| Date | |
| Git branch | |
| Git commit | |
| Python | |
| Node.js | |
| CUDA available | yes/no |
| GPU name | none / … |
| Dependency manager | uv |
| Frontend package manager | npm |
| Paid API calls in this run | yes/no |
| Model weight downloads in this run | yes/no |

## 2. Configuration summary (names + non-secret values)

| Setting | Value |
|---|---|
| TRACKING_MOCK | |
| VLM_MOCK | |
| RAG_MOCK | |
| REASONING_MOCK | |
| VIDEO_VLM_API | |
| VLM_N_FRAMES | |
| VIDEO_VLM_SAMPLE_STRATEGY | |
| TRACKING_MODEL_PATH | present/absent (do not paste secrets) |

## 3. Test results

| Suite | Command | Total | Passed | Failed | Skipped |
|---|---|---|---|---|---|
| Backend pytest | `.venv/bin/python -m pytest -q` | | | | |

## 4. Video pipeline execution

| Stage | Executed? | Mode (real/mock/decode_only/skipped) | Seconds | Notes |
|---|---|---|---|---|
| Upload / storage | | | | |
| Frame index / preprocess | | | | |
| Tracking | | | | |
| Shared sampling | | | | |
| VLM | | | | |
| RAG | | | | |
| Reasoning | | | | |
| Frontend render | | | | |

### Video metadata (measured)

| Field | Value |
|---|---|
| video_id / path | |
| duration_seconds | |
| resolution | |
| fps | |
| frame_count | |
| timestamp quality summary | |

## 5. Failure cases

| Stage | Error | Reproducible? |
|---|---|---|
| | | |

## 6. Current limitations observed in this run

-
-
-

## 7. Reproduction instructions

```bash
# commands used
```

## 8. Artifacts

- Experiment dir:
- Report JSON:
- Frame index:
- Sample result:
