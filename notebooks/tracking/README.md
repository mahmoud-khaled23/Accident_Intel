# Accident-Intel Tracking Evaluation Notebooks

Isolated **tracking-only** experiments for Accident-Intel’s existing detector/tracker. No VLM, RAG, liability, damage, FastAPI, or SQLite.

## Verified Accident-Intel stack

From `src/vehicle_tracking/tracker.py`:

| Piece | Implementation |
|---|---|
| Detector | **YOLO11x** (Ultralytics `YOLO`) |
| Tracker | **BoT-SORT** (`botsort.yaml`) — **not** ByteTrack |
| Default ReID | **`with_reid: False`** (Ultralytics default) |
| Classes | COCO `[2, 3, 5, 7]` |
| Defaults | `imgsz=1024`, `conf=0.25`, `iou=0.5`, `persist=True` |
| Cross-camera MTMC | **Not supported** |

## Notebooks

| Notebook | Purpose |
|---|---|
| `accident_dataset_tracking_experiment.ipynb` | **ACCIDENT** (Kaggle `picekl/accident`) — ByteTrack vs BoT-SORT on CCTV accident clips |
| `vehicle_tracking_kaggle.ipynb` | Generic single-video / folder tracking on your own data |
| `aicity2022_cityflowv2_tracking.ipynb` | **AI City Challenge 2022 Track 1 (CityFlowV2)** MOT experiment + MTMC audit |

## Helper modules

| Module | Role |
|---|---|
| `accident_dataset.py` | ACCIDENT dataset discovery, metadata join, accident_frame parsing |
| `accident_tracking_pipeline.py` | YOLO + ByteTrack/BoT-SORT pipeline, diagnostics, accident-window stability |
| `accident_intel_tracking_adapter.py` | Notebook adapter around production YOLO11x + BoT-SORT (`max_frames`, device, timings, flat CSV). Does not modify `src/`. |
| `cityflowv2_dataset.py` | CityFlowV2 discovery, MOT GT loader, Track 1 submission export, sync-offset parsing |
| `cityflowv2_eval.py` | Optional single-camera `motmetrics`; MTMC metrics stay N/A without global IDs / official eval |
| `_fixtures/accident_mini/` | Tiny local ACCIDENT-like layout for smoke tests (not the real dataset) |
| `_fixtures/cityflow_mini/` | Tiny **synthetic** CityFlow-like layout for local smoke tests |

---

## ACCIDENT dataset notebook (`accident_dataset_tracking_experiment.ipynb`)

[Kaggle dataset](https://www.kaggle.com/datasets/picekl/accident): real CCTV accident clips + synthetic CARLA clips.

| Subset | Typical contents | Object-tracking GT? |
|---|---|---|
| `real_videos/` + `metadata-real.csv` | Impact time / spatial centroid / collision type | **No** |
| `synthetic_videos/` + `metadata-synthetic.csv` | Same accident tasks; may include denser CARLA labels | Discover on mount — do not assume |

**Do not** treat accident time/location/type as MOT ground truth. Without object-level track IDs, the notebook reports **diagnostic** metrics (track counts, durations, short tracks, impact-window continuity) and visual inspection — not HOTA/IDF1/MOTA.

### Kaggle setup

1. Attach dataset `picekl/accident` → `/kaggle/input/accident`.
2. Attach YOLO weights (`yolo11n.pt` recommended for speed; `yolo11x.pt` for Accident-Intel parity) or set `allow_weight_download=True` with internet.
3. **Accelerator → GPU** (T4).
4. Set `MAX_VIDEOS` / `MAX_FRAMES_PER_VIDEO` small first.
5. Outputs: `/kaggle/working/tracking_outputs/{videos,csv,plots,metrics,logs}/`.

### Trackers

- **Experiment A:** Ultralytics ByteTrack (`bytetrack.yaml`)
- **Experiment B:** Ultralytics BoT-SORT (`botsort.yaml`) — same family as Accident-Intel production

Classes for this experiment: COCO `[0,1,2,3,5,7]` (person, bicycle, car, motorcycle, bus, truck). Production Accident-Intel currently tracks vehicles only.

---

## CityFlowV2 notebook

### Dataset structure (discovered, not hard-coded)

Typical CityFlow / CityFlowV2 layout (confirm against your attached `ReadMe.txt`):

```text
<root>/
  ReadMe.txt
  cam_timestamp/          # per-camera start offsets (seconds)
  train/
    S01/c001/vdo.avi
    S01/c001/gt/gt.txt    # MOTChallenge GT with GLOBAL vehicle IDs
    S01/c001/det/         # baseline detections — NOT GT
    S01/c001/mtsc/        # baseline single-camera tracks — NOT GT
    S01/c001/calibration.txt
    S01/c001/roi.jpg
    ...
  validation/ or val/
  test/
```

Official stats (challenge docs): 46 cameras, 16 intersections, 6 scenarios (3 train / 2 val / 1 test), ~313,931 boxes, ~880 identities. Only vehicles seen in **≥ 2 cameras** are annotated (plus FAQ exclusion rules).

### Annotation conventions

| Item | Convention |
|---|---|
| Pixels | 0-based |
| Official / GT `frame_id` | **1-based** |
| Accident-Intel / OpenCV `frame_index` | **0-based** |
| GT box | `left, top, width, height` |
| Submission | `camera_id obj_id frame_id xmin ymin width height xworld yworld` |
| Camera numeric IDs | Alphanumeric sort of camera folders, starting at 1 |

### MOT vs MTMC

| Level | What this notebook does |
|---|---|
| **A — Single-camera MOT** | Runs Accident-Intel YOLO11x + BoT-SORT per camera independently; local track IDs; optional `motmetrics` |
| **B — MTMC** | **Audit only.** No global IDs are invented. Official Track 1 **IDF1** is **N/A** until a separate association module exists |

Local track ID ≠ global vehicle identity.

### Kaggle setup

1. Download CityFlowV2 from the [official Track 1 page](http://www.aicitychallenge.org/2022-track1-download/) (accept license).
2. Upload as a **private** Kaggle Dataset (do not put it in this GitHub repo).
3. Attach YOLO11x weights (`weights/vehicle_tracking/yolo11x.pt`).
4. Attach / clone Accident-Intel.
5. **Notebook Settings → Accelerator → GPU**.
6. Set `DATASET_ROOT` / `MODEL_PATH` in Section 1.
7. Start with `mode='quick'`, `max_cameras=1..2`, small `max_frames`.
8. Outputs: `/kaggle/working/aicity2022_tracking_results/`.

### Evaluation

- Primary official Track 1 metric: **IDF1** (MTMC) — requires global IDs + dataset eval tool → reported **N/A** for Accident-Intel today.
- Also listed by organizers: IDP, IDR, MOTA, MOTP, MT, FAR, detection precision/recall.
- Optional **single-camera** CLEAR/IDF via `motmetrics` when per-camera GT exists — labeled as single-camera, not official MTMC.
- Unannotated vehicles are common; do not treat every unmatched detection as a normal FP without the official protocol.

### Submission export

Writes `submission/track1.txt` (+ optional zip) in the official space-delimited format, clearly marked **single-camera-only** (local IDs namespaced by camera to avoid collisions — **not** ReID).

### Expected outputs

```text
aicity2022_tracking_results/
├── config/experiment_config.json
├── tracking/per_camera/...
├── trajectories/
├── visualizations/
├── videos/
├── evaluation/{per_camera,per_scenario,overall}/
├── submission/track1.txt
└── reports/experiment_summary.json
```

No `tracking/global/` tree is created unless real global identities are produced.

### Dataset license

NVIDIA / AI City Challenge license: **non-commercial academic** use after the challenge; no unauthorized redistribution; do not assume commercial rights for models trained on this data.

---

## Generic notebook (`vehicle_tracking_kaggle.ipynb`)

Use for arbitrary video folders under `/kaggle/input/`. See earlier sections in git history / notebook markdown for path placeholders, outputs under `/kaggle/working/tracking_results/`, and qualitative-only evaluation when identity GT is absent.

## Model weights

```text
weights/vehicle_tracking/yolo11x.pt
```

Keep `allow_weight_download=False` unless internet is enabled and you explicitly opt in.

## Minimal dependencies

`torch`, `ultralytics`, `supervision`, `opencv`, `pandas`, `matplotlib`, `tqdm`, `numpy`  
Optional: `motmetrics` (single-camera metrics)

## Known limitations

- Full CityFlowV2 is large; always subset scenarios/cameras/frames first.
- Accident-Intel has **no** MTMC / cross-camera ReID module.
- Official MTMC IDF1 needs the challenge eval package + global IDs.
- Notebooks prepared for Kaggle; validate on Kaggle GPU with your attached dataset.
- Do not commit private videos, CityFlow archives, or weight files.
