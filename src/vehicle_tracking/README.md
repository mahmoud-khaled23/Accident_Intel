# Vehicle Tracking — Process Report

**Scope:** the vehicle-tracking stage of Accident-Intel
**Primary implementation:** `src/vehicle_tracking/tracker.py` and `src/api/services/tracking_service.py`
**Status:** implemented, but the repository does **not** contain a real model-performance benchmark for it
**Last verified:** 2026-11-30

> This document describes what the current code actually does. It is not a description of an aspirational system. Where behavior is heuristic or simulated, that is stated explicitly.

---

## 1. What the tracking stage does

The tracking stage turns an uploaded video into:

1. An annotated MP4 with bounding boxes, class labels, track IDs, and short trails.
2. A per-track trajectory JSON file.
3. A normalized tracking payload stored in the database and returned by the API.
4. A list of heuristic “accident candidate” vehicle pairs used as weak context by later VLM/reasoning stages.

It is the first stage of the main analysis pipeline:

```text
upload
  → tracking
  → VLM scene description
  → traffic-law retrieval
  → liability reasoning
  → report
```

If tracking fails, the pipeline stops and marks the accident record as failed at stage `tracking`.

---

## 2. Entry points and call graph

### Public package entry points

`src/vehicle_tracking/__init__.py` exports:

```python
process_video
identify_accident_candidates
```

### Main production call path

```text
POST /api/accidents/{id}/analyze
  → src/api/services/accident_service.py::run_analysis_pipeline
  → src/api/services/tracking_service.py::run_tracking
  → src/vehicle_tracking/tracker.py::process_video
  → src/vehicle_tracking/accident_candidates.py::identify_accident_candidates
  → update_accident(..., {"tracking_data": tracking})
```

### Task status

Before tracking:

```python
update_accident(db_path, accident_id, {"status": "tracking"})
```

After success:

```python
update_accident(db_path, accident_id, {"tracking_data": tracking})
```

On failure:

```python
status = "failed"
failed_stage = "tracking"
error = "tracking: <exception>"
```

The pipeline is serialized with a module-level `threading.Lock` in `accident_service.py`. Only one analysis job runs at a time in the current process.

---

## 3. Runtime configuration

### Tracker constants

From `src/vehicle_tracking/tracker.py`:

| Setting | Value | Meaning |
|---|---:|---|
| `DEFAULT_MODEL_PATH` | `weights/vehicle_tracking/yolo11x.pt` | Default YOLO weights |
| `VEHICLE_CLASSES` | `[2, 3, 5, 7]` | COCO IDs for car, motorcycle, bus, truck |
| `IMGSZ` | `1024` | Inference image size |
| `CONF` | `0.25` | Detector confidence threshold |
| `IOU` | `0.5` | NMS IoU threshold |
| `TRACKER` | `botsort.yaml` | Ultralytics BoT-SORT tracker config |

At the time of inspection, `weights/vehicle_tracking/yolo11x.pt` existed and was about 114.6 MB. The code allows Ultralytics to download the model if a bare model name is used, but the configured path points at the local file.

### Application settings

From `src/api/config.py`:

```text
TRACKING_MOCK=false
TRACKING_MODEL_PATH=weights/vehicle_tracking/yolo11x.pt
```

`Settings.resolve_tracking_model()` resolves relative paths under:

```text
weights/vehicle_tracking/
```

The active model path is passed into `run_tracking(..., model_path=settings.tracking_model_path)`.

### Mock mode

When `TRACKING_MOCK=true`, `run_tracking()` returns a fixed three-vehicle payload immediately:

- Vehicle 1: car
- Vehicle 2: car
- Vehicle 3: motorcycle

The mock path does **not** create a tracked video or trajectory JSON. The health endpoint reports tracking as `demo` when mock mode is active.

---

## 4. Step-by-step tracking algorithm

### 4.1 Validate the input path

`process_video()` converts the input and output arguments to `Path` objects and raises:

```python
FileNotFoundError("Input video not found: ...")
```

if the source file does not exist.

### 4.2 Open the source video and read metadata

```python
cap = cv2.VideoCapture(str(input_path))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
```

Invalid or non-positive FPS/width/height raises `ValueError`.

The API also calls `inspect_video()` before tracking. That preflight check requires:

- the video opens,
- FPS, frame count, width, and height are finite and positive,
- at least one frame is decodable.

### 4.3 Load the YOLO model

If no preloaded model is supplied:

```python
Path(model_path).parent.mkdir(parents=True, exist_ok=True)
model = YOLO(model_path)
```

`process_video()` supports passing a preloaded `model` to avoid reloading weights, but its docstring warns that **tracker state persists inside the model**. For independent videos, use a fresh model or let the function create one.

The production service does not reuse a model between jobs; each `run_tracking()` call invokes `process_video()` without a preloaded model.

No explicit `device` argument is passed. Device selection is left to Ultralytics/PyTorch and the available environment.

### 4.4 Create the annotated output video

```python
out = cv2.VideoWriter(
    str(output_video),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height),
)
```

Properties:

- Same frame size as the source.
- Same FPS as the source.
- `mp4v` codec.
- No audio track.
- Output directory is created if needed.
- Failure to open the writer raises `RuntimeError`.

### 4.5 Initialize annotation helpers

Using Supervision:

```python
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()
trace_annotator = sv.TraceAnnotator(trace_length=50, thickness=2)
```

The annotated video contains:

- bounding boxes,
- labels such as `car ID:7`,
- up to 50 frames of recent center trail when tracker IDs are available.

### 4.6 Process every decoded frame

There is **no frame skipping** and no frame-rate conversion. Every frame returned by `cap.read()` is passed to YOLO:

```python
results = model.track(
    frame,
    imgsz=1024,
    persist=True,
    tracker="botsort.yaml",
    conf=0.25,
    iou=0.5,
    classes=[2, 3, 5, 7],
    verbose=False,
)
```

Important details:

- `persist=True` keeps BoT-SORT state between calls.
- `tracker="botsort.yaml"` selects Ultralytics’ built-in BoT-SORT configuration. The repository does not contain a custom `botsort.yaml`.
- `iou=0.5` here is the detector’s NMS threshold, **not** an evaluation IoU metric.
- `classes` filters detections to car, motorcycle, bus, and truck only.
- The detector confidence floor is `0.25`; low-confidence detections can still enter the output.

### 4.7 Accumulate trajectories

When `result.boxes.id` is present:

```python
track_ids = result.boxes.id.int().cpu().tolist()

for box, track_id in zip(result.boxes, track_ids):
    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())
    cls = int(box.cls[0])

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    trajectories[track_id]["trajectory"][str(frame_idx)] = {
        "center": [cx, cy],
        "box": [x1, y1, x2, y2],
        "confidence": float(box.conf[0]),
    }
```

Consequences:

- Box coordinates are truncated to integer pixels.
- Centers are derived from those integer boxes.
- The class label is taken from the first observation of that track and is not updated later.
- Each frame stores one observation per track ID.
- A track can be a single frame or hundreds of frames; there is no minimum track length filter.
- If tracker IDs are absent for a frame, no trajectory entries are added for that frame.

### 4.8 Draw annotations

`sv.Detections.from_ultralytics(result)` converts the frame result for Supervision.

- Labels include class and tracker ID when IDs exist.
- If no tracker IDs exist, labels contain class names only.
- Trace annotation is skipped when `detections.tracker_id is None`.
- Boxes and labels are drawn regardless.
- The annotated frame is written to the output video.

### 4.9 Finalize output

The `finally` block always releases the video capture and writer.

After the loop, the raw trajectory dictionary is written to JSON:

```python
output_json.parent.mkdir(parents=True, exist_ok=True)
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(trajectories, f, indent=4)

return trajectories
```

If an exception occurs during processing, the function may leave a partial output video behind. The JSON is written only after the loop completes normally.

---

## 5. Data contracts

### 5.1 Raw trajectory JSON

`process_video()` returns/writes a dictionary keyed by track ID. Python keys are integers; JSON object keys become strings.

Illustrative shape:

```json
{
  "1": {
    "class": "car",
    "trajectory": {
      "0": {
        "center": [489.0, 263.5],
        "box": [431, 234, 547, 293],
        "confidence": 0.8618643879890442
      },
      "1": {
        "center": [492.0, 264.5],
        "box": [434, 235, 550, 294],
        "confidence": 0.8741
      }
    }
  },
  "2": {
    "class": "truck",
    "trajectory": {
      "0": {
        "center": [136.0, 76.5],
        "box": [116, 61, 156, 92],
        "confidence": 0.2596503496170044
      }
    }
  }
}
```

This raw format is written to:

```text
data/accidents/<accident_id>/<accident_id>_trajectories.json
```

### 5.2 Normalized tracking payload

`src/api/services/tracking_service.py::run_tracking()` converts the raw format into the payload stored in the database and returned by the API.

Top-level keys:

```json
{
  "vehicle_count": 2,
  "fps": 30.0,
  "frame_count": 240,
  "width": 1920,
  "height": 1080,
  "duration_seconds": 8.0,
  "trajectories": [
    {
      "id": 1,
      "class": "car",
      "frames": [
        {
          "frame": 0,
          "timestamp": 0.0,
          "bbox": [431, 234, 547, 293],
          "confidence": 0.8618643879890442
        }
      ]
    }
  ],
  "accident_candidates": []
}
```

Normalization details:

- `frame_count`, `fps`, `width`, `height`, and `duration_seconds` come from `inspect_video()`.
- Raw track IDs are cast to integers.
- Frame keys are cast to integers.
- Timestamps are computed as `frame / fps`.
- Frames are sorted by frame index.
- If a raw record lacks `center`, it is backfilled from the box; this is defensive because the current tracker always writes `center`.
- Every real run records model usage under stage `vehicle_tracking` with cost `0.0`.

### 5.3 API access

`GET /api/accidents/{accident_id}/tracking` returns the stored `tracking_data` payload.

- If the accident does not exist: `404 Accident not found`.
- If tracking has not completed: `404 Tracking data not yet available`.

The accident detail endpoint also includes `tracking_data`.

The annotated tracked MP4 is written to disk:

```text
data/accidents/<id>/<id>_tracked.mp4
```

It is **not** currently served by a dedicated API route. `GET /api/accidents/{id}/video` serves the original uploaded file, and the frontend draws tracking boxes itself from the trajectory payload.

---

## 6. Accident-candidate heuristic

This is the second part of the tracking package: `src/vehicle_tracking/accident_candidates.py`.

It does **not** confirm collisions. It scores pairs of tracks for signs of possible interaction.

### 6.1 Input

The function receives the raw trajectory dictionary from `process_video()`.

Every unique pair of track IDs is evaluated.

Pairs with no shared frame observations are skipped.

### 6.2 Signal 1 — bounding-box overlap

For each shared frame, compute axis-aligned IoU:

```text
IoU = intersection_area / union_area
```

The pair’s `max_iou` is the maximum across all shared frames. `overlap_frame` is the frame where that maximum occurred.

Overlap is considered present when:

```text
max_iou >= 0.1
```

### 6.3 Signal 2 — relative closing motion

For each shared frame with at least `lookback` earlier shared observations:

```text
closing_ratio = (distance_before - distance_after) / distance_before
```

Closing motion is present when:

```text
closing_ratio >= 0.15
```

Defaults:

```text
lookback = 5
```

The calculation uses common observed frames, not necessarily consecutive source frames. Gaps in tracking are therefore treated as a multi-frame lookback, not a fixed time window.

### 6.4 Signal 3 — abrupt deceleration

For each vehicle independently:

```text
speed = distance(previous_center, current_center) / frame_delta
relative_drop = (previous_speed - current_speed) / previous_speed
```

Abrupt deceleration is detected on the first relative drop greater than or equal to:

```text
deceleration_threshold = 0.5
```

Units are **pixels per frame**, not meters per second, km/h, or calibrated physical speed.

### 6.5 Combined suspicion score

```text
score = 0.4 * overlap_present
      + 0.3 * closing_present
      + 0.3 * deceleration_present
```

Rules:

- A pair is skipped if neither overlap nor closing motion is present. Braking alone never implicates another vehicle.
- A pair is skipped if the combined score is below `0.3`.
- Scores are therefore discrete combinations such as `0.3`, `0.4`, `0.6`, `0.7`, or `1.0`.
- Results are sorted by `suspicion_score` descending.

Candidate records contain:

```json
{
  "vehicle_ids": ["1", "4"],
  "classes": ["car", "motorcycle"],
  "suspicion_score": 0.7,
  "max_iou": 0.32,
  "overlap_frame": 184,
  "relative_motion": {
    "detected": true,
    "frame": 184,
    "distance_before": 220.0,
    "distance_after": 160.0
  },
  "deceleration": {
    "1": {"detected": true, "frame": 183, "relative_drop": 0.62},
    "4": {"detected": false, "frame": null, "relative_drop": 0.0}
  },
  "evidence": [
    "bounding_box_overlap",
    "relative_closing_motion",
    "vehicle_1_sudden_deceleration"
  ]
}
```

### 6.6 Important limitations

- It is a **pixel-space heuristic**, not a collision detector.
- Signals are combined globally. Overlap can occur at one time, closing at another, and deceleration at another; the score does not require them to co-occur.
- Camera pan, zoom, perspective, and scale changes alter pixel speed and can create false deceleration signals.
- Occlusion can hide overlap or make boxes overlap without contact.
- Track ID switches or fragmentation can prevent a pair from being evaluated together.
- No camera calibration, homography, depth, or physical speed is used.
- The score is not a probability and is not calibrated against labeled collisions.

The VLM prompt explicitly warns downstream models:

> “Do not infer speed, contact, or fault from bounding-box overlap alone.”

---

## 7. How later stages consume tracking data

### VLM context

`src/api/services/vlm_service.py` chooses one of two compact representations:

- Hosted API mode: up to 12 vehicles, sampled at first/middle/last frame, plus up to 5 candidate notes.
- Local mode: `summarize_tracking()` with up to 100 vehicles.

The VLM prompt tells the model to preserve track IDs only when spatial/temporal correspondence is clear and not to infer fault from box overlap alone.

### Reasoning context

`src/api/services/reasoning_service.py` calls:

```python
summarize_tracking(tracking_data)
```

The summary contains:

- `vehicle_count`
- `duration_seconds`
- `width`, `height`
- up to 100 vehicles
- up to 8 sampled frames per vehicle
- first/last timestamp
- up to 20 accident candidates

It includes this explicit limitation:

> “Boxes are image pixels, not calibrated speeds. Track IDs may switch or fragment. Candidate overlaps are pixel-space heuristics, not confirmed collisions.”

The reasoning schema validates that report vehicle IDs come from known tracks, but that does not prove the attribution is correct.

### Frontend

`frontend/src/services/accidentService.ts` maps the API payload to UI tracks:

- Pixel boxes are normalized to `[0, 1]` using `width`/`height`.
- Missing timestamps are derived from frame index and FPS, defaulting to 25 FPS only when FPS is missing.
- Mean detector confidence is shown as “Tracking confidence”.
- `firstSeen` and `lastSeen` come from the first/last observation timestamps.
- `speed` is not computed by the backend; it remains undefined.
- `events` is always empty.

`frontend/src/components/tracking/TrackingOverlay.tsx`:

- Draws boxes on a canvas over the original video.
- Selects the nearest observation within `0.5` seconds by binary search.
- Hides a box when no observation is close enough.
- Uses normalized or pixel coordinates depending on the box range.

The tracking UI list shows class, first/last seen, mean confidence, and any events. It does not display accident candidates directly in the current code.

---

## 8. Persistence and artifacts

Per accident:

```text
data/accidents/<accident_id>/
  video-<uuid>.mp4                  original upload
  <accident_id>_tracked.mp4         annotated output
  <accident_id>_trajectories.json   raw tracking dictionary
```

Database:

- Tracking results are persisted through `update_accident(..., {"tracking_data": tracking})`.
- The raw JSON is also written independently by `process_video()`.
- Deleting an accident removes its whole accident directory when the analysis is not running.

There is no automatic retention cleanup for uploaded videos or tracking artifacts in the current code.

---

## 9. Tests and evaluation

### Tests that touch tracking

Relevant tests:

- `tests/test_video_pipeline.py`
- `tests/test_pipeline_configuration.py`

Verified command:

```bash
.venv/bin/python -m pytest -q tests/test_video_pipeline.py tests/test_pipeline_configuration.py
```

Last result:

```text
41 passed in 10.63s
```

What the tests actually cover:

- The real pipeline calls `process_video` with the configured model path.
- The pipeline stores normalized tracking data.
- Frame timestamps are derived from frame index and FPS.
- Per-frame confidence is preserved.
- The VLM and reasoning stages receive tracking context.
- A vehicle that brakes alone does not implicate an unrelated vehicle.

What the tests do **not** cover:

- A real YOLO or BoT-SORT run.
- Real video detection/tracking accuracy.
- Track ID switches, fragmentation, or occlusion behavior.
- Unit edge cases for IoU, speed, deceleration, or relative-motion functions.
- Browser playback of the generated `mp4v` tracked video.

### Evaluation stage is simulated

`evaluation/stages/vehicle_tracking.py` does **not** run the tracker.

It:

1. Loads a synthetic 30-frame benchmark from `evaluation/datasets/tracking/tracking_benchmark.json`.
2. Copies ground-truth boxes.
3. Adds small coordinate jitter.
4. Injects an ID switch for track 3 after frame 20.
5. Uses a fixed simulated latency of about 18.5 ms per frame plus small jitter.
6. Computes metrics against the ground truth.

Therefore reported values such as:

```text
precision = 1.0000
recall = 1.0000
mean IoU = 0.9244
throughput = 50.3 FPS
```

are outputs of a synthetic metric harness, **not measured YOLO11x/BoT-SORT performance**. They should not be presented as model accuracy or real throughput.

The metric code also has limitations:

- `evaluate_tracking_sequence()` matches boxes by IoU only and does not compare `class_id`, so class mix-ups are not penalized.
- ID-switch and fragmentation counts depend on the synthetic sequence.
- There is no labeled real-world tracking dataset in the repository.

---

## 10. Failure modes and operational notes

### Common failure causes

| Failure | Effect |
|---|---|
| Missing/unreadable video | `RuntimeError` / preflight `ValueError`; stage fails |
| Missing `ultralytics` or `supervision` | Import/inference failure; tracking stage fails |
| Missing weights | Ultralytics may try to download; offline install can fail |
| Corrupt or unsupported codec | OpenCV cannot decode; tracking fails |
| Valid video but no detections | Empty trajectories; JSON `{}`; pipeline may continue with zero vehicles |
| Writer cannot open | `RuntimeError`; stage fails |
| Downstream VLM/API failure | Tracking artifacts remain; pipeline marks failure at the later stage |

### Behavioral caveats

- Every frame is processed at `imgsz=1024`; this can be slow on CPU and is not a sampled or lightweight mode.
- No frame stride, resolution scaling, or frame dropping is implemented.
- No explicit device selection; Ultralytics chooses based on the environment.
- Track IDs are local to one run and are not stable across retries or videos.
- There is no re-identification across cameras or clips.
- No minimum track length or confidence filter beyond `conf=0.25`.
- A one-frame detection can appear as a “vehicle” in the API and UI.
- Annotated video is `mp4v`, not guaranteed browser-playable; the frontend does not use it.
- The pipeline is in-process and serialized by a `threading.Lock`; there is no durable queue or worker restart recovery.
- The raw JSON written by `process_video()` and the normalized tracking payload stored in SQLite are related but not identical.

---

## 11. How to run the tracker independently

From the project root:

```bash
cd /home/ma7moud-5aled/Projects/Accident_Intel
```

Python example:

```python
from src.vehicle_tracking.tracker import process_video

tracks = process_video(
    input_path="data/accidents/example/source.mp4",
    output_video="data/accidents/example/example_tracked.mp4",
    output_json="data/accidents/example/example_trajectories.json",
    model_path="weights/vehicle_tracking/yolo11x.pt",
)

print(tracks.keys())
```

Use the project environment:

```bash
.venv/bin/python your_script.py
```

The system Python may lack `cv2`; do not assume plain `python` is configured correctly.

### Run the API path

Start the API on its configured port, then:

```bash
curl http://127.0.0.1:8001/api/accidents/<accident_id>/tracking
```

If using the Vite frontend, remember that the proxy target must match the API port. The repository default is `http://127.0.0.1:8000`, but the local API has also been run on `8001`:

```bash
cd frontend
API_PROXY_TARGET=http://127.0.0.1:8001 npm run dev
```

---

## 12. Safe summary for downstream reporting

Use this wording if describing the system accurately:

> Vehicle tracking uses YOLO11x detection with BoT-SORT association on every decoded frame. It records per-track center, pixel bounding box, and detector confidence, writes an annotated MP4 and trajectory JSON, and exposes normalized tracking data through the API. A separate pixel-space heuristic scores vehicle pairs for overlap, relative closing, and abrupt pixel-speed drops; it is not a confirmed-collision or physical-speed model. The repository’s tracking “evaluation” stage is synthetic and does not measure real model performance.

Avoid claiming any of the following without a new real-world benchmark:

- real tracking precision/recall,
- real FPS on your hardware,
- calibrated speed in km/h,
- collision confirmation,
- stable track identity across occlusions,
- physical distance between vehicles.
