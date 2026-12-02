# Video Pipeline Architecture

**Date:** 2026-12-01
**Purpose:** Document the **current** video-understanding architecture as implemented, and contrast it with the **proposed** Phase 1 target architecture.
The proposed diagram is aspirational. It is **not** a claim that those components already exist.

---

## 1. Current architecture (as implemented)

```mermaid
flowchart LR
    subgraph Ingest
      U[Upload MP4/MOV/WebM] --> V[OpenCV inspect_video]
      V --> S[(SQLite accident row + disk file)]
    end

    subgraph Tracking
      S --> T[YOLO11x detect every frame]
      T --> B[BoT-SORT track IDs]
      B --> J[Trajectory JSON + annotated MP4]
      J --> C[Accident-candidate heuristics]
    end

    subgraph VLM
      S --> X{VIDEO_VLM_API}
      C --> X
      X -->|local + CUDA| Q[Qwen2-VL video nframes]
      X -->|openai| H[OpenCV sample → contact sheets]
      X -->|mock| M[Canned text]
      Q --> D[Free-text vlm_description]
      H --> D
      M --> D
    end

    subgraph Downstream
      D --> R[RAG law retrieval]
      D --> L[Reasoning LLM]
      C --> L
      R --> L
      L --> P[Structured report JSON]
    end

    P --> UI[React results + tracking overlay]
    J --> UI
    D --> UI
```

### Current data contracts (simplified)

**Tracking payload (real mode)**

```json
{
  "vehicle_count": 3,
  "fps": 30.0,
  "frame_count": 300,
  "width": 1920,
  "height": 1080,
  "duration_seconds": 10.0,
  "trajectories": [
    {
      "id": 1,
      "class": "car",
      "frames": [
        {"frame": 0, "timestamp": 0.0, "bbox": [x1, y1, x2, y2], "confidence": 0.9}
      ]
    }
  ],
  "accident_candidates": [
    {
      "vehicle_ids": ["1", "2"],
      "suspicion_score": 0.7,
      "evidence": ["bounding_box_overlap", "relative_closing_motion"]
    }
  ]
}
```

**VLM output:** unstructured string with section headings.

**Reasoning output:** JSON validated by `ReasoningReport` (overall assessment, vehicles, violations, confidence, limitations). Structural checks enforce retrieved law sections and known track IDs.

### Current module boundaries

| Stage | Package / service | Heavy deps |
|---|---|---|
| Ingest | `api/routers/accidents.py`, `video_service` | OpenCV |
| Tracking | `vehicle_tracking`, `tracking_service` | ultralytics, supervision, OpenCV |
| VLM | `video_understanding`, `vlm_service` | transformers/torch **or** openai + Pillow |
| Laws | `rag`, `law_service` | chromadb / bm25 / embeddings |
| Reasoning | `reasoning`, `reasoning_service` | openai SDK |
| UI | `frontend/src` | React |

### Current runtime constraints

- One analysis at a time (`_inference_lock`).
- FastAPI `BackgroundTasks` (no durable queue).
- `--workers 1` recommended.
- Local VLM requires CUDA.
- Damage pipeline is intentionally separate.

---

## 2. Strengths of the current design worth preserving

1. **Clear stage separation** in `run_analysis_pipeline` with per-stage status and partial persistence.
2. **Configurable local vs hosted VLM** already exists (`auto` / `local` / `openai`).
3. **Observation-first prompts** and tracking summary limitations text discourage fake km/h and overconfident contact claims.
4. **Atomic job claiming** and retry semantics are tested.
5. **Track IDs flow into later stages** with validation that reasoning cannot invent unknown IDs.
6. **Frontend tracking overlay** uses source video + trajectory JSON rather than relying on poorly compatible annotated `mp4v` output.
7. **Mock flags** allow UI/API development without GPU or paid APIs.

---

## 3. Architectural seams that lose information

```mermaid
flowchart TD
    A[Dense tracking every frame] -->|summarize / compact| B[Sparse VLM context]
    A -->|uniform 4 frames default| C[Hosted visual evidence]
    C --> D[Free-text description]
    B --> D
    D -->|string query only| E[RAG]
    D --> F[Reasoning]
    A -->|sampled positions| F
    F --> G[Report JSON]
    G -->|mapReport drops evidence arrays| H[Frontend]
```

Primary seam: **there is no first-class structured observation object** carrying `{vehicle_id, frame_id, pts, bbox, observation, confidence, source}` across VLM → RAG → reasoning → UI.

---

## 4. Proposed target video-understanding pipeline (Phase 1+)

> Proposed architecture for planning. Components marked *existing* already have substantial code; others are new or need redesign.

```mermaid
flowchart TD
    A[Video ingestion *existing*] --> B[Video preprocessing]
    B --> C[Frame indexing]
    C --> D[Vehicle detection *existing YOLO11x*]
    D --> E[Vehicle tracking *existing BoT-SORT*]
    E --> F[Motion and trajectory analysis *partial*]
    F --> G[Accident event detection]
    G --> H[Temporal VLM analysis *existing adapters, needs shared interface*]
    H --> I[Event and evidence fusion]
    I --> J[Structured accident reconstruction]
    J --> K[Existing legal reasoning *existing*]
```

### Stage intent

| Stage | Intent | Now |
|---|---|---|
| Video ingestion | Validate, store, capture container metadata | Exists |
| Video preprocessing | Orientation normalize, optional transcode, CFR notes | Missing |
| Frame indexing | Stable `frame_id` + PTS/seconds + optional thumbnails | Partial (`frame` + fps estimate) |
| Vehicle detection | YOLO classes/confidences | Exists |
| Vehicle tracking | Stable video-local track hypotheses | Exists |
| Motion / trajectory | Pixel trajectories; calibrated speed only if calibration exists | Partial |
| Accident event detection | Time windows likely containing interactions | Heuristic candidates only |
| Temporal VLM analysis | Multi-frame/clip observations with timestamps and uncertainty | Exists but sparse/unstructured |
| Event and evidence fusion | Merge CV + VLM with provenance | Missing |
| Structured accident reconstruction | Machine-readable timeline/entities/events | Missing |
| Legal reasoning | Consume structured reconstruction + laws | Exists on free text |

### Design principles for the target

1. **Do not rewrite working detectors/trackers** without benchmark evidence.
2. Keep local and hosted VLM behind one provider interface with **shared frame inputs**.
3. Preserve uncertainty: missing evidence stays explicit.
4. Keep legal conclusions downstream of visual observations.
5. Never emit real-world speed without calibration metadata.
6. Treat track IDs as video-local hypotheses, not plate/VIN identity.

---

## 5. Suggested artifact layout (future-facing, non-binding)

```text
data/accidents/<id>/
  source.mp4
  index/frames.parquet          # frame_id, pts_ms, width, height, path?
  tracking/trajectories.json    # already similar
  tracking/tracked.mp4          # already written
  events/candidates.json        # evolved accident_candidates
  vlm/observations.jsonl        # structured observations with frame refs
  reconstruction/timeline.json  # fused structured reconstruction
```

No migration should begin until Phase 1 plan is approved. Existing SQLite JSON blobs can continue as the compatibility layer while new artifacts are added.

---

## 6. Relationship to non-video modules

```mermaid
flowchart LR
    Video[Video understanding pipeline] --> Recon[Structured reconstruction]
    Recon --> Reason[Legal reasoning]
    Recon --> UI[Frontend]
    Photos[Damage photos] --> Damage[car_damage_cost]
    Damage --> UI
    Reason --> UI
```

Damage estimation remains a **sibling** workflow. It should not block video-understanding work, and its `VLM_API` settings must stay distinct from `VIDEO_VLM_*`.
