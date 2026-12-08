"""Notebook/Kaggle adapter around Accident-Intel vehicle tracking.

Why this module exists
----------------------
``src/vehicle_tracking/tracker.py::process_video`` is the production entry
point, but it hard-codes confidence / IoU / imgsz and always processes the
full video. Kaggle experiments need:

* configurable thresholds and device
* optional ``max_frames`` for smoke tests
* flat per-detection records for CSV/JSON export
* separated timing for decode / detect+track / annotate
* no FastAPI, SQLite, VLM, RAG, or reasoning dependencies

This adapter **reuses the same detector + tracker stack** as production:

* Ultralytics ``YOLO`` with YOLO11x weights by default
* Ultralytics BoT-SORT via ``tracker="botsort.yaml"``
* ``persist=True`` across frames (tracker is NOT reset per frame)
* COCO vehicle classes ``[2, 3, 5, 7]`` (car, motorcycle, bus, truck)
* Supervision annotators for boxes / labels / traces

It does **not** modify ``src/vehicle_tracking/``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import cv2

# Defaults mirrored from src/vehicle_tracking/tracker.py
DEFAULT_VEHICLE_CLASSES = [2, 3, 5, 7]
DEFAULT_IMGSZ = 1024
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.5
DEFAULT_TRACKER = "botsort.yaml"
COORDINATE_CONVENTION = "xyxy_absolute_pixels_origin_top_left"


@dataclass
class TrackingConfig:
    """Central experiment configuration for the notebook adapter."""

    experiment_name: str = "accident_intel_tracking_kaggle"
    dataset_path: str = "/kaggle/input/YOUR_DATASET_NAME"
    video_path: str | None = None
    video_glob: str = "**/*.{mp4,mov,avi,mkv,webm}"
    output_dir: str = "/kaggle/working/tracking_results"
    model_path: str = "/kaggle/input/YOUR_WEIGHTS_DATASET/yolo11x.pt"
    tracker: str = DEFAULT_TRACKER
    conf: float = DEFAULT_CONF
    iou: float = DEFAULT_IOU
    imgsz: int = DEFAULT_IMGSZ
    classes: list[int] = field(default_factory=lambda: list(DEFAULT_VEHICLE_CLASSES))
    device: str | None = None  # None = ultralytics auto
    max_frames: int | None = 300
    warmup_frames: int = 5
    save_annotated_video: bool = True
    save_preview_frames: int = 6
    random_seed: int = 42
    allow_weight_download: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VideoInfo:
    path: str
    video_id: str
    width: int
    height: int
    fps: float
    frame_count_reported: int
    duration_seconds: float | None


@dataclass
class RunResult:
    video: VideoInfo
    trajectories: dict[str, Any]
    flat_records: list[dict[str, Any]]
    annotated_video_path: str | None
    trajectories_json_path: str
    flat_csv_path: str
    flat_json_path: str
    timings: dict[str, float]
    processed_frames: int
    device_used: str
    detector: str
    tracker: str


def discover_videos(dataset_path: str | Path, patterns: Iterable[str] | None = None) -> list[Path]:
    """Recursively find video files under ``dataset_path``."""
    root = Path(dataset_path)
    if not root.exists():
        return []
    exts = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    videos = sorted({p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts})
    return videos


def inspect_video(path: str | Path) -> VideoInfo:
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = (reported / fps) if fps > 0 and reported > 0 else None
        return VideoInfo(
            path=str(path),
            video_id=path.stem,
            width=width,
            height=height,
            fps=fps,
            frame_count_reported=reported,
            duration_seconds=duration,
        )
    finally:
        cap.release()


def resolve_device(requested: str | None) -> str:
    """Return a device string for Ultralytics without crashing when CUDA is absent."""
    import torch

    if requested is None or requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") or requested.isdigit():
        if not torch.cuda.is_available():
            return "cpu"
        return requested
    return requested


def load_yolo_model(model_path: str | Path, *, allow_download: bool = False):
    """Load Ultralytics YOLO weights used by Accident-Intel tracking."""
    from ultralytics import YOLO

    path = Path(model_path)
    if not path.is_file() and not allow_download:
        raise FileNotFoundError(
            f"Model weights not found at {path}. Attach them as a Kaggle Dataset "
            "or set allow_weight_download=True only if internet is enabled."
        )
    return YOLO(str(path))


def trajectories_to_flat_records(
    trajectories: dict[Any, Any],
    *,
    video_id: str,
    fps: float,
) -> list[dict[str, Any]]:
    """Convert production-style trajectory dict to flat per-detection rows.

    Coordinates are absolute pixel ``xyxy`` with origin at the top-left of the
    frame (same as Ultralytics ``box.xyxy`` / production tracker output).
    """
    records: list[dict[str, Any]] = []
    for track_id, info in trajectories.items():
        class_name = info.get("class", "vehicle")
        for frame_str, fdata in (info.get("trajectory") or {}).items():
            frame_index = int(frame_str)
            box = fdata.get("box") or [None, None, None, None]
            timestamp = (frame_index / fps) if fps > 0 else None
            records.append(
                {
                    "video_id": video_id,
                    "frame_index": frame_index,
                    "timestamp_seconds": timestamp,
                    "track_id": int(track_id),
                    "class_id": None,
                    "class_name": class_name,
                    "confidence": fdata.get("confidence"),
                    "x1": box[0],
                    "y1": box[1],
                    "x2": box[2],
                    "y2": box[3],
                    "coordinate_convention": COORDINATE_CONVENTION,
                }
            )
    records.sort(key=lambda row: (row["frame_index"], row["track_id"]))
    return records


def run_tracking_on_video(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    model=None,
    model_path: str | Path | None = None,
    conf: float = DEFAULT_CONF,
    iou: float = DEFAULT_IOU,
    imgsz: int = DEFAULT_IMGSZ,
    classes: list[int] | None = None,
    tracker: str = DEFAULT_TRACKER,
    device: str | None = None,
    max_frames: int | None = None,
    warmup_frames: int = 0,
    save_annotated_video: bool = True,
    allow_weight_download: bool = False,
) -> RunResult:
    """Run Accident-Intel-equivalent YOLO11 + BoT-SORT tracking on one video.

    The tracker state is kept across frames via ``persist=True``. A fresh YOLO
    model instance should be used per independent video because Ultralytics
    stores tracker state on the model object.
    """
    import supervision as sv
    import torch

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    info = inspect_video(video_path)
    if not info.fps > 0 or info.width <= 0 or info.height <= 0:
        raise ValueError(f"Invalid video metadata for {video_path}: {info}")

    device_used = resolve_device(device)
    classes = list(DEFAULT_VEHICLE_CLASSES if classes is None else classes)

    load_t0 = time.perf_counter()
    if model is None:
        if model_path is None:
            raise ValueError("Provide model or model_path")
        model = load_yolo_model(model_path, allow_download=allow_weight_download)
    model_load_seconds = time.perf_counter() - load_t0

    annotated_path = output_dir / f"{info.video_id}_tracked.mp4"
    trajectories_path = output_dir / f"{info.video_id}_trajectories.json"
    flat_csv_path = output_dir / f"{info.video_id}_tracking_results.csv"
    flat_json_path = output_dir / f"{info.video_id}_tracking_results.json"

    cap = cv2.VideoCapture(str(video_path))
    writer = None
    trajectories: dict[Any, Any] = {}
    flat_live: list[dict[str, Any]] = []

    decode_seconds = 0.0
    infer_seconds = 0.0
    annotate_seconds = 0.0
    measured_infer_seconds = 0.0
    measured_frames = 0
    processed_frames = 0
    peak_gpu_mem_mb: float | None = None

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    trace_annotator = sv.TraceAnnotator(trace_length=50, thickness=2)

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        if save_annotated_video:
            writer = cv2.VideoWriter(
                str(annotated_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                info.fps,
                (info.width, info.height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not create output video: {annotated_path}")

        frame_idx = 0
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break

            t_decode = time.perf_counter()
            ok, frame = cap.read()
            decode_seconds += time.perf_counter() - t_decode
            if not ok or frame is None:
                break

            t_infer = time.perf_counter()
            results = model.track(
                frame,
                imgsz=imgsz,
                persist=True,
                tracker=tracker,
                conf=conf,
                iou=iou,
                classes=classes,
                device=device_used,
                verbose=False,
            )
            infer_dt = time.perf_counter() - t_infer
            infer_seconds += infer_dt
            if frame_idx >= warmup_frames:
                measured_infer_seconds += infer_dt
                measured_frames += 1

            result = results[0]
            detections = sv.Detections.from_ultralytics(result)

            if result.boxes.id is not None:
                track_ids = result.boxes.id.int().cpu().tolist()
                for box, track_id in zip(result.boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())
                    cls = int(box.cls[0])
                    conf_v = float(box.conf[0])
                    class_name = model.names[cls]
                    cx = (x1 + x2) / 2
                    cy = (y1 + y2) / 2
                    if track_id not in trajectories:
                        trajectories[track_id] = {"class": class_name, "trajectory": {}}
                    trajectories[track_id]["trajectory"][str(frame_idx)] = {
                        "center": [cx, cy],
                        "box": [x1, y1, x2, y2],
                        "confidence": conf_v,
                    }
                    flat_live.append(
                        {
                            "video_id": info.video_id,
                            "frame_index": frame_idx,
                            "timestamp_seconds": frame_idx / info.fps if info.fps > 0 else None,
                            "track_id": int(track_id),
                            "class_id": cls,
                            "class_name": class_name,
                            "confidence": conf_v,
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "coordinate_convention": COORDINATE_CONVENTION,
                        }
                    )

            t_ann = time.perf_counter()
            labels = []
            if detections.tracker_id is not None:
                for class_id, tracker_id in zip(detections.class_id, detections.tracker_id):
                    labels.append(f"{model.names[class_id]} ID:{tracker_id}")
            else:
                labels = [model.names[int(class_id)] for class_id in detections.class_id]

            annotated = frame.copy()
            if detections.tracker_id is not None:
                annotated = trace_annotator.annotate(scene=annotated, detections=detections)
            annotated = box_annotator.annotate(scene=annotated, detections=detections)
            annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
            if writer is not None:
                writer.write(annotated)
            annotate_seconds += time.perf_counter() - t_ann

            if torch.cuda.is_available():
                try:
                    mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
                    peak_gpu_mem_mb = mem if peak_gpu_mem_mb is None else max(peak_gpu_mem_mb, mem)
                except Exception:
                    pass

            frame_idx += 1
            processed_frames = frame_idx
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    # Persist production-compatible trajectories + flat exports
    with trajectories_path.open("w", encoding="utf-8") as handle:
        # JSON keys as strings for compatibility with production tracker output
        serializable = {
            str(track_id): payload for track_id, payload in trajectories.items()
        }
        json.dump(serializable, handle, indent=4)

    flat_records = flat_live
    _write_csv(flat_csv_path, flat_records)
    with flat_json_path.open("w", encoding="utf-8") as handle:
        json.dump(flat_records, handle, indent=2)

    avg_ms = (measured_infer_seconds / measured_frames * 1000.0) if measured_frames else None
    throughput = (measured_frames / measured_infer_seconds) if measured_infer_seconds > 0 else None

    timings = {
        "model_load_seconds": model_load_seconds,
        "decode_seconds": decode_seconds,
        "detect_track_seconds": infer_seconds,
        "annotate_write_seconds": annotate_seconds,
        "measured_detect_track_seconds_after_warmup": measured_infer_seconds,
        "measured_frames_after_warmup": measured_frames,
        "avg_detect_track_ms_per_frame": avg_ms,
        "detect_track_throughput_fps": throughput,
        "peak_gpu_memory_mb": peak_gpu_mem_mb,
        "total_pipeline_seconds": model_load_seconds + decode_seconds + infer_seconds + annotate_seconds,
    }

    return RunResult(
        video=info,
        trajectories={str(k): v for k, v in trajectories.items()},
        flat_records=flat_records,
        annotated_video_path=str(annotated_path) if save_annotated_video else None,
        trajectories_json_path=str(trajectories_path),
        flat_csv_path=str(flat_csv_path),
        flat_json_path=str(flat_json_path),
        timings=timings,
        processed_frames=processed_frames,
        device_used=device_used,
        detector="YOLO11x (Ultralytics YOLO.track)",
        tracker=tracker,
    )


def run_production_process_video(
    video_path: str | Path,
    output_video: str | Path,
    output_json: str | Path,
    model_path: str | Path,
):
    """Call the exact production ``process_video`` entry point when desired."""
    from src.vehicle_tracking.tracker import process_video

    return process_video(
        input_path=str(video_path),
        output_video=str(output_video),
        output_json=str(output_json),
        model_path=str(model_path),
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    fieldnames = [
        "video_id",
        "frame_index",
        "timestamp_seconds",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "coordinate_convention",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})
