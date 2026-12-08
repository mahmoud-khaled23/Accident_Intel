"""Standalone detection+tracking pipeline for the ACCIDENT dataset notebook.

Uses Ultralytics YOLO + built-in ByteTrack / BoT-SORT (same stack family as
Accident-Intel production). Expands COCO classes to include person & bicycle
for this experiment (production Accident-Intel uses vehicles only).

Does not modify ``src/vehicle_tracking/``.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Experiment classes: person, bicycle, car, motorcycle, bus, truck
EXPERIMENT_CLASSES = [0, 1, 2, 3, 5, 7]
CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}
PEDESTRIAN_CLASS_IDS = {0}

TRACKERS = {
    "bytetrack": "bytetrack.yaml",
    "botsort": "botsort.yaml",
}


@dataclass
class ExperimentConfig:
    experiment_name: str = "accident_dataset_tracking"
    dataset_root: str = "/kaggle/input/accident"
    output_root: str = "/kaggle/working/tracking_outputs"
    model_path: str = "yolo11n.pt"  # lightweight; override with attached weights
    allow_weight_download: bool = False
    trackers: list[str] = field(default_factory=lambda: ["bytetrack", "botsort"])
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 640
    classes: list[int] = field(default_factory=lambda: list(EXPERIMENT_CLASSES))
    device: str = "auto"
    max_videos: int = 2
    max_frames_per_video: int | None = 120
    frame_skip: int = 1
    warmup_frames: int = 5
    subset: str = "real"  # real | synthetic | both
    save_videos: bool = True
    preview_frames: int = 4
    random_seed: int = 42
    short_track_max_frames: int = 5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(requested: str | None) -> str:
    import torch

    if requested is None or requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if (requested.startswith("cuda") or requested.isdigit()) and not torch.cuda.is_available():
        return "cpu"
    return requested


def load_model(model_path: str | Path, *, allow_download: bool = False):
    from ultralytics import YOLO

    path = Path(model_path)
    # Bare names like yolo11n.pt trigger Ultralytics download unless blocked
    if path.suffix == ".pt" and not path.is_file() and "/" not in str(model_path) and not allow_download:
        raise FileNotFoundError(
            f"Weights '{model_path}' not found locally. Attach a Kaggle Dataset with the "
            "checkpoint or set allow_weight_download=True (requires internet)."
        )
    if path.is_file() or allow_download or "/" not in str(model_path):
        if path.is_file():
            return YOLO(str(path))
        if allow_download:
            return YOLO(str(model_path))
    raise FileNotFoundError(f"Cannot load model: {model_path}")


def category_of(class_id: int) -> str:
    if class_id in PEDESTRIAN_CLASS_IDS:
        return "pedestrian"
    if class_id in VEHICLE_CLASS_IDS:
        return "vehicle"
    return "other"


def run_video_tracking(
    video_path: str | Path,
    *,
    model,
    tracker_name: str,
    conf: float,
    iou: float,
    imgsz: int,
    classes: list[int],
    device: str,
    max_frames: int | None = None,
    frame_skip: int = 1,
    warmup_frames: int = 0,
    save_video_path: str | Path | None = None,
    impact_frame: int | None = None,
    impact_xy: tuple[float | None, float | None] | None = None,
) -> dict[str, Any]:
    """Detect + track one video. Tracker persists across frames (not reset)."""
    import supervision as sv
    import torch

    video_path = Path(video_path)
    tracker_yaml = TRACKERS.get(tracker_name.lower(), tracker_name)
    video_id = video_path.stem

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 1.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    writer = None
    if save_video_path is not None:
        save_video_path = Path(save_video_path)
        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(save_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(fps / max(frame_skip, 1), 1.0),
            (width, height),
        )

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    trace_annotator = sv.TraceAnnotator(trace_length=40, thickness=2)

    records: list[dict[str, Any]] = []
    decode_s = detect_s = track_annotate_s = 0.0
    # Ultralytics model.track combines detect+track; we still separate decode vs infer wall time
    measured_infer = 0.0
    measured_frames = 0
    peak_gpu = None
    processed = 0
    frame_idx = 0
    objects_per_frame: list[int] = []

    try:
        while True:
            if max_frames is not None and processed >= max_frames:
                break
            t0 = time.perf_counter()
            ok, frame = cap.read()
            decode_s += time.perf_counter() - t0
            if not ok or frame is None:
                break

            if frame_skip > 1 and (frame_idx % frame_skip) != 0:
                frame_idx += 1
                continue

            t1 = time.perf_counter()
            results = model.track(
                frame,
                imgsz=imgsz,
                persist=True,
                tracker=tracker_yaml,
                conf=conf,
                iou=iou,
                classes=classes,
                device=device,
                verbose=False,
            )
            infer_dt = time.perf_counter() - t1
            detect_s += infer_dt
            if processed >= warmup_frames:
                measured_infer += infer_dt
                measured_frames += 1

            result = results[0]
            detections = sv.Detections.from_ultralytics(result)
            n_obj = 0

            if result.boxes is not None and result.boxes.id is not None:
                track_ids = result.boxes.id.int().cpu().tolist()
                for box, tid in zip(result.boxes, track_ids):
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].cpu().tolist()]
                    cls = int(box.cls[0])
                    conf_v = float(box.conf[0])
                    w = x2 - x1
                    h = y2 - y1
                    records.append(
                        {
                            "video_id": video_id,
                            "frame_id": frame_idx,
                            "timestamp": frame_idx / fps if fps > 0 else None,
                            "track_id": int(tid),
                            "class_id": cls,
                            "class_name": CLASS_NAMES.get(cls, str(cls)),
                            "object_category": category_of(cls),
                            "confidence": conf_v,
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "bbox_center_x": (x1 + x2) / 2.0,
                            "bbox_center_y": (y1 + y2) / 2.0,
                            "bbox_width": w,
                            "bbox_height": h,
                            "tracker": tracker_name,
                        }
                    )
                    n_obj += 1
            objects_per_frame.append(n_obj)

            t2 = time.perf_counter()
            labels = []
            if detections.tracker_id is not None:
                for class_id, tracker_id in zip(detections.class_id, detections.tracker_id):
                    labels.append(f"{CLASS_NAMES.get(int(class_id), class_id)} ID:{tracker_id}")
            else:
                labels = [CLASS_NAMES.get(int(c), str(c)) for c in detections.class_id]

            annotated = frame.copy()
            if detections.tracker_id is not None:
                annotated = trace_annotator.annotate(scene=annotated, detections=detections)
            annotated = box_annotator.annotate(scene=annotated, detections=detections)
            annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

            # Accident overlay (metadata only — not tracking GT)
            if impact_frame is not None and abs(frame_idx - impact_frame) <= 1:
                cv2.putText(
                    annotated,
                    f"ACCIDENT FRAME ~{impact_frame}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                )
            if impact_xy and impact_xy[0] is not None and impact_xy[1] is not None:
                # Heuristic: if values look normalized, scale to pixels
                ix, iy = float(impact_xy[0]), float(impact_xy[1])
                if 0.0 <= ix <= 1.5 and 0.0 <= iy <= 1.5:
                    ix, iy = ix * width, iy * height
                cv2.drawMarker(annotated, (int(ix), int(iy)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)

            if writer is not None:
                writer.write(annotated)
            track_annotate_s += time.perf_counter() - t2

            if torch.cuda.is_available():
                try:
                    mem = torch.cuda.max_memory_allocated() / (1024**2)
                    peak_gpu = mem if peak_gpu is None else max(peak_gpu, mem)
                except Exception:
                    pass

            frame_idx += 1
            processed += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    return {
        "video_id": video_id,
        "video_path": str(video_path),
        "tracker": tracker_name,
        "records": records,
        "processed_frames": processed,
        "fps": fps,
        "width": width,
        "height": height,
        "objects_per_frame": objects_per_frame,
        "annotated_video": str(save_video_path) if save_video_path else None,
        "timings": {
            "decode_seconds": decode_s,
            "detect_track_seconds": detect_s,
            "annotate_write_seconds": track_annotate_s,
            "measured_detect_track_seconds": measured_infer,
            "measured_frames": measured_frames,
            "avg_detect_track_ms": (measured_infer / measured_frames * 1000) if measured_frames else None,
            "throughput_fps": (measured_frames / measured_infer) if measured_infer > 0 else None,
            "peak_gpu_memory_mb": peak_gpu,
            "total_seconds": decode_s + detect_s + track_annotate_s,
        },
    }


def diagnostic_track_metrics(records: list[dict[str, Any]], *, short_max: int = 5) -> dict[str, Any]:
    """Descriptive metrics when object-level tracking GT is unavailable."""
    if not records:
        return {
            "total_detections": 0,
            "unique_track_ids": 0,
            "avg_track_duration_frames": None,
            "median_track_duration_frames": None,
            "max_track_duration_frames": None,
            "avg_objects_per_frame": 0,
            "short_lived_tracks": 0,
            "note": "diagnostic_only_not_ground_truth_accuracy",
        }

    import pandas as pd

    df = pd.DataFrame(records)
    durations = df.groupby("track_id")["frame_id"].agg(lambda s: int(s.max() - s.min() + 1))
    per_frame = df.groupby("frame_id").size()
    # Fragmentation proxy: tracks that disappear then a new ID appears same class nearby — hard;
    # report short-lived ratio and id churn (unique ids / frames)
    return {
        "total_detections": int(len(df)),
        "unique_track_ids": int(df["track_id"].nunique()),
        "avg_track_duration_frames": float(durations.mean()),
        "median_track_duration_frames": float(durations.median()),
        "max_track_duration_frames": int(durations.max()),
        "avg_objects_per_frame": float(per_frame.mean()),
        "short_lived_tracks": int((durations <= short_max).sum()),
        "short_lived_track_ratio": float((durations <= short_max).mean()),
        "id_churn_ids_per_100_frames": float(df["track_id"].nunique() / max(df["frame_id"].nunique(), 1) * 100),
        "mean_confidence": float(df["confidence"].mean()),
        "vehicle_detections": int((df["object_category"] == "vehicle").sum()),
        "pedestrian_detections": int((df["object_category"] == "pedestrian").sum()),
        "note": "diagnostic_only_not_ground_truth_accuracy",
    }


def save_records_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "video_id",
        "frame_id",
        "timestamp",
        "track_id",
        "class_id",
        "class_name",
        "object_category",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "bbox_center_x",
        "bbox_center_y",
        "bbox_width",
        "bbox_height",
        "tracker",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)


def accident_window_stability(
    records: list[dict[str, Any]],
    impact_frame: int | None,
    *,
    window: int = 15,
) -> dict[str, Any]:
    """Compare track continuity before / during / after annotated accident frame."""
    if impact_frame is None or not records:
        return {
            "available": False,
            "reason": "No accident_frame metadata or no tracks",
        }
    import pandas as pd

    df = pd.DataFrame(records)
    phases = {
        "before": (impact_frame - window, impact_frame - 1),
        "during": (impact_frame - 2, impact_frame + 2),
        "after": (impact_frame + 1, impact_frame + window),
    }
    out: dict[str, Any] = {"available": True, "impact_frame": impact_frame, "phases": {}}
    for name, (a, b) in phases.items():
        sub = df[(df["frame_id"] >= a) & (df["frame_id"] <= b)]
        out["phases"][name] = {
            "frames_span": [a, b],
            "detections": int(len(sub)),
            "unique_tracks": int(sub["track_id"].nunique()) if len(sub) else 0,
            "avg_objects_per_frame": float(sub.groupby("frame_id").size().mean()) if len(sub) else 0.0,
        }
    # Tracks present before that survive after
    before_ids = set(df[(df["frame_id"] >= impact_frame - window) & (df["frame_id"] < impact_frame)]["track_id"])
    after_ids = set(df[(df["frame_id"] > impact_frame) & (df["frame_id"] <= impact_frame + window)]["track_id"])
    out["tracks_surviving_impact"] = int(len(before_ids & after_ids))
    out["tracks_lost_at_impact"] = int(len(before_ids - after_ids))
    out["tracks_new_after_impact"] = int(len(after_ids - before_ids))
    out["caveat"] = (
        "Diagnostic continuity around accident metadata only; "
        "does not prove liability or identify the at-fault vehicle."
    )
    return out
