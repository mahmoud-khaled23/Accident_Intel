"""ACCIDENT (Kaggle picekl/accident) discovery and metadata helpers.

Dataset card layout (as published)::

    /kaggle/input/accident/
      annotation_classes.yaml
      metadata-real.csv
      metadata-synthetic.csv
      real_videos/ ...
      synthetic_videos/ ...

Real clips provide accident **time / spatial centroid / collision type**.
They do **not** provide object-level tracking ground truth.

Synthetic clips may additionally ship dense boxes / tracklets / COCO-YOLO
exports — discovered dynamically; never assumed.

Accident metadata must not be treated as MOT ground truth.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


@dataclass
class AccidentDatasetSummary:
    root: str
    real_video_count: int
    synthetic_video_count: int
    other_video_count: int
    metadata_files: list[str]
    annotation_files: list[str]
    yaml_files: list[str]
    real_metadata_columns: list[str]
    synthetic_metadata_columns: list[str]
    has_object_tracking_gt_real: bool
    has_object_tracking_gt_synthetic: bool | None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_dataset_root(candidates: list[str | Path] | None = None) -> Path | None:
    defaults = [
        Path("/kaggle/input/accident"),
        Path("/kaggle/input"),
    ]
    for c in candidates or []:
        defaults.insert(0, Path(c))
    for root in defaults:
        if not root.exists():
            continue
        # Prefer explicit accident root
        if (root / "metadata-real.csv").exists() or (root / "real_videos").exists():
            return root
        # Search one level for accident-like folders
        for child in root.iterdir():
            if child.is_dir() and (
                (child / "metadata-real.csv").exists() or (child / "real_videos").exists()
            ):
                return child
    return None


def list_tree(root: Path, max_entries: int = 80) -> list[str]:
    rows: list[str] = []
    if not root.exists():
        return [f"(missing) {root}"]
    for i, p in enumerate(sorted(root.rglob("*"))):
        if i >= max_entries:
            rows.append(f"... truncated after {max_entries} entries")
            break
        rel = p.relative_to(root)
        kind = "DIR" if p.is_dir() else f"FILE {p.suffix or ''}"
        rows.append(f"{kind:12} {rel}")
    return rows


def discover_videos(root: Path) -> dict[str, list[Path]]:
    videos = {"real": [], "synthetic": [], "other": []}
    if not root.exists():
        return videos
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        parts = {x.lower() for x in p.parts}
        path_l = str(p).lower()
        if "synthetic" in path_l or "carla" in path_l:
            videos["synthetic"].append(p)
        elif "real" in path_l:
            videos["real"].append(p)
        else:
            videos["other"].append(p)
    for k in videos:
        videos[k] = sorted(videos[k])
    return videos


def _read_csv_safe(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        try:
            return pd.read_csv(path, sep=";")
        except Exception:
            return None


def load_metadata_tables(root: Path) -> dict[str, pd.DataFrame]:
    """Load known metadata CSVs if present; also pick up labels.csv variants."""
    tables: dict[str, pd.DataFrame] = {}
    candidates = [
        root / "metadata-real.csv",
        root / "metadata-synthetic.csv",
        root / "real_videos" / "labels.csv",
        root / "real_videos" / "test_metadata.csv",
        root / "synthetic_videos" / "labels.csv",
    ]
    candidates.extend(sorted(root.rglob("metadata*.csv"))[:10])
    candidates.extend(sorted(root.rglob("*labels*.csv"))[:10])
    seen = set()
    for path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen or not path.is_file():
            continue
        seen.add(key)
        df = _read_csv_safe(path)
        if df is not None:
            tables[str(path.relative_to(root) if path.is_relative_to(root) else path)] = df
    return tables


def infer_tracking_gt_availability(root: Path, tables: dict[str, pd.DataFrame]) -> tuple[bool, bool | None, list[str]]:
    """Heuristic: real ACCIDENT clips lack object track IDs; synthetic may have them."""
    notes: list[str] = []
    real_has = False
    synth_has: bool | None = None

    # Look for MOT / COCO / YOLO label trees under synthetic
    synth_markers = list(root.rglob("gt/gt.txt"))[:5]
    synth_markers += list(root.rglob("annotations/instances*.json"))[:5]
    synth_markers += [p for p in root.rglob("*.json") if "track" in p.name.lower()][:10]
    yolo_labels = list((root / "synthetic_videos").rglob("labels/**/*.txt")) if (root / "synthetic_videos").exists() else []
    if not yolo_labels:
        yolo_labels = [p for p in root.rglob("*.txt") if "label" in str(p).lower()][:5]

    if synth_markers or yolo_labels:
        synth_has = True
        notes.append(
            f"Possible synthetic object/track annotations found "
            f"({len(synth_markers)} marker files, {len(yolo_labels)} label-like txts). Inspect before claiming MOT GT."
        )
    else:
        synth_has = False
        notes.append(
            "No obvious synthetic MOT/COCO/YOLO track annotation trees found in this mount. "
            "Dense CARLA annotations may live in a separate package — discover before quantitative MOT eval."
        )

    # Real metadata columns that are accident-level, not track-level
    for name, df in tables.items():
        cols = {c.lower() for c in df.columns}
        if {"track_id", "object_id", "bbox_x", "x1", "xmin"} & cols and "frame" in "".join(cols):
            if "synthetic" in name.lower():
                synth_has = True
            elif "real" in name.lower():
                # Still likely not full MOT — flag for inspection
                notes.append(f"{name} has box/id-like columns; inspect before treating as tracking GT.")
        if any(c in cols for c in ("accident_frame", "accident_time", "collision_type", "type")):
            notes.append(
                f"{name}: accident localization/type metadata present — "
                "NOT object-tracking ground truth."
            )

    notes.append(
        "Per ACCIDENT paper/card: real videos annotate when/where/what of the accident; "
        "object detection/segmentation/tracking GT is not provided for the real set."
    )
    return real_has, synth_has, notes


def summarize_accident_dataset(root: str | Path) -> AccidentDatasetSummary:
    root = Path(root)
    videos = discover_videos(root)
    tables = load_metadata_tables(root)
    yaml_files = [str(p.relative_to(root)) for p in root.rglob("*.yaml")][:20] if root.exists() else []
    ann_files = []
    for pat in ("*.json", "*.csv", "*.yaml", "*.yml"):
        if root.exists():
            ann_files.extend(str(p.relative_to(root)) for p in root.rglob(pat) if p.is_file())
    ann_files = sorted(set(ann_files))[:80]

    real_cols: list[str] = []
    synth_cols: list[str] = []
    for name, df in tables.items():
        if "real" in name.lower() and not real_cols:
            real_cols = list(df.columns)
        if "synthetic" in name.lower() and not synth_cols:
            synth_cols = list(df.columns)

    real_has, synth_has, notes = infer_tracking_gt_availability(root, tables)
    if not root.exists():
        notes.insert(0, f"Dataset root missing: {root}. Attach Kaggle dataset picekl/accident.")

    return AccidentDatasetSummary(
        root=str(root),
        real_video_count=len(videos["real"]),
        synthetic_video_count=len(videos["synthetic"]),
        other_video_count=len(videos["other"]),
        metadata_files=list(tables.keys()),
        annotation_files=ann_files,
        yaml_files=yaml_files,
        real_metadata_columns=real_cols,
        synthetic_metadata_columns=synth_cols,
        has_object_tracking_gt_real=real_has,
        has_object_tracking_gt_synthetic=synth_has,
        notes=notes,
    )


def video_metadata(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return {"path": str(path), "error": "cannot_open"}
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = (n / fps) if fps > 0 and n > 0 else None
        return {
            "path": str(path),
            "video_id": path.stem,
            "width": w,
            "height": h,
            "fps": fps,
            "frame_count_reported": n,
            "duration_seconds": dur,
            "subset": (
                "synthetic"
                if "synthetic" in str(path).lower()
                else "real"
                if "real" in str(path).lower()
                else "other"
            ),
        }
    finally:
        cap.release()


def resolve_accident_frame(row: dict[str, Any] | pd.Series) -> int | None:
    """Parse accident_frame from metadata; handle 'no_frames' sentinel."""
    for key in ("accident_frame", "impact_frame", "frame", "accidentFrame"):
        if key not in row and hasattr(row, "index") and key not in list(row.index):
            continue
        val = row[key] if key in row else None
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        if isinstance(val, str) and val.strip().lower() in {"no_frames", "nan", ""}:
            return None
        try:
            return int(float(val))
        except Exception:
            continue
    return None


def resolve_impact_xy(row: dict[str, Any] | pd.Series) -> tuple[float | None, float | None]:
    candidates = [
        ("accident_x", "accident_y"),
        ("center_x", "center_y"),
        ("x", "y"),
        ("impact_x", "impact_y"),
    ]
    for kx, ky in candidates:
        if kx in row and ky in row:
            try:
                return float(row[kx]), float(row[ky])
            except Exception:
                continue
    return None, None


def match_video_metadata(
    video_path: Path,
    tables: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Best-effort join of a video file to a metadata row by stem/path."""
    stem = video_path.stem
    name = video_path.name
    for tname, df in tables.items():
        if df is None or df.empty:
            continue
        # column heuristics
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype).startswith("string"):
                mask = df[col].astype(str).str.contains(re.escape(stem), na=False) | (
                    df[col].astype(str) == name
                )
                if mask.any():
                    row = df.loc[mask].iloc[0].to_dict()
                    row["_metadata_table"] = tname
                    return row
    return {}
