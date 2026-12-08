"""CityFlowV2 (AI City Challenge 2022 Track 1) dataset helpers for notebooks.

The full dataset is **not** redistributed with Accident-Intel. These helpers
discover whatever layout is mounted under a user-provided root (typically
``/kaggle/input/...``) instead of hard-coding a single assumed tree.

Documented / commonly observed layout (CityFlow / CityFlowV2 family)::

    <root>/
      ReadMe.txt | README.txt | README.md   (optional)
      cam_timestamp/  or cam_timestamp.txt  (sync offsets)
      cam_framenum/                         (optional frame counts)
      train/
        S01/
          c001/
            vdo.avi | vdo.mp4 | *.mp4
            gt/gt.txt                       (MOTChallenge-style, global IDs)
            det/                            (baseline detections — not GT)
            mtsc/                           (baseline single-camera tracks — not GT)
            calibration.txt
            roi.jpg
          c002/ ...
        S03/ S04/
      validation/  or  val/
        S02/ S05/
      test/
        S06/

Official Track 1 notes (aicitychallenge.org/2022-data-and-evaluation):

* Pixel coordinates are **0-based**.
* Submission **frame_id starts at 1**.
* Numeric video/camera IDs come from **alphanumeric sorting** of folder names,
  numbering from 1.
* Primary MTMC metric: **IDF1**.
* GT annotates vehicles seen in **≥ 2 cameras** (plus FAQ exclusion rules).
* Baseline ``det/`` and ``mtsc/`` are **not** ground truth.

License: NVIDIA / AI City Challenge dataset license — non-commercial academic
use after the challenge; do not redistribute via GitHub.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv", ".webm", ".m4v"}
SCENARIO_RE = re.compile(r"^S\d+$", re.IGNORECASE)
CAMERA_RE = re.compile(r"^c\d+$", re.IGNORECASE)


@dataclass
class CameraSequence:
    scenario_id: str
    camera_folder: str  # e.g. c001
    camera_numeric_id: int  # digits from folder, e.g. 1
    official_camera_id: int  # alphanumeric rank among all cameras (1..N)
    split: str  # train / validation / test / unknown
    sequence_dir: str
    video_path: str | None
    gt_path: str | None
    det_dir: str | None
    mtsc_dir: str | None
    calibration_path: str | None
    roi_path: str | None
    sync_offset_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetSummary:
    root: str
    splits: dict[str, list[str]]
    n_scenarios: int
    n_cameras: int
    n_videos: int
    n_gt_files: int
    n_gt_boxes: int | None
    n_gt_identities: int | None
    sequences: list[CameraSequence]
    sync_offsets: dict[str, float]
    readme_paths: list[str]
    eval_tool_candidates: list[str]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sequences"] = [s.to_dict() for s in self.sequences]
        return d


def _find_readme(root: Path) -> list[Path]:
    names = ("ReadMe.txt", "README.txt", "readme.txt", "README.md", "Readme.md")
    found = []
    for name in names:
        p = root / name
        if p.is_file():
            found.append(p)
    found.extend(sorted(root.rglob("ReadMe.txt"))[:5])
    # unique preserve order
    seen = set()
    out = []
    for p in found:
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _infer_split(path: Path, root: Path) -> str:
    parts = [p.lower() for p in path.relative_to(root).parts]
    for token in ("train", "training"):
        if token in parts:
            return "train"
    for token in ("validation", "val", "valid"):
        if token in parts:
            return "validation"
    for token in ("test", "testing"):
        if token in parts:
            return "test"
    return "unknown"


def _find_video(cam_dir: Path) -> Path | None:
    preferred = ["vdo.avi", "vdo.mp4", "vdo.mov"]
    for name in preferred:
        p = cam_dir / name
        if p.is_file():
            return p
    vids = sorted(p for p in cam_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    return vids[0] if vids else None


def _load_sync_offsets(root: Path) -> dict[str, float]:
    """Parse cam_timestamp files into {camera_folder_lower: offset_seconds}."""
    offsets: dict[str, float] = {}
    candidates: list[Path] = []
    for name in ("cam_timestamp", "cam_timestamps", "timestamp"):
        p = root / name
        if p.is_dir():
            candidates.extend(sorted(p.glob("*")))
        elif p.is_file():
            candidates.append(p)
    candidates.extend(sorted(root.rglob("cam_timestamp*"))[:20])

    for path in candidates:
        if path.is_dir():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        # Formats seen in the wild:
        #   c001 1.5
        #   c001: 1.5
        #   one file per camera containing a single float
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if len(lines) == 1 and CAMERA_RE.match(path.stem):
            try:
                offsets[path.stem.lower()] = float(lines[0].split()[0])
                continue
            except ValueError:
                pass
        for ln in lines:
            ln = ln.replace(":", " ")
            parts = ln.split()
            if len(parts) >= 2 and CAMERA_RE.match(parts[0]):
                try:
                    offsets[parts[0].lower()] = float(parts[1])
                except ValueError:
                    continue
            elif len(parts) == 1:
                # bare float keyed by filename stem if camera-like
                try:
                    val = float(parts[0])
                    if CAMERA_RE.match(path.stem):
                        offsets[path.stem.lower()] = val
                except ValueError:
                    continue
    return offsets


def discover_cityflow_sequences(dataset_root: str | Path) -> list[CameraSequence]:
    root = Path(dataset_root)
    if not root.exists():
        return []

    cam_dirs: list[Path] = []
    for p in root.rglob("*"):
        if p.is_dir() and CAMERA_RE.match(p.name):
            # Prefer leaf camera dirs that contain video or gt
            if _find_video(p) or (p / "gt" / "gt.txt").is_file() or (p / "gt.txt").is_file():
                cam_dirs.append(p)
    cam_dirs = sorted(set(cam_dirs), key=lambda p: str(p).lower())

    # Official numeric IDs: alphanumeric sort of camera folder names globally
    unique_cam_names = sorted({d.name.lower() for d in cam_dirs})
    official_id_map = {name: i + 1 for i, name in enumerate(unique_cam_names)}
    offsets = _load_sync_offsets(root)

    sequences: list[CameraSequence] = []
    for cam_dir in cam_dirs:
        scenario = "unknown"
        for part in cam_dir.parts:
            if SCENARIO_RE.match(part):
                scenario = part.upper()
                break
        gt = cam_dir / "gt" / "gt.txt"
        if not gt.is_file():
            alt = cam_dir / "gt.txt"
            gt = alt if alt.is_file() else None
        det = cam_dir / "det"
        mtsc = cam_dir / "mtsc"
        calib = cam_dir / "calibration.txt"
        roi = None
        for cand in ("roi.jpg", "roi.png", "ROI.jpg"):
            if (cam_dir / cand).is_file():
                roi = cam_dir / cand
                break
        cam_key = cam_dir.name.lower()
        numeric = int(re.sub(r"[^0-9]", "", cam_dir.name) or 0)
        sequences.append(
            CameraSequence(
                scenario_id=scenario,
                camera_folder=cam_dir.name,
                camera_numeric_id=numeric,
                official_camera_id=official_id_map[cam_key],
                split=_infer_split(cam_dir, root),
                sequence_dir=str(cam_dir),
                video_path=str(v) if (v := _find_video(cam_dir)) else None,
                gt_path=str(gt) if gt else None,
                det_dir=str(det) if det.is_dir() else None,
                mtsc_dir=str(mtsc) if mtsc.is_dir() else None,
                calibration_path=str(calib) if calib.is_file() else None,
                roi_path=str(roi) if roi else None,
                sync_offset_seconds=offsets.get(cam_key),
            )
        )
    return sequences


def summarize_dataset(dataset_root: str | Path, *, parse_gt_stats: bool = True) -> DatasetSummary:
    root = Path(dataset_root)
    notes: list[str] = []
    if not root.exists():
        notes.append(f"Dataset root does not exist: {root}")
        return DatasetSummary(
            root=str(root),
            splits={},
            n_scenarios=0,
            n_cameras=0,
            n_videos=0,
            n_gt_files=0,
            n_gt_boxes=None,
            n_gt_identities=None,
            sequences=[],
            sync_offsets={},
            readme_paths=[],
            eval_tool_candidates=[],
            notes=notes,
        )

    sequences = discover_cityflow_sequences(root)
    splits: dict[str, list[str]] = {}
    for seq in sequences:
        splits.setdefault(seq.split, [])
        if seq.scenario_id not in splits[seq.split]:
            splits[seq.split].append(seq.scenario_id)

    scenarios = sorted({s.scenario_id for s in sequences if s.scenario_id != "unknown"})
    cameras = sorted({s.camera_folder for s in sequences})
    videos = [s for s in sequences if s.video_path]
    gt_files = [s for s in sequences if s.gt_path]

    n_boxes = None
    n_ids = None
    if parse_gt_stats and gt_files:
        id_set: set[int] = set()
        box_count = 0
        for seq in gt_files:
            try:
                df = load_mot_gt(seq.gt_path)  # type: ignore[arg-type]
                box_count += len(df)
                id_set.update(int(x) for x in df["vehicle_id"].tolist())
            except Exception as exc:  # pragma: no cover - defensive
                notes.append(f"Failed parsing GT {seq.gt_path}: {exc}")
        n_boxes = box_count
        n_ids = len(id_set)

    readmes = [str(p) for p in _find_readme(root)]
    eval_candidates = [
        str(p)
        for p in list(root.rglob("eval.py"))[:10]
        + list(root.rglob("*evaluat*.py"))[:10]
        + list(root.rglob("*IDF1*"))[:5]
    ]

    notes.append(
        "GT (when present) uses global vehicle IDs for vehicles seen in ≥2 cameras; "
        "unannotated vehicles must not be treated as ordinary false positives without "
        "following the official evaluation protocol / FAQs."
    )
    notes.append(
        "Baseline det/ and mtsc/ folders (if present) are provided results, not ground truth."
    )
    if not sequences:
        notes.append(
            "No CityFlow-style camera folders (cXXX) found. "
            "Attach CityFlowV2 under the configured root or point DATASET_ROOT correctly."
        )

    return DatasetSummary(
        root=str(root),
        splits={k: sorted(v) for k, v in splits.items()},
        n_scenarios=len(scenarios),
        n_cameras=len(cameras),
        n_videos=len(videos),
        n_gt_files=len(gt_files),
        n_gt_boxes=n_boxes,
        n_gt_identities=n_ids,
        sequences=sequences,
        sync_offsets=_load_sync_offsets(root),
        readme_paths=readmes,
        eval_tool_candidates=sorted(set(eval_candidates)),
        notes=notes,
    )


def print_dataset_summary(summary: DatasetSummary) -> None:
    print("=" * 72)
    print("CityFlowV2 / AI City Challenge Track 1 — dataset inspection")
    print("=" * 72)
    print(f"Root: {summary.root}")
    print(f"Scenarios: {summary.n_scenarios} | Cameras: {summary.n_cameras} | Videos: {summary.n_videos}")
    print(f"GT files: {summary.n_gt_files} | GT boxes: {summary.n_gt_boxes} | GT identities: {summary.n_gt_identities}")
    print(f"Splits: {json.dumps(summary.splits, indent=2)}")
    print(f"Sync offsets loaded: {len(summary.sync_offsets)}")
    if summary.readme_paths:
        print("ReadMe candidates:")
        for p in summary.readme_paths:
            print(f"  - {p}")
    if summary.eval_tool_candidates:
        print("Eval tool candidates:")
        for p in summary.eval_tool_candidates:
            print(f"  - {p}")
    print("\nSequences (first 20):")
    for seq in summary.sequences[:20]:
        print(
            f"  {seq.split}/{seq.scenario_id}/{seq.camera_folder} "
            f"official_cam_id={seq.official_camera_id} "
            f"video={'yes' if seq.video_path else 'no'} "
            f"gt={'yes' if seq.gt_path else 'no'} "
            f"offset={seq.sync_offset_seconds}"
        )
    if len(summary.sequences) > 20:
        print(f"  ... ({len(summary.sequences) - 20} more)")
    print("\nNotes:")
    for n in summary.notes:
        print(f"  - {n}")
    print("=" * 72)


def load_mot_gt(gt_path: str | Path) -> "pd.DataFrame":
    """Load MOTChallenge-style ``gt.txt`` used by CityFlowV2.

    Columns (standard MOT)::

        frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility

    CityFlow uses **global** vehicle IDs across cameras in a scenario.
    Frame indices in MOT files are typically **1-based** (matches official
    submission frame_id convention). Pixel coords are **0-based**.
    """
    import pandas as pd

    path = Path(gt_path)
    cols = [
        "frame_id",
        "vehicle_id",
        "bb_left",
        "bb_top",
        "bb_width",
        "bb_height",
        "conf",
        "class_id",
        "visibility",
    ]
    df = pd.read_csv(path, header=None, names=cols)
    # Some files may omit trailing columns
    if df.shape[1] < 6:
        raise ValueError(f"Unexpected GT format in {path}: expected ≥6 columns")
    df["x1"] = df["bb_left"].astype(float)
    df["y1"] = df["bb_top"].astype(float)
    df["x2"] = df["bb_left"].astype(float) + df["bb_width"].astype(float)
    df["y2"] = df["bb_top"].astype(float) + df["bb_height"].astype(float)
    df["frame_id"] = df["frame_id"].astype(int)
    df["vehicle_id"] = df["vehicle_id"].astype(int)
    return df


def xyxy_to_xywh(x1: float, y1: float, x2: float, y2: float) -> tuple[int, int, int, int]:
    """Convert absolute xyxy (0-based) to official xywh integers."""
    xmin = int(round(x1))
    ymin = int(round(y1))
    width = int(round(x2 - x1))
    height = int(round(y2 - y1))
    return xmin, ymin, max(width, 0), max(height, 0)


def opencv_frame_index_to_official(frame_index_0based: int) -> int:
    """OpenCV / Accident-Intel use 0-based indices; official Track 1 uses 1-based."""
    return int(frame_index_0based) + 1


def official_frame_id_to_opencv(frame_id_1based: int) -> int:
    return int(frame_id_1based) - 1


def export_track1_submission(
    records: Iterable[dict[str, Any]],
    output_path: str | Path,
    *,
    single_camera_only: bool = True,
    xworld: float = -1.0,
    yworld: float = -1.0,
) -> Path:
    """Write Track 1 prediction file.

    Format (space-delimited)::

        camera_id obj_id frame_id xmin ymin width height xworld yworld

    If ``single_camera_only`` is True, object IDs are treated as **local** track
    IDs and a header comment warns that the file is **not** a valid MTMC
    submission (local IDs are not globally consistent across cameras).
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if single_camera_only:
        lines.append(
            "# WARNING: single-camera-only export. obj_id values are LOCAL track IDs "
            "and are NOT globally consistent across cameras. Not a valid complete MTMC submission."
        )
    for row in records:
        cam = int(row["camera_id"])
        obj = int(row["obj_id"])
        frame = int(row["frame_id"])  # must be 1-based official
        xmin = int(row["xmin"])
        ymin = int(row["ymin"])
        width = int(row["width"])
        height = int(row["height"])
        xw = float(row.get("xworld", xworld))
        yw = float(row.get("yworld", yworld))
        lines.append(f"{cam} {obj} {frame} {xmin} {ymin} {width} {height} {xw} {yw}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def predictions_to_track1_records(
    flat_records: list[dict[str, Any]],
    *,
    camera_id: int,
    id_field: str = "track_id",
) -> list[dict[str, Any]]:
    """Convert Accident-Intel flat xyxy rows to Track 1 xywh rows for one camera.

    ``frame_index`` in flat records is 0-based (Accident-Intel / OpenCV);
    exported ``frame_id`` is 1-based (official).
    """
    out: list[dict[str, Any]] = []
    for row in flat_records:
        xmin, ymin, w, h = xyxy_to_xywh(row["x1"], row["y1"], row["x2"], row["y2"])
        out.append(
            {
                "camera_id": camera_id,
                "obj_id": int(row[id_field]),
                "frame_id": opencv_frame_index_to_official(int(row["frame_index"])),
                "xmin": xmin,
                "ymin": ymin,
                "width": w,
                "height": h,
                "xworld": -1.0,
                "yworld": -1.0,
            }
        )
    return out


def filter_sequences(
    sequences: list[CameraSequence],
    *,
    scenarios: list[str] | None = None,
    cameras: list[str] | None = None,
    splits: list[str] | None = None,
    require_video: bool = True,
) -> list[CameraSequence]:
    out = []
    scen = {s.upper() for s in scenarios} if scenarios else None
    cams = {c.lower() for c in cameras} if cameras else None
    spl = {s.lower() for s in splits} if splits else None
    for seq in sequences:
        if scen is not None and seq.scenario_id.upper() not in scen:
            continue
        if cams is not None and seq.camera_folder.lower() not in cams:
            continue
        if spl is not None and seq.split.lower() not in spl:
            continue
        if require_video and not seq.video_path:
            continue
        out.append(seq)
    return out
