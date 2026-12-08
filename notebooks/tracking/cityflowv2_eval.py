"""Evaluation helpers for CityFlowV2 single-camera MOT experiments.

MTMC / official IDF1 ranking requires the challenge evaluation tool shipped
with the dataset (or an equivalent official evaluator) and **global**
identities. Accident-Intel currently provides only single-camera local track
IDs, so this module:

* Can compute **single-camera** CLEAR/IDF metrics with ``motmetrics`` when GT
  exists for that camera (optional dependency).
* Never invents global IDs or official MTMC leaderboard scores.
* Documents when metrics must be ``N/A``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _iou_matrix(gt_xyxy: np.ndarray, hyp_xyxy: np.ndarray) -> np.ndarray:
    """Pairwise IoU between Nx4 and Mx4 xyxy arrays."""
    if len(gt_xyxy) == 0 or len(hyp_xyxy) == 0:
        return np.zeros((len(gt_xyxy), len(hyp_xyxy)), dtype=np.float64)
    gt = gt_xyxy.astype(np.float64)
    hyp = hyp_xyxy.astype(np.float64)
    ious = np.zeros((len(gt), len(hyp)), dtype=np.float64)
    for i, g in enumerate(gt):
        gx1, gy1, gx2, gy2 = g
        garea = max(gx2 - gx1, 0) * max(gy2 - gy1, 0)
        for j, h in enumerate(hyp):
            hx1, hy1, hx2, hy2 = h
            ix1, iy1 = max(gx1, hx1), max(gy1, hy1)
            ix2, iy2 = min(gx2, hx2), min(gy2, hy2)
            iw, ih = max(ix2 - ix1, 0), max(iy2 - iy1, 0)
            inter = iw * ih
            harea = max(hx2 - hx1, 0) * max(hy2 - hy1, 0)
            union = garea + harea - inter
            ious[i, j] = (inter / union) if union > 0 else 0.0
    return ious


def evaluate_single_camera_mot(
    gt_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate one camera with motmetrics if installed.

    ``gt_rows`` must include ``frame_id`` (1-based official), ``vehicle_id``,
    and ``x1,y1,x2,y2``.
    ``pred_rows`` must include ``frame_index`` (0-based) or ``frame_id`` (1-based),
    ``track_id``, and ``x1,y1,x2,y2``.

    Returns metric dict; values are ``N/A`` with an explanation if motmetrics
    is unavailable or inputs are empty. This is **single-camera MOT**, not
    official MTMC Track 1 ranking.
    """
    result: dict[str, Any] = {
        "level": "single_camera_mot",
        "official_mtmc": False,
        "IDF1": "N/A",
        "IDP": "N/A",
        "IDR": "N/A",
        "MOTA": "N/A",
        "MOTP": "N/A",
        "MT": "N/A",
        "ML": "N/A",
        "IDs": "N/A",
        "FP": "N/A",
        "FN": "N/A",
        "Precision": "N/A",
        "Recall": "N/A",
        "notes": [],
    }

    if not gt_rows:
        result["notes"].append("No GT rows for this camera; metrics unavailable.")
        return result
    if not pred_rows:
        result["notes"].append("No predictions for this camera; metrics unavailable.")
        return result

    try:
        import motmetrics as mm
    except Exception as exc:
        result["notes"].append(
            f"motmetrics not installed ({exc}). Install optionally for single-camera "
            "CLEAR/IDF metrics. Official MTMC ranking still requires the dataset eval tool."
        )
        return result

    result["notes"].append(
        "Computed with motmetrics for single-camera MOT. "
        "CityFlow GT only labels vehicles seen in ≥2 cameras; treat FP carefully. "
        "This is NOT the official Track 1 MTMC leaderboard evaluation."
    )

    acc = mm.MOTAccumulator(auto_id=True)

    def pred_frame_id(row: dict[str, Any]) -> int:
        if "frame_id" in row and row["frame_id"] is not None:
            return int(row["frame_id"])
        return int(row["frame_index"]) + 1

    frames = sorted(
        set(int(r["frame_id"]) for r in gt_rows)
        | set(pred_frame_id(r) for r in pred_rows)
    )

    for frame in frames:
        gt_f = [r for r in gt_rows if int(r["frame_id"]) == frame]
        pr_f = [r for r in pred_rows if pred_frame_id(r) == frame]
        gt_ids = [int(r["vehicle_id"]) for r in gt_f]
        pr_ids = [int(r["track_id"]) for r in pr_f]
        gt_xyxy = np.array([[r["x1"], r["y1"], r["x2"], r["y2"]] for r in gt_f], dtype=np.float64) if gt_f else np.zeros((0, 4))
        pr_xyxy = np.array([[r["x1"], r["y1"], r["x2"], r["y2"]] for r in pr_f], dtype=np.float64) if pr_f else np.zeros((0, 4))
        dists = 1.0 - _iou_matrix(gt_xyxy, pr_xyxy)
        dists[dists > (1.0 - iou_threshold)] = np.nan  # motmetrics uses nan for non-matches
        # Convert IoU distance: use 1-IoU; nan where IoU < thresh
        iou = _iou_matrix(gt_xyxy, pr_xyxy)
        dist = np.full_like(iou, np.nan, dtype=np.float64)
        mask = iou >= iou_threshold
        dist[mask] = 1.0 - iou[mask]
        acc.update(gt_ids, pr_ids, dist)

    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=["idf1", "idp", "idr", "mota", "motp", "mostly_tracked", "mostly_lost", "num_switches", "num_false_positives", "num_misses", "precision", "recall"],
        name="cam",
    )
    row = summary.loc["cam"]

    def _num(key: str, out_key: str) -> None:
        val = row.get(key)
        try:
            result[out_key] = float(val) if val == val else "N/A"  # NaN check
        except Exception:
            result[out_key] = "N/A"

    _num("idf1", "IDF1")
    _num("idp", "IDP")
    _num("idr", "IDR")
    _num("mota", "MOTA")
    _num("motp", "MOTP")
    _num("mostly_tracked", "MT")
    _num("mostly_lost", "ML")
    _num("num_switches", "IDs")
    _num("num_false_positives", "FP")
    _num("num_misses", "FN")
    _num("precision", "Precision")
    _num("recall", "Recall")
    return result


def mtmc_metrics_placeholder(*, reason: str) -> dict[str, Any]:
    return {
        "level": "multi_camera_mtmc",
        "official_mtmc": False,
        "IDF1": "N/A",
        "IDP": "N/A",
        "IDR": "N/A",
        "MOTA": "N/A",
        "MOTP": "N/A",
        "IDs": "N/A",
        "notes": [reason],
    }


def try_run_official_eval(eval_script: str | Path, pred_file: str | Path, gt_dir: str | Path) -> dict[str, Any]:
    """Attempt to invoke a dataset-provided eval script if present.

    Does not guess CLI flags. Returns a status dict for the notebook to display.
    """
    script = Path(eval_script)
    return {
        "ran": False,
        "script": str(script),
        "exists": script.is_file(),
        "message": (
            "Official eval scripts vary by CityFlow package release. "
            "Inspect the dataset ReadMe / eval.py for the required CLI, then run it "
            "manually with your track1.txt and GT paths. This helper will not invent scores."
        ),
        "pred_file": str(pred_file),
        "gt_dir": str(gt_dir),
    }
