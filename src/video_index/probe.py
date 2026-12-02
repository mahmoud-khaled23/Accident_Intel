"""FFprobe-based container and frame timing extraction.

Uses the system ``ffprobe`` binary when available. Callers must tolerate
fallback when ffprobe is missing or a codec cannot be probed.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

logger = logging.getLogger(__name__)

FFPROBE_TIMEOUT_SECONDS = 120


@dataclass
class StreamProbe:
    width: int = 0
    height: int = 0
    codec_name: str | None = None
    avg_frame_rate: float | None = None
    r_frame_rate: float | None = None
    nb_frames: int | None = None
    duration_seconds: float | None = None
    rotation_degrees: int = 0
    time_base: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameProbe:
    pts_seconds: float | None = None
    best_effort_seconds: float | None = None
    width: int | None = None
    height: int | None = None


@dataclass
class ProbeResult:
    stream: StreamProbe
    frames: list[FrameProbe]
    format_duration_seconds: float | None = None
    backend: str = "ffprobe"


def ffprobe_available(ffprobe_bin: str | None = None) -> bool:
    return shutil.which(ffprobe_bin or "ffprobe") is not None


def _run_ffprobe(args: list[str], *, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    binary = shutil.which(ffprobe_bin) or ffprobe_bin
    command = [binary, "-v", "error", "-print_format", "json", *args]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=FFPROBE_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe is not installed or not on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("ffprobe timed out while reading video metadata.") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"ffprobe failed ({completed.returncode}): {detail or 'unknown error'}")
    try:
        return json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError("ffprobe returned invalid JSON.") from exc


def _parse_rate(value: Any) -> float | None:
    if value is None or value == "" or value == "0/0":
        return None
    try:
        rate = float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(rate) or rate <= 0:
        return None
    return rate


def _parse_rotation(stream: dict[str, Any]) -> int:
    tags = stream.get("tags") or {}
    rotate_tag = tags.get("rotate")
    if rotate_tag is not None and str(rotate_tag).strip() != "":
        try:
            return int(round(float(rotate_tag))) % 360
        except ValueError:
            pass
    for side in stream.get("side_data_list") or []:
        if "rotation" in side and side.get("rotation") is not None:
            try:
                # FFmpeg displaymatrix rotation is clockwise negative in some
                # versions; store the reported value normalized to [0, 359].
                return int(round(float(side["rotation"]))) % 360
            except (TypeError, ValueError):
                continue
    return 0


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def probe_video(path: str, *, ffprobe_bin: str = "ffprobe") -> ProbeResult:
    """Probe stream metadata and per-frame presentation timestamps."""
    stream_payload = _run_ffprobe(
        [
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=index,codec_name,width,height,avg_frame_rate,r_frame_rate,"
            "nb_frames,duration,time_base:stream_tags=rotate:stream_side_data",
            "-show_entries",
            "format=duration",
            "-i",
            path,
        ],
        ffprobe_bin=ffprobe_bin,
    )
    streams = stream_payload.get("streams") or []
    if not streams:
        raise RuntimeError("ffprobe found no video stream.")
    stream = streams[0]
    stream_info = StreamProbe(
        width=int(stream.get("width") or 0),
        height=int(stream.get("height") or 0),
        codec_name=stream.get("codec_name"),
        avg_frame_rate=_parse_rate(stream.get("avg_frame_rate")),
        r_frame_rate=_parse_rate(stream.get("r_frame_rate")),
        nb_frames=int(stream["nb_frames"]) if str(stream.get("nb_frames") or "").isdigit() else None,
        duration_seconds=_optional_float(stream.get("duration")),
        rotation_degrees=_parse_rotation(stream),
        time_base=stream.get("time_base"),
        raw=stream,
    )
    format_duration = _optional_float((stream_payload.get("format") or {}).get("duration"))

    frames_payload = _run_ffprobe(
        [
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=pts_time,best_effort_timestamp_time,pkt_pts_time,width,height",
            "-i",
            path,
        ],
        ffprobe_bin=ffprobe_bin,
    )
    frames: list[FrameProbe] = []
    for item in frames_payload.get("frames") or []:
        pts = _optional_float(item.get("pts_time"))
        if pts is None:
            pts = _optional_float(item.get("pkt_pts_time"))
        frames.append(
            FrameProbe(
                pts_seconds=pts,
                best_effort_seconds=_optional_float(item.get("best_effort_timestamp_time")),
                width=int(item["width"]) if item.get("width") not in (None, "") else None,
                height=int(item["height"]) if item.get("height") not in (None, "") else None,
            )
        )
    return ProbeResult(
        stream=stream_info,
        frames=frames,
        format_duration_seconds=format_duration,
        backend="ffprobe",
    )
