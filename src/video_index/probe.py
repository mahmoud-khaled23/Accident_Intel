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
MAX_DECODE_WARNINGS = 20
"""Cap on decoder/demuxer warning lines retained per probe (avoids huge logs)."""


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
    # M1 additive fields (all optional; None means "not reported").
    stream_index: int | None = None
    pix_fmt: str | None = None
    start_time_seconds: float | None = None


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
    # M1 additive fields.
    container_format: str | None = None
    streams: list[dict[str, Any]] = field(default_factory=list)
    """Summary of every stream in the container: index, codec_type, codec_name."""
    decode_warnings: list[str] = field(default_factory=list)
    """Decoder/demuxer messages emitted while reading frames (e.g. partial file)."""


class NoVideoStreamError(RuntimeError):
    """Raised when the container has no decodable (non cover-art) video stream."""

    def __init__(self, message: str, *, streams: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.streams = list(streams or [])


def ffprobe_available(ffprobe_bin: str | None = None) -> bool:
    return shutil.which(ffprobe_bin or "ffprobe") is not None


def _run_ffprobe(args: list[str], *, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    payload, _ = _run_ffprobe_with_stderr(args, ffprobe_bin=ffprobe_bin)
    return payload


def _run_ffprobe_with_stderr(
    args: list[str], *, ffprobe_bin: str = "ffprobe"
) -> tuple[dict[str, Any], str]:
    """Run ffprobe and return ``(json_payload, stderr_text)``.

    ffprobe exits 0 for many damaged files while still printing decoder
    errors (``partial file``, ``Error at MB``). Callers that care about input
    integrity should inspect ``stderr_text`` instead of discarding it.
    """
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
        return json.loads(completed.stdout or "{}"), completed.stderr or ""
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


def _summarize_streams(streams: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    for stream in streams:
        disposition = stream.get("disposition") or {}
        summary.append(
            {
                "index": stream.get("index"),
                "codec_type": stream.get("codec_type"),
                "codec_name": stream.get("codec_name"),
                "attached_pic": bool(disposition.get("attached_pic")),
            }
        )
    return summary


def _select_video_stream(streams: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the first real video stream, skipping embedded cover art."""
    for stream in streams:
        if stream.get("codec_type") != "video":
            continue
        if (stream.get("disposition") or {}).get("attached_pic"):
            continue
        return stream
    return None


def _decode_warning_lines(stderr: str) -> list[str]:
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    if len(lines) > MAX_DECODE_WARNINGS:
        omitted = len(lines) - MAX_DECODE_WARNINGS
        lines = [*lines[:MAX_DECODE_WARNINGS], f"... {omitted} more decoder message(s) omitted"]
    return lines


def probe_video(path: str, *, ffprobe_bin: str = "ffprobe") -> ProbeResult:
    """Probe stream metadata and per-frame presentation timestamps.

    The first non-cover-art video stream is used. Frame timestamps are read
    with ``-show_frames`` (which decodes every frame), and any decoder/demuxer
    messages are retained in :attr:`ProbeResult.decode_warnings`.

    Raises:
        NoVideoStreamError: The container has no usable video stream.
        RuntimeError: ffprobe is missing, timed out, or failed.
    """
    stream_payload = _run_ffprobe(
        [
            "-show_entries",
            "stream=index,codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,"
            "r_frame_rate,nb_frames,duration,start_time,time_base"
            ":stream_tags=rotate:stream_side_data:stream_disposition=attached_pic",
            "-show_entries",
            "format=duration,format_name",
            "-i",
            path,
        ],
        ffprobe_bin=ffprobe_bin,
    )
    all_streams = stream_payload.get("streams") or []
    summary = _summarize_streams(all_streams)
    stream = _select_video_stream(all_streams)
    if stream is None:
        found = ", ".join(str(item.get("codec_type") or "unknown") for item in summary) or "none"
        raise NoVideoStreamError(
            f"The file contains no video stream (streams found: {found}).",
            streams=summary,
        )
    stream_index = stream.get("index")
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
        stream_index=int(stream_index) if stream_index is not None else None,
        pix_fmt=stream.get("pix_fmt") or None,
        start_time_seconds=_optional_float(stream.get("start_time")),
    )
    format_info = stream_payload.get("format") or {}
    format_duration = _optional_float(format_info.get("duration"))

    selector = str(stream_index) if stream_index is not None else "v:0"
    frames_payload, frames_stderr = _run_ffprobe_with_stderr(
        [
            "-select_streams",
            selector,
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
        container_format=format_info.get("format_name") or None,
        streams=summary,
        decode_warnings=_decode_warning_lines(frames_stderr),
    )
