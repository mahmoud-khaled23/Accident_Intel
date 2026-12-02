"""Canonical frame and video timing data structures.

These types are the shared contract for Phase 1A timestamp handling.
Downstream stages should prefer ``frame_id`` + ``timestamp_quality`` over
assuming ``frame_index / fps`` is exact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterator


class TimestampQuality(str, Enum):
    """How trustworthy a frame timestamp is.

    ``exact``
        Container/decoder provided a presentation timestamp (PTS).
    ``best_effort``
        Decoder supplied only a best-effort timestamp (no authoritative PTS).
    ``estimated``
        Timestamp was derived (typically ``frame_index / fps`` or similar).
    ``unavailable``
        No usable timestamp could be recovered; time fields are null.
    """

    EXACT = "exact"
    BEST_EFFORT = "best_effort"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"


class TimingMode(str, Enum):
    """High-level characterization of the video timeline."""

    CONSTANT_FPS = "constant_fps"
    VARIABLE_FPS = "variable_fps"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class FrameSource:
    """How to locate the underlying media for a frame."""

    video_path: str
    stream_index: int = 0
    retrieval: str = "sequential_index"
    """Retrieval strategy hint: ``sequential_index`` or ``pts_seek``."""


@dataclass(frozen=True)
class CanonicalFrame:
    """One indexed video frame with the best available timing metadata."""

    frame_id: str
    video_id: str
    frame_index: int
    pts_seconds: float | None
    timestamp_ms: int | None
    width: int
    height: int
    source: FrameSource
    timestamp_quality: TimestampQuality
    rotation_degrees: int = 0
    display_width: int | None = None
    display_height: int | None = None

    @property
    def timestamp_seconds(self) -> float | None:
        if self.pts_seconds is not None:
            return self.pts_seconds
        if self.timestamp_ms is not None:
            return self.timestamp_ms / 1000.0
        return None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["timestamp_quality"] = self.timestamp_quality.value
        payload["timestamp_seconds"] = self.timestamp_seconds
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CanonicalFrame:
        source_data = data.get("source") or {}
        source = FrameSource(
            video_path=str(source_data.get("video_path", "")),
            stream_index=int(source_data.get("stream_index", 0)),
            retrieval=str(source_data.get("retrieval", "sequential_index")),
        )
        quality = data.get("timestamp_quality", TimestampQuality.ESTIMATED.value)
        if isinstance(quality, TimestampQuality):
            quality_enum = quality
        else:
            quality_enum = TimestampQuality(str(quality))
        return cls(
            frame_id=str(data["frame_id"]),
            video_id=str(data["video_id"]),
            frame_index=int(data["frame_index"]),
            pts_seconds=_optional_float(data.get("pts_seconds")),
            timestamp_ms=_optional_int(data.get("timestamp_ms")),
            width=int(data["width"]),
            height=int(data["height"]),
            source=source,
            timestamp_quality=quality_enum,
            rotation_degrees=int(data.get("rotation_degrees") or 0),
            display_width=_optional_int(data.get("display_width")),
            display_height=_optional_int(data.get("display_height")),
        )


@dataclass
class FrameIndex:
    """Ordered canonical frames for one video, plus container-level timing."""

    video_id: str
    video_path: str
    frames: list[CanonicalFrame] = field(default_factory=list)
    fps: float | None = None
    fps_is_reliable: bool = False
    timing_mode: TimingMode = TimingMode.UNKNOWN
    duration_seconds: float | None = None
    rotation_degrees: int = 0
    width: int = 0
    height: int = 0
    display_width: int | None = None
    display_height: int | None = None
    codec_name: str | None = None
    probe_backend: str = "unknown"
    limitations: list[str] = field(default_factory=list)
    # --- M1 additive metadata (optional; absent in pre-M1 frame_index.json) ---
    pixel_format: str | None = None
    container_format: str | None = None
    start_time_seconds: float | None = None
    """Stream start time as reported by the container (not forced to 0)."""
    container_frame_count: int | None = None
    """Frame count declared in container headers (``nb_frames``); may differ from decoded."""
    stream_index: int | None = None
    streams: list[dict[str, Any]] = field(default_factory=list)
    timestamps_monotonic: bool | None = None
    """False when indexed timestamps repeat or go backwards; None if not checkable."""
    decode_warnings: list[str] = field(default_factory=list)
    source_file_size_bytes: int | None = None

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self) -> Iterator[CanonicalFrame]:
        return iter(self.frames)

    def get(self, frame_id: str) -> CanonicalFrame:
        for frame in self.frames:
            if frame.frame_id == frame_id:
                return frame
        raise KeyError(f"Unknown frame_id: {frame_id}")

    def by_index(self, frame_index: int) -> CanonicalFrame:
        if frame_index < 0:
            raise IndexError(f"frame_index out of range: {frame_index}")
        if frame_index < len(self.frames):
            frame = self.frames[frame_index]
            if frame.frame_index == frame_index:
                return frame
        # The list may be filtered (e.g. a time-range view) or reordered:
        # fall back to an exact source-index match.
        for candidate in self.frames:
            if candidate.frame_index == frame_index:
                return candidate
        raise IndexError(f"frame_index out of range: {frame_index}")

    def timestamp_seconds_for_index(self, frame_index: int) -> float | None:
        return self.by_index(frame_index).timestamp_seconds

    def frame_id_for_index(self, frame_index: int) -> str:
        return self.by_index(frame_index).frame_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "video_path": self.video_path,
            "fps": self.fps,
            "fps_is_reliable": self.fps_is_reliable,
            "timing_mode": self.timing_mode.value,
            "duration_seconds": self.duration_seconds,
            "rotation_degrees": self.rotation_degrees,
            "width": self.width,
            "height": self.height,
            "display_width": self.display_width,
            "display_height": self.display_height,
            "codec_name": self.codec_name,
            "probe_backend": self.probe_backend,
            "limitations": list(self.limitations),
            "pixel_format": self.pixel_format,
            "container_format": self.container_format,
            "start_time_seconds": self.start_time_seconds,
            "container_frame_count": self.container_frame_count,
            "stream_index": self.stream_index,
            "streams": [dict(item) for item in self.streams],
            "timestamps_monotonic": self.timestamps_monotonic,
            "decode_warnings": list(self.decode_warnings),
            "source_file_size_bytes": self.source_file_size_bytes,
            "frame_count": len(self.frames),
            "frames": [frame.to_dict() for frame in self.frames],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrameIndex:
        timing = data.get("timing_mode", TimingMode.UNKNOWN.value)
        timing_enum = timing if isinstance(timing, TimingMode) else TimingMode(str(timing))
        frames = [CanonicalFrame.from_dict(item) for item in data.get("frames") or []]
        return cls(
            video_id=str(data["video_id"]),
            video_path=str(data["video_path"]),
            frames=frames,
            fps=_optional_float(data.get("fps")),
            fps_is_reliable=bool(data.get("fps_is_reliable", False)),
            timing_mode=timing_enum,
            duration_seconds=_optional_float(data.get("duration_seconds")),
            rotation_degrees=int(data.get("rotation_degrees") or 0),
            width=int(data.get("width") or 0),
            height=int(data.get("height") or 0),
            display_width=_optional_int(data.get("display_width")),
            display_height=_optional_int(data.get("display_height")),
            codec_name=data.get("codec_name"),
            probe_backend=str(data.get("probe_backend") or "unknown"),
            limitations=list(data.get("limitations") or []),
            pixel_format=data.get("pixel_format"),
            container_format=data.get("container_format"),
            start_time_seconds=_optional_float(data.get("start_time_seconds")),
            container_frame_count=_optional_int(data.get("container_frame_count")),
            stream_index=_optional_int(data.get("stream_index")),
            streams=[dict(item) for item in data.get("streams") or []],
            timestamps_monotonic=_optional_bool(data.get("timestamps_monotonic")),
            decode_warnings=list(data.get("decode_warnings") or []),
            source_file_size_bytes=_optional_int(data.get("source_file_size_bytes")),
        )

    def legacy_metadata(self) -> dict[str, Any]:
        """Backward-compatible inspect/upload metadata plus timing fields.

        Existing consumers rely on ``fps``, ``frame_count``, ``width``,
        ``height``, and ``duration_seconds``. New fields are additive.

        Raises:
            ValueError: If dimensions/frames are invalid, or no positive FPS
                can be provided for legacy consumers that still require it.
        """
        if self.width <= 0 or self.height <= 0 or len(self.frames) <= 0:
            raise ValueError("Video has invalid frame rate, duration, or dimensions.")
        fps = self.fps
        if fps is None or not (fps > 0):
            raise ValueError("Video has invalid frame rate, duration, or dimensions.")
        duration = self.duration_seconds
        if duration is None or not (duration > 0):
            duration = len(self.frames) / fps
        display_width, display_height = self._display_size()
        return {
            "fps": float(fps),
            "frame_count": len(self.frames),
            "width": int(self.width),
            "height": int(self.height),
            "duration_seconds": float(duration),
            "timing_mode": self.timing_mode.value,
            "fps_is_reliable": self.fps_is_reliable,
            "rotation_degrees": int(self.rotation_degrees),
            "display_width": self.display_width if self.display_width is not None else display_width,
            "display_height": self.display_height if self.display_height is not None else display_height,
            "probe_backend": self.probe_backend,
            "timestamp_quality_summary": self.timestamp_quality_summary(),
            "limitations": list(self.limitations),
            # M1 additive fields.
            "codec_name": self.codec_name,
            "pixel_format": self.pixel_format,
            "container_format": self.container_format,
            "start_time_seconds": self.start_time_seconds,
            "container_frame_count": self.container_frame_count,
            "timestamps_monotonic": self.timestamps_monotonic,
            "decode_warning_count": len(self.decode_warnings),
            "streams": [dict(item) for item in self.streams],
            "frame_index_path": None,
        }

    def timestamp_quality_summary(self) -> dict[str, int]:
        summary = {quality.value: 0 for quality in TimestampQuality}
        for frame in self.frames:
            summary[frame.timestamp_quality.value] += 1
        return summary

    def _display_size(self) -> tuple[int, int]:
        if abs(self.rotation_degrees) % 180 == 90:
            return self.height, self.width
        return self.width, self.height


def make_frame_id(video_id: str, frame_index: int) -> str:
    """Stable frame identifier: ``{video_id}:{frame_index:08d}``."""
    return f"{video_id}:{frame_index:08d}"


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    if number != number:  # NaN
        return None
    return number


def _optional_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    return bool(value)


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)
