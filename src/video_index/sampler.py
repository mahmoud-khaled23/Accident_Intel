"""Shared VLM frame sampler built on the canonical frame index.

Selection is deterministic and provider-independent. Local and hosted VLM
adapters must consume the same ``SampleResult``; they may only adapt encoding
(contact sheets, Qwen video tensors, padding) after selection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Literal, Sequence

from PIL import Image

from .models import CanonicalFrame, FrameIndex, TimestampQuality

SamplingStrategy = Literal["auto", "uniform", "dense", "event_biased"]


class FrameRetrievalError(RuntimeError):
    """Raised when one or more selected frames cannot be decoded."""

    def __init__(self, message: str, *, missing_frame_ids: Sequence[str] | None = None):
        super().__init__(message)
        self.missing_frame_ids = list(missing_frame_ids or [])


@dataclass(frozen=True)
class SamplerConfig:
    """Provider-independent sampling configuration."""

    max_frames: int = 4
    strategy: SamplingStrategy = "auto"
    dense_interval_seconds: float = 0.5
    event_pre_seconds: float = 1.0
    event_post_seconds: float = 1.5
    event_frames_per_window: int = 4
    min_uniform_frames: int = 2
    min_uniform_coverage: float = 0.25
    start_seconds: float | None = None
    """Optional inclusive lower bound on frame timestamps (M1). None = clip start."""
    end_seconds: float | None = None
    """Optional inclusive upper bound on frame timestamps (M1). None = clip end."""

    def __post_init__(self) -> None:
        if self.max_frames < 1:
            raise ValueError("max_frames must be >= 1")
        if self.dense_interval_seconds <= 0:
            raise ValueError("dense_interval_seconds must be > 0")
        if self.event_pre_seconds < 0 or self.event_post_seconds < 0:
            raise ValueError("event window durations must be >= 0")
        if self.event_frames_per_window < 1:
            raise ValueError("event_frames_per_window must be >= 1")
        if self.min_uniform_frames < 0:
            raise ValueError("min_uniform_frames must be >= 0")
        if not 0.0 <= self.min_uniform_coverage <= 1.0:
            raise ValueError("min_uniform_coverage must be in [0, 1]")
        if (
            self.start_seconds is not None
            and self.end_seconds is not None
            and self.end_seconds < self.start_seconds
        ):
            raise ValueError("end_seconds must be >= start_seconds")

    @property
    def has_time_range(self) -> bool:
        return self.start_seconds is not None or self.end_seconds is not None

    def snapshot(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateEvent:
    """Heuristic candidate time window source (not a confirmed collision)."""

    timestamp_seconds: float
    label: str
    frame_index: int | None = None
    vehicle_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SampledFrameRef:
    """One selected canonical frame with sampling provenance."""

    frame_id: str
    frame_index: int
    timestamp_seconds: float | None
    timestamp_ms: int | None
    timestamp_quality: TimestampQuality
    reason: str
    event_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "frame_index": self.frame_index,
            "timestamp_seconds": self.timestamp_seconds,
            "timestamp_ms": self.timestamp_ms,
            "timestamp_quality": self.timestamp_quality.value,
            "reason": self.reason,
            "event_label": self.event_label,
        }


@dataclass
class SampleResult:
    """Deterministic shared sampling output."""

    video_id: str
    video_path: str
    strategy: str
    config: SamplerConfig
    frames: list[SampledFrameRef] = field(default_factory=list)
    candidate_events: list[CandidateEvent] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    @property
    def frame_ids(self) -> list[str]:
        return [frame.frame_id for frame in self.frames]

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "video_path": self.video_path,
            "strategy": self.strategy,
            "config": self.config.snapshot(),
            "frame_ids": self.frame_ids,
            "frames": [frame.to_dict() for frame in self.frames],
            "candidate_events": [
                {
                    "timestamp_seconds": event.timestamp_seconds,
                    "label": event.label,
                    "frame_index": event.frame_index,
                    "vehicle_ids": list(event.vehicle_ids),
                }
                for event in self.candidate_events
            ],
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class MaterializedFrame:
    """Selected frame with decoded RGB image."""

    ref: SampledFrameRef
    image: Image.Image
    canonical: CanonicalFrame


def sample_frame_refs(
    index: FrameIndex,
    config: SamplerConfig,
    *,
    tracking_data: dict | None = None,
    candidate_events: Sequence[CandidateEvent] | None = None,
) -> SampleResult:
    """Select canonical frames according to ``config``.

    Strategies:
      - ``uniform``: evenly spaced across the full timeline
      - ``dense``: fixed interval across the timeline, capped by max_frames
      - ``event_biased``: denser samples around candidate events + uniform fallback
      - ``auto``: event-biased when candidates exist, otherwise uniform
    """
    if len(index) == 0:
        raise ValueError("Cannot sample an empty frame index.")

    events = list(candidate_events) if candidate_events is not None else extract_candidate_events(
        index, tracking_data
    )
    full_index = index
    limitations: list[str] = []
    if config.has_time_range:
        index = _restrict_to_time_range(full_index, config)
        lower = "start" if config.start_seconds is None else f"{config.start_seconds:.3f}s"
        upper = "end" if config.end_seconds is None else f"{config.end_seconds:.3f}s"
        limitations.append(
            f"Sampling restricted to timestamps [{lower}, {upper}] "
            f"({len(index)} of {len(full_index)} frames eligible)."
        )
        in_range = [event for event in events if _event_in_range(event, config)]
        if len(in_range) != len(events):
            limitations.append(
                f"{len(events) - len(in_range)} candidate event(s) outside the time range were ignored."
            )
        events = in_range

    strategy = config.strategy
    if strategy == "auto":
        strategy = "event_biased" if events else "uniform"

    if any(frame.timestamp_seconds is None for frame in index.frames):
        limitations.append(
            "Some frames lack timestamps; sampling falls back to frame_index ordering."
        )
    if strategy in {"event_biased", "auto"} and not events:
        limitations.append(
            "No candidate events available; using uniform sampling with coverage guarantees."
        )
        strategy = "uniform"

    if strategy == "uniform":
        selected = _select_uniform(index, config.max_frames, reason="uniform")
    elif strategy == "dense":
        selected = _select_dense(index, config)
    elif strategy == "event_biased":
        selected = _select_event_biased(index, config, events, limitations)
    else:
        raise ValueError(f"Unknown sampling strategy: {config.strategy}")

    selected = _sorted_unique(selected)
    if len(selected) > config.max_frames:
        selected = selected[: config.max_frames]

    return SampleResult(
        video_id=full_index.video_id,
        video_path=full_index.video_path,
        strategy=strategy,
        config=config,
        frames=selected,
        candidate_events=events,
        limitations=limitations,
    )


def materialize_frames(
    index: FrameIndex,
    sample: SampleResult,
) -> list[MaterializedFrame]:
    """Decode every selected frame. Failures are reported explicitly."""
    if not sample.frames:
        raise FrameRetrievalError("Sampling produced no frames to materialize.")

    wanted = {ref.frame_index: ref for ref in sample.frames}
    decoded: dict[int, Image.Image] = {}
    import cv2

    cap = cv2.VideoCapture(index.video_path)
    try:
        if not cap.isOpened():
            raise FrameRetrievalError(
                f"Could not open video for frame retrieval: {index.video_path}",
                missing_frame_ids=sample.frame_ids,
            )
        current = 0
        max_index = max(wanted)
        while current <= max_index:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if current in wanted:
                decoded[current] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            current += 1
    finally:
        cap.release()

    missing = [ref.frame_id for ref in sample.frames if ref.frame_index not in decoded]
    if missing:
        raise FrameRetrievalError(
            f"Failed to decode {len(missing)} selected frame(s): {', '.join(missing)}",
            missing_frame_ids=missing,
        )

    materialized: list[MaterializedFrame] = []
    for ref in sample.frames:
        canonical = index.by_index(ref.frame_index)
        materialized.append(
            MaterializedFrame(ref=ref, image=decoded[ref.frame_index], canonical=canonical)
        )
    return materialized


def sample_and_materialize(
    index: FrameIndex,
    config: SamplerConfig,
    *,
    tracking_data: dict | None = None,
    candidate_events: Sequence[CandidateEvent] | None = None,
) -> tuple[SampleResult, list[MaterializedFrame]]:
    sample = sample_frame_refs(
        index,
        config,
        tracking_data=tracking_data,
        candidate_events=candidate_events,
    )
    return sample, materialize_frames(index, sample)


def extract_candidate_events(
    index: FrameIndex,
    tracking_data: dict | None,
) -> list[CandidateEvent]:
    """Derive heuristic candidate times from tracking accident candidates.

    These are video-local hypotheses, not confirmed collisions.
    """
    if not tracking_data:
        return []
    events: list[CandidateEvent] = []
    seen: set[tuple[float, str]] = set()

    def add_event(frame_index: int | None, label: str, vehicle_ids: Iterable[str] = ()) -> None:
        if frame_index is None:
            return
        try:
            frame_index = int(frame_index)
        except (TypeError, ValueError):
            return
        if frame_index < 0 or frame_index >= len(index):
            return
        timestamp = _timestamp_for_index(index, frame_index)
        if timestamp is None:
            return
        key = (round(timestamp, 4), label)
        if key in seen:
            return
        seen.add(key)
        events.append(
            CandidateEvent(
                timestamp_seconds=timestamp,
                label=label,
                frame_index=frame_index,
                vehicle_ids=tuple(str(item) for item in vehicle_ids),
            )
        )

    for candidate in tracking_data.get("accident_candidates") or []:
        vehicle_ids = candidate.get("vehicle_ids") or []
        ids_label = "-".join(str(item) for item in vehicle_ids) or "unknown"
        add_event(
            candidate.get("overlap_frame"),
            f"candidate_overlap:{ids_label}",
            vehicle_ids,
        )
        motion = candidate.get("relative_motion") or {}
        add_event(
            motion.get("frame"),
            f"candidate_closing:{ids_label}",
            vehicle_ids,
        )
        deceleration = candidate.get("deceleration") or {}
        if isinstance(deceleration, dict):
            for vehicle_id, payload in deceleration.items():
                if isinstance(payload, dict) and payload.get("detected"):
                    add_event(
                        payload.get("frame"),
                        f"candidate_deceleration:{vehicle_id}",
                        vehicle_ids,
                    )
        for evidence in candidate.get("evidence") or []:
            # Evidence tags alone are not timed; ignore unless already covered.
            _ = evidence

    events.sort(key=lambda item: (item.timestamp_seconds, item.label))
    return events


def sampler_config_from_settings(settings: Any) -> SamplerConfig:
    """Build a ``SamplerConfig`` from API ``Settings``-like objects."""
    return SamplerConfig(
        max_frames=int(getattr(settings, "vlm_n_frames", 4)),
        strategy=getattr(settings, "vlm_sample_strategy", "auto"),
        dense_interval_seconds=float(getattr(settings, "vlm_dense_interval_seconds", 0.5)),
        event_pre_seconds=float(getattr(settings, "vlm_event_pre_seconds", 1.0)),
        event_post_seconds=float(getattr(settings, "vlm_event_post_seconds", 1.5)),
        event_frames_per_window=int(getattr(settings, "vlm_event_frames_per_window", 4)),
        min_uniform_frames=int(getattr(settings, "vlm_min_uniform_frames", 2)),
        min_uniform_coverage=float(getattr(settings, "vlm_min_uniform_coverage", 0.25)),
    )


def _select_uniform(
    index: FrameIndex,
    count: int,
    *,
    reason: str,
    event_label: str | None = None,
) -> list[SampledFrameRef]:
    total = len(index)
    count = min(max(1, count), total)
    if count == 1:
        positions = [0]
    else:
        positions = [round(i * (total - 1) / (count - 1)) for i in range(count)]
    # Deterministic unique while preserving order. Positions address the
    # (possibly time-range restricted) frame list; map them to source indices.
    ordered: list[int] = []
    seen: set[int] = set()
    for position in positions:
        frame_index = index.frames[position].frame_index
        if frame_index not in seen:
            ordered.append(frame_index)
            seen.add(frame_index)
    return [
        _ref_from_index(index, frame_index, reason=reason, event_label=event_label)
        for frame_index in ordered
    ]


def _select_dense(index: FrameIndex, config: SamplerConfig) -> list[SampledFrameRef]:
    # M1: walk the real timestamp timeline [first frame, last frame]. Streams
    # whose PTS starts after 0 (MPEG-TS, trimmed MP4) previously collapsed onto
    # frame 0 because targets started at t=0.
    bounds = _timeline_bounds(index)
    if bounds is None or bounds[1] <= bounds[0]:
        return _select_uniform(index, config.max_frames, reason="dense_fallback_uniform")
    start, end = bounds

    targets = []
    t = start
    while t <= end + 1e-9 and len(targets) < config.max_frames:
        targets.append(t)
        t += config.dense_interval_seconds
    if not targets:
        targets = [start]
    # Always include the end of the clip for coverage.
    if targets[-1] < end:
        if len(targets) < config.max_frames:
            targets.append(end)
        else:
            targets[-1] = end
    selected = [_ref_from_index(index, _nearest_index(index, stamp), reason="dense") for stamp in targets]
    return _sorted_unique(selected)[: config.max_frames]


def _select_event_biased(
    index: FrameIndex,
    config: SamplerConfig,
    events: Sequence[CandidateEvent],
    limitations: list[str],
) -> list[SampledFrameRef]:
    max_frames = config.max_frames
    uniform_budget = _uniform_budget(config, max_frames)
    uniform_refs = _select_uniform(
        index,
        uniform_budget,
        reason="uniform_fallback",
    )

    event_budget = max(0, max_frames - len(uniform_refs))
    event_refs: list[SampledFrameRef] = []
    if event_budget > 0 and events:
        per_event = max(1, min(config.event_frames_per_window, event_budget))
        # Round-robin across events for determinism and fairness.
        pools = [
            _window_indices(index, event.timestamp_seconds, config.event_pre_seconds, config.event_post_seconds, per_event)
            for event in events
        ]
        picked: list[tuple[int, CandidateEvent]] = []
        cursor = 0
        while len(picked) < event_budget and any(pools):
            event = events[cursor % len(events)]
            pool = pools[cursor % len(events)]
            if pool:
                frame_index = pool.pop(0)
                picked.append((frame_index, event))
            cursor += 1
            if cursor > len(events) * (per_event + 2):
                break
        for frame_index, event in picked:
            event_refs.append(
                _ref_from_index(
                    index,
                    frame_index,
                    reason="event_window",
                    event_label=event.label,
                )
            )
        limitations.append(
            "Event windows are derived from tracking heuristics and are not confirmed collisions."
        )
    elif event_budget > 0:
        # Still fill remaining slots uniformly for coverage.
        extra = _select_uniform(index, max_frames, reason="uniform")
        event_refs.extend(extra)

    merged = _sorted_unique([*uniform_refs, *event_refs])
    if len(merged) < min(max_frames, len(index)):
        # Guarantee broader coverage if event windows collapsed onto few frames.
        filler = _select_uniform(index, max_frames, reason="uniform_fallback")
        merged = _sorted_unique([*merged, *filler])
    return merged[:max_frames]


def _uniform_budget(config: SamplerConfig, max_frames: int) -> int:
    coverage = int(round(max_frames * config.min_uniform_coverage))
    budget = max(config.min_uniform_frames, coverage)
    if max_frames == 1:
        return 1
    return min(max_frames, max(1, budget))


def _window_indices(
    index: FrameIndex,
    center_seconds: float,
    pre_seconds: float,
    post_seconds: float,
    count: int,
) -> list[int]:
    start = center_seconds - pre_seconds
    end = center_seconds + post_seconds
    if end < start:
        start, end = end, start
    if count <= 1:
        return [_nearest_index(index, center_seconds)]
    stamps = [start + (end - start) * i / (count - 1) for i in range(count)]
    indices = [_nearest_index(index, stamp) for stamp in stamps]
    # Deterministic unique preserving order.
    ordered: list[int] = []
    seen: set[int] = set()
    for item in indices:
        if item not in seen:
            ordered.append(item)
            seen.add(item)
    return ordered


def _nearest_index(index: FrameIndex, timestamp_seconds: float) -> int:
    best_index = 0
    best_delta = None
    for frame in index.frames:
        ts = frame.timestamp_seconds
        if ts is None:
            # Fall back to normalized index position using fps estimate.
            if index.fps and index.fps > 0:
                ts = frame.frame_index / index.fps
            else:
                ts = float(frame.frame_index)
        delta = abs(ts - timestamp_seconds)
        if best_delta is None or delta < best_delta:
            best_delta = delta
            best_index = frame.frame_index
    return best_index


def _timestamp_for_index(index: FrameIndex, frame_index: int) -> float | None:
    try:
        frame = index.by_index(frame_index)
    except IndexError:
        return None
    if frame.timestamp_seconds is not None:
        return frame.timestamp_seconds
    if index.fps and index.fps > 0:
        return frame_index / index.fps
    return None


def _frame_time(index: FrameIndex, frame: CanonicalFrame) -> float | None:
    if frame.timestamp_seconds is not None:
        return frame.timestamp_seconds
    if index.fps and index.fps > 0:
        return frame.frame_index / index.fps
    return None


def _timeline_bounds(index: FrameIndex) -> tuple[float, float] | None:
    """``(first, last)`` frame time on the video's own timeline, or None."""
    if not index.frames:
        return None
    first = _frame_time(index, index.frames[0])
    last = _frame_time(index, index.frames[-1])
    if first is None or last is None:
        return None
    return first, last


def _restrict_to_time_range(index: FrameIndex, config: SamplerConfig) -> FrameIndex:
    """Return a view of ``index`` limited to frames inside the configured range.

    Timestamps use the video's own timeline (the same values as
    ``CanonicalFrame.timestamp_seconds``; not shifted to 0).

    Raises:
        ValueError: If any frame lacks a timestamp, or no frame is in range.
    """
    if any(frame.timestamp_seconds is None for frame in index.frames):
        raise ValueError(
            "Time-range sampling requires timestamps for every frame; "
            "this video has frames with unavailable timestamps."
        )
    lower = config.start_seconds
    upper = config.end_seconds
    selected = [
        frame
        for frame in index.frames
        if (lower is None or frame.timestamp_seconds >= lower - 1e-9)
        and (upper is None or frame.timestamp_seconds <= upper + 1e-9)
    ]
    if not selected:
        raise ValueError(
            f"No frames fall inside the requested time range "
            f"[{lower}, {upper}] seconds."
        )
    return FrameIndex(
        video_id=index.video_id,
        video_path=index.video_path,
        frames=selected,
        fps=index.fps,
        fps_is_reliable=index.fps_is_reliable,
        timing_mode=index.timing_mode,
        duration_seconds=index.duration_seconds,
        rotation_degrees=index.rotation_degrees,
        width=index.width,
        height=index.height,
        display_width=index.display_width,
        display_height=index.display_height,
        codec_name=index.codec_name,
        probe_backend=index.probe_backend,
        limitations=list(index.limitations),
    )


def _event_in_range(event: CandidateEvent, config: SamplerConfig) -> bool:
    if config.start_seconds is not None and event.timestamp_seconds < config.start_seconds:
        return False
    if config.end_seconds is not None and event.timestamp_seconds > config.end_seconds:
        return False
    return True


def _ref_from_index(
    index: FrameIndex,
    frame_index: int,
    *,
    reason: str,
    event_label: str | None = None,
) -> SampledFrameRef:
    frame = index.by_index(frame_index)
    return SampledFrameRef(
        frame_id=frame.frame_id,
        frame_index=frame.frame_index,
        timestamp_seconds=frame.timestamp_seconds,
        timestamp_ms=frame.timestamp_ms,
        timestamp_quality=frame.timestamp_quality,
        reason=reason,
        event_label=event_label,
    )


def _sorted_unique(refs: Sequence[SampledFrameRef]) -> list[SampledFrameRef]:
    best: dict[int, SampledFrameRef] = {}
    priority = {
        "event_window": 0,
        "dense": 1,
        "uniform": 2,
        "uniform_fallback": 3,
        "dense_fallback_uniform": 4,
    }
    for ref in refs:
        existing = best.get(ref.frame_index)
        if existing is None:
            best[ref.frame_index] = ref
            continue
        if priority.get(ref.reason, 99) < priority.get(existing.reason, 99):
            best[ref.frame_index] = ref
    return [best[key] for key in sorted(best)]
