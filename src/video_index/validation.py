"""Video input validation on top of the canonical frame index (M1.4).

Validation runs *after* :func:`~src.video_index.builder.build_frame_index` so
it judges what was actually decoded, not only what container headers claim.

Outcomes are split into:

``errors``
    The input must be rejected; continuing would produce misleading
    metadata or frame references (e.g. a truncated upload).
``warnings``
    The input is usable, but downstream stages and reviewers should know
    about a caveat (e.g. very short clip, decoder warnings, VFR timing).

:class:`VideoValidationError` subclasses :class:`ValueError` so the existing
API upload path (which maps ``ValueError`` to HTTP 400 and cleans up storage)
handles it without any router changes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .models import FrameIndex, TimestampQuality, TimingMode


@dataclass(frozen=True)
class VideoValidationPolicy:
    """Thresholds for accepting an uploaded video.

    Hard limits (``min_*`` / ``*_fps_hard``) reject the input. ``warn_*``
    thresholds only add warnings.
    """

    min_frames: int = 1
    min_width: int = 32
    min_height: int = 32
    min_fps_hard: float = 0.1
    max_fps_hard: float = 1000.0
    max_missing_frame_ratio: float = 0.05
    """Reject when decoded frames fall short of the container's declared count by more than this."""
    max_missing_frames_tolerated: int = 1
    """Shortfalls of this many frames or fewer are always tolerated (edit-list rounding)."""
    warn_min_duration_seconds: float = 1.0
    warn_min_width: int = 320
    warn_min_height: int = 180
    warn_min_fps: float = 5.0
    warn_max_fps: float = 240.0

    def __post_init__(self) -> None:
        if self.min_frames < 1:
            raise ValueError("min_frames must be >= 1")
        if self.min_width < 1 or self.min_height < 1:
            raise ValueError("min_width/min_height must be >= 1")
        if not 0 < self.min_fps_hard < self.max_fps_hard:
            raise ValueError("require 0 < min_fps_hard < max_fps_hard")
        if not 0.0 <= self.max_missing_frame_ratio < 1.0:
            raise ValueError("max_missing_frame_ratio must be in [0, 1)")
        if self.max_missing_frames_tolerated < 0:
            raise ValueError("max_missing_frames_tolerated must be >= 0")


@dataclass(frozen=True)
class ValidationIssue:
    """One validation finding with a stable machine-readable ``code``."""

    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VideoValidationReport:
    """Result of validating one :class:`FrameIndex`."""

    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "errors": [issue.to_dict() for issue in self.errors],
            "warnings": [issue.to_dict() for issue in self.warnings],
        }

    def raise_for_errors(self) -> None:
        if self.errors:
            raise VideoValidationError(self)


class VideoValidationError(ValueError):
    """Raised when a video fails validation. ``str(exc)`` is user-facing."""

    def __init__(self, report: VideoValidationReport):
        self.report = report
        self.codes = [issue.code for issue in report.errors]
        message = " ".join(issue.message for issue in report.errors) or "Video failed validation."
        super().__init__(message)


def validate_frame_index(
    index: FrameIndex,
    policy: VideoValidationPolicy | None = None,
) -> VideoValidationReport:
    """Check a built frame index against ``policy``. Never raises for bad input."""
    policy = policy or VideoValidationPolicy()
    report = VideoValidationReport()
    error = report.errors.append
    warn = report.warnings.append
    decoded = len(index.frames)

    # --- Hard errors -----------------------------------------------------
    if decoded < policy.min_frames:
        error(
            ValidationIssue(
                "no_decodable_frames" if decoded == 0 else "too_few_frames",
                f"The video has {decoded} decodable frame(s); at least {policy.min_frames} required.",
                {"decoded_frames": decoded, "min_frames": policy.min_frames},
            )
        )

    if index.width < policy.min_width or index.height < policy.min_height:
        error(
            ValidationIssue(
                "resolution_too_low",
                f"Video resolution {index.width}x{index.height} is below the minimum "
                f"{policy.min_width}x{policy.min_height}.",
                {"width": index.width, "height": index.height},
            )
        )

    if index.fps is not None and not (policy.min_fps_hard <= index.fps <= policy.max_fps_hard):
        error(
            ValidationIssue(
                "implausible_fps",
                f"Reported frame rate {index.fps:.3f} fps is outside the plausible range "
                f"{policy.min_fps_hard}-{policy.max_fps_hard} fps.",
                {"fps": index.fps},
            )
        )

    declared = index.container_frame_count
    if declared is not None and declared > 0 and decoded < declared:
        missing = declared - decoded
        ratio = missing / declared
        if missing > policy.max_missing_frames_tolerated and ratio > policy.max_missing_frame_ratio:
            error(
                ValidationIssue(
                    "incomplete_video",
                    f"Only {decoded} of {declared} frames declared by the container could be "
                    "decoded; the upload appears truncated or corrupted.",
                    {
                        "decoded_frames": decoded,
                        "declared_frames": declared,
                        "missing_ratio": round(ratio, 4),
                        "decode_warning_count": len(index.decode_warnings),
                    },
                )
            )

    # --- Warnings ----------------------------------------------------------
    if index.decode_warnings:
        warn(
            ValidationIssue(
                "decoder_warnings",
                f"The decoder reported {len(index.decode_warnings)} warning/error message(s); "
                "some frames may be damaged.",
                {"messages": list(index.decode_warnings[:5])},
            )
        )
    if declared is not None and decoded > declared:
        warn(
            ValidationIssue(
                "frame_count_mismatch",
                f"Decoded {decoded} frames but the container declares {declared}.",
                {"decoded_frames": decoded, "declared_frames": declared},
            )
        )

    duration = index.duration_seconds
    if duration is not None and 0 < duration < policy.warn_min_duration_seconds:
        warn(
            ValidationIssue(
                "very_short_video",
                f"Video is only {duration:.3f}s long; temporal analysis will be limited.",
                {"duration_seconds": duration},
            )
        )
    if duration is None:
        warn(ValidationIssue("duration_unavailable", "Video duration could not be determined."))

    if (
        index.width >= policy.min_width
        and index.height >= policy.min_height
        and (index.width < policy.warn_min_width or index.height < policy.warn_min_height)
    ):
        warn(
            ValidationIssue(
                "low_resolution",
                f"Video resolution {index.width}x{index.height} is low; detection quality may suffer.",
                {"width": index.width, "height": index.height},
            )
        )

    if index.fps is None:
        warn(ValidationIssue("fps_unavailable", "Frame rate metadata is missing or invalid."))
    elif policy.min_fps_hard <= index.fps <= policy.max_fps_hard and not (
        policy.warn_min_fps <= index.fps <= policy.warn_max_fps
    ):
        warn(
            ValidationIssue(
                "unusual_fps",
                f"Unusual frame rate {index.fps:.3f} fps.",
                {"fps": index.fps},
            )
        )

    if index.timing_mode == TimingMode.VARIABLE_FPS:
        warn(
            ValidationIssue(
                "variable_frame_rate",
                "Variable frame rate detected; use per-frame timestamps, not frame_index/fps.",
            )
        )

    summary = index.timestamp_quality_summary()
    non_exact = {
        key: summary[key]
        for key in (TimestampQuality.ESTIMATED.value, TimestampQuality.UNAVAILABLE.value)
        if summary.get(key)
    }
    if non_exact:
        warn(
            ValidationIssue(
                "timestamps_not_exact",
                "Some frame timestamps are estimated or unavailable.",
                {"timestamp_quality_summary": summary},
            )
        )
    if index.timestamps_monotonic is False:
        warn(
            ValidationIssue(
                "non_monotonic_timestamps",
                "Frame timestamps repeat or go backwards.",
            )
        )
    return report


def validate_or_raise(
    index: FrameIndex,
    policy: VideoValidationPolicy | None = None,
) -> VideoValidationReport:
    """Validate and raise :class:`VideoValidationError` if any error was found."""
    report = validate_frame_index(index, policy)
    report.raise_for_errors()
    return report
