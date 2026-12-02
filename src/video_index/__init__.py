"""Canonical video frame index (Phase 1A) with M1 ingestion hardening.

Public entry points:
    build_frame_index
    load_frame_index
    save_frame_index
    load_or_build_frame_index
    get_frame_bgr
    CanonicalFrame / FrameIndex / TimestampQuality
"""

from .builder import (
    build_frame_index,
    load_frame_index,
    load_or_build_frame_index,
    rebase_video_path,
    save_frame_index,
)
from .export import ExportedFrame, FrameExportManifest, export_sampled_frames
from .models import (
    CanonicalFrame,
    FrameIndex,
    FrameSource,
    TimingMode,
    TimestampQuality,
    make_frame_id,
)
from .retrieval import get_canonical_frame, get_frame_bgr, get_frame_bgr_by_index
from .sampler import (
    CandidateEvent,
    FrameRetrievalError,
    MaterializedFrame,
    SampleResult,
    SampledFrameRef,
    SamplerConfig,
    extract_candidate_events,
    materialize_frames,
    sample_and_materialize,
    sample_frame_refs,
    sampler_config_from_settings,
)
from .validation import (
    ValidationIssue,
    VideoValidationError,
    VideoValidationPolicy,
    VideoValidationReport,
    validate_frame_index,
    validate_or_raise,
)

__all__ = [
    "CandidateEvent",
    "CanonicalFrame",
    "ExportedFrame",
    "FrameExportManifest",
    "FrameIndex",
    "FrameRetrievalError",
    "FrameSource",
    "MaterializedFrame",
    "SampleResult",
    "SampledFrameRef",
    "SamplerConfig",
    "TimingMode",
    "TimestampQuality",
    "ValidationIssue",
    "VideoValidationError",
    "VideoValidationPolicy",
    "VideoValidationReport",
    "build_frame_index",
    "export_sampled_frames",
    "extract_candidate_events",
    "get_canonical_frame",
    "get_frame_bgr",
    "get_frame_bgr_by_index",
    "load_frame_index",
    "load_or_build_frame_index",
    "make_frame_id",
    "materialize_frames",
    "rebase_video_path",
    "sample_and_materialize",
    "sample_frame_refs",
    "sampler_config_from_settings",
    "save_frame_index",
    "validate_frame_index",
    "validate_or_raise",
]
