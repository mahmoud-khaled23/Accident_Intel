"""Validate stored uploads and build canonical frame timing metadata."""

from __future__ import annotations

from pathlib import Path


def inspect_video(
    path: str,
    *,
    video_id: str | None = None,
    index_path: str | None = None,
) -> dict:
    """Inspect a video and return legacy metadata plus timing fields.

    Builds a :class:`~src.video_index.models.FrameIndex` using ffprobe PTS when
    available, otherwise OpenCV with estimated timestamps. When ``index_path``
    is provided the index is persisted as JSON for later pipeline stages.

    Args:
        path: Filesystem path to the video.
        video_id: Optional stable video identifier used in ``frame_id`` values.
        index_path: Optional destination for ``frame_index.json``.

    Returns:
        Dict containing at least ``fps``, ``frame_count``, ``width``,
        ``height``, and ``duration_seconds``, plus additive timing fields.

    Raises:
        ValueError: If the file is unreadable or lacks a usable timeline for
            legacy consumers. Validation failures raise
            :class:`~src.video_index.validation.VideoValidationError`, a
            ``ValueError`` subclass, so existing callers keep mapping them to
            HTTP 400.
    """
    from src.video_index import build_frame_index, save_frame_index
    from src.video_index.validation import validate_or_raise

    resolved = Path(path).resolve()
    index = build_frame_index(resolved, video_id=video_id or resolved.stem)
    # M1: reject truncated/invalid inputs before any metadata is persisted.
    report = validate_or_raise(index)
    metadata = index.legacy_metadata()
    metadata["validation"] = report.to_dict()
    if index_path is not None:
        saved = save_frame_index(index_path, index)
        metadata["frame_index_path"] = str(saved)
    else:
        metadata["frame_index_path"] = None
    return metadata


def persist_frame_index_for_video(
    video_path: str,
    index_path: str,
    *,
    video_id: str,
) -> dict:
    """Build and save a frame index for a finalized video path."""
    return inspect_video(video_path, video_id=video_id, index_path=index_path)
