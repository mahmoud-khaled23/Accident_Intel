"""Write sampled frames to disk with full provenance (M1.2).

Selection stays in :mod:`src.video_index.sampler`; decoding reuses
:func:`~src.video_index.sampler.materialize_frames`. This module only persists
images plus a JSON manifest so every extracted file can be traced back to its
source video, original frame index and timestamp.

The source video is never modified.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .models import FrameIndex
from .sampler import SampleResult, materialize_frames

ImageFormat = Literal["png", "jpg"]
MANIFEST_NAME = "frames_manifest.json"
MANIFEST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ExportedFrame:
    """One extracted image and the canonical frame it came from."""

    frame_id: str
    video_id: str
    frame_index: int
    pts_seconds: float | None
    timestamp_seconds: float | None
    timestamp_ms: int | None
    timestamp_quality: str
    sample_reason: str
    event_label: str | None
    image_path: str
    """Path relative to the manifest directory."""
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class FrameExportManifest:
    """Provenance record for a set of exported frames."""

    video_id: str
    source_video_path: str
    source_file_size_bytes: int | None
    probe_backend: str
    timing_mode: str
    sampling_strategy: str
    sampler_config: dict[str, Any]
    image_format: str
    frames: list[ExportedFrame] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    manifest_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "video_id": self.video_id,
            "source_video_path": self.source_video_path,
            "source_file_size_bytes": self.source_file_size_bytes,
            "probe_backend": self.probe_backend,
            "timing_mode": self.timing_mode,
            "sampling_strategy": self.sampling_strategy,
            "sampler_config": dict(self.sampler_config),
            "image_format": self.image_format,
            "frame_count": len(self.frames),
            "frames": [frame.to_dict() for frame in self.frames],
            "limitations": list(self.limitations),
        }


def export_sampled_frames(
    index: FrameIndex,
    sample: SampleResult,
    output_dir: str | Path,
    *,
    image_format: ImageFormat = "png",
    jpeg_quality: int = 95,
) -> FrameExportManifest:
    """Decode the selected frames and write them plus ``frames_manifest.json``.

    File names are deterministic: ``frame_{frame_index:08d}.{ext}``. PNG is the
    default because it is lossless and byte-for-byte reproducible.

    Raises:
        FrameRetrievalError: If any selected frame cannot be decoded (nothing
            is silently skipped).
        ValueError: For an unsupported ``image_format``.
    """
    if image_format not in ("png", "jpg"):
        raise ValueError(f"Unsupported image_format: {image_format!r}")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    materialized = materialize_frames(index, sample)
    exported: list[ExportedFrame] = []
    for item in materialized:
        name = f"frame_{item.ref.frame_index:08d}.{image_format}"
        target = destination / name
        if image_format == "png":
            item.image.save(target, format="PNG")
        else:
            item.image.save(target, format="JPEG", quality=int(jpeg_quality))
        canonical = item.canonical
        exported.append(
            ExportedFrame(
                frame_id=item.ref.frame_id,
                video_id=canonical.video_id,
                frame_index=canonical.frame_index,
                pts_seconds=canonical.pts_seconds,
                timestamp_seconds=canonical.timestamp_seconds,
                timestamp_ms=canonical.timestamp_ms,
                timestamp_quality=canonical.timestamp_quality.value,
                sample_reason=item.ref.reason,
                event_label=item.ref.event_label,
                image_path=name,
                width=item.image.width,
                height=item.image.height,
            )
        )

    manifest = FrameExportManifest(
        video_id=index.video_id,
        source_video_path=index.video_path,
        source_file_size_bytes=index.source_file_size_bytes,
        probe_backend=index.probe_backend,
        timing_mode=index.timing_mode.value,
        sampling_strategy=sample.strategy,
        sampler_config=sample.config.snapshot(),
        image_format=image_format,
        frames=exported,
        limitations=[*index.limitations, *sample.limitations],
    )
    manifest_path = destination / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    manifest.manifest_path = str(manifest_path)
    return manifest
