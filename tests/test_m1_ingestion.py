"""M1 — video ingestion & preprocessing tests.

All fixtures are tiny synthetic videos generated at test time (OpenCV writer
or the ``ffmpeg`` CLI). Tests that need ffmpeg/ffprobe skip cleanly when the
binaries are missing. No models, network, paid APIs, or CUDA are used.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.api.services.video_service import inspect_video
from src.video_index import (
    CandidateEvent,
    CanonicalFrame,
    FrameIndex,
    FrameRetrievalError,
    FrameSource,
    SamplerConfig,
    TimestampQuality,
    TimingMode,
    VideoValidationError,
    VideoValidationPolicy,
    build_frame_index,
    export_sampled_frames,
    get_frame_bgr,
    load_frame_index,
    sample_frame_refs,
    save_frame_index,
    validate_frame_index,
)
from src.video_index.builder import _timestamps_monotonic
from src.video_index.probe import (
    NoVideoStreamError,
    _select_video_stream,
    ffprobe_available,
    probe_video,
)

FFMPEG = shutil.which("ffmpeg")


# --------------------------------------------------------------------------
# Fixture helpers
# --------------------------------------------------------------------------


def _need_ffmpeg() -> None:
    if FFMPEG is None or not ffprobe_available():
        pytest.skip("ffmpeg/ffprobe not available")


def _ffmpeg(*args: str) -> None:
    try:
        completed = subprocess.run(
            [FFMPEG or "ffmpeg", "-nostdin", "-v", "error", "-y", *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        pytest.skip("ffmpeg timed out while building fixture")
    if completed.returncode != 0:
        pytest.skip(f"ffmpeg could not build fixture: {completed.stderr[-300:]}")


def _write_indexed_video(path: Path, *, frames: int = 20, fps: float = 10, size=(160, 96)) -> Path:
    """CFR clip whose frame ``i`` has a uniform gray level of ``i * 10``.

    The gray level lets tests verify that a decoded image really is source
    frame ``i`` (frame-index consistency), not just that *a* frame decoded.
    """
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    width, height = size
    for i in range(frames):
        writer.write(np.full((height, width, 3), min(255, i * 10), dtype=np.uint8))
    writer.release()
    return path


def _gray_level(image) -> float:
    return float(np.asarray(image, dtype=np.float64).mean())


def _make_vfr(tmp_path: Path) -> tuple[Path, list[float]]:
    """MJPEG clip keeping 5 irregularly spaced frames of a 100 fps source.

    PTS are exact multiples of 1/100 s, so expected timestamps are known
    independently of the code under test.
    """
    _need_ffmpeg()
    video = tmp_path / "vfr.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=160x96:rate=100:duration=1",
            "-vf", "select='eq(n\\,0)+eq(n\\,5)+eq(n\\,30)+eq(n\\,40)+eq(n\\,80)'",
            "-fps_mode", "vfr", "-c:v", "mjpeg", "-q:v", "5", str(video))
    return video, [0.0, 0.05, 0.30, 0.40, 0.80]


def _synthetic_index(timestamps: list[float | None], *, fps: float | None = 10.0) -> FrameIndex:
    source = FrameSource(video_path="synthetic.mp4")
    frames = []
    for i, ts in enumerate(timestamps):
        frames.append(
            CanonicalFrame(
                frame_id=f"s:{i:08d}",
                video_id="s",
                frame_index=i,
                pts_seconds=ts,
                timestamp_ms=None if ts is None else int(round(ts * 1000)),
                width=160,
                height=96,
                source=source,
                timestamp_quality=TimestampQuality.EXACT if ts is not None else TimestampQuality.UNAVAILABLE,
            )
        )
    return FrameIndex(
        video_id="s",
        video_path="synthetic.mp4",
        frames=frames,
        fps=fps,
        fps_is_reliable=fps is not None,
        duration_seconds=None,
        width=160,
        height=96,
        probe_backend="test",
        timestamps_monotonic=_timestamps_monotonic(frames),
    )


def _codes(issues) -> set[str]:
    return {issue.code for issue in issues}


# --------------------------------------------------------------------------
# 1. Valid constant-frame-rate video + M1.1 metadata
# --------------------------------------------------------------------------


def test_cfr_metadata_is_complete_and_valid(tmp_path):
    _need_ffmpeg()
    video = _write_indexed_video(tmp_path / "cfr.mp4", frames=20, fps=10)
    index = build_frame_index(video, video_id="cfr")

    assert index.probe_backend == "ffprobe"
    assert (index.width, index.height) == (160, 96)
    assert index.fps == pytest.approx(10.0)
    assert len(index) == 20
    assert index.container_frame_count == 20
    assert index.duration_seconds == pytest.approx(2.0, abs=0.05)
    assert index.codec_name == "mpeg4"
    assert index.pixel_format == "yuv420p"
    assert index.container_format and "mp4" in index.container_format
    assert index.start_time_seconds == pytest.approx(0.0, abs=1e-6)
    assert index.timing_mode == TimingMode.CONSTANT_FPS
    assert index.timestamps_monotonic is True
    assert index.decode_warnings == []
    assert index.source_file_size_bytes == video.stat().st_size
    assert [s["codec_type"] for s in index.streams] == ["video"]
    assert index.timestamp_quality_summary()["exact"] == 20

    report = validate_frame_index(index)
    assert report.is_valid
    assert "incomplete_video" not in _codes(report.errors)


def test_inspect_video_returns_additive_validation_and_metadata(tmp_path):
    _need_ffmpeg()
    video = _write_indexed_video(tmp_path / "cfr.mp4", frames=12, fps=10)
    metadata = inspect_video(str(video), video_id="cfr", index_path=str(tmp_path / "fi.json"))
    # Legacy keys and values unchanged.
    assert metadata["fps"] == pytest.approx(10.0)
    assert metadata["frame_count"] == 12
    assert (metadata["width"], metadata["height"]) == (160, 96)
    assert metadata["duration_seconds"] == pytest.approx(1.2)
    # M1 additive keys.
    for key in ("codec_name", "pixel_format", "container_format", "start_time_seconds",
                "container_frame_count", "timestamps_monotonic", "decode_warning_count",
                "streams", "validation"):
        assert key in metadata
    assert metadata["validation"]["is_valid"] is True
    assert "low_resolution" in {w["code"] for w in metadata["validation"]["warnings"]}
    json.dumps(metadata)  # must stay JSON-serializable for the DB column


# --------------------------------------------------------------------------
# 2. Variable-frame-rate video: real PTS, not frame_index / fps
# --------------------------------------------------------------------------


def test_vfr_uses_presentation_timestamps(tmp_path):
    video, expected = _make_vfr(tmp_path)
    index = build_frame_index(video, video_id="vfr")
    times = [frame.timestamp_seconds for frame in index]
    assert times == pytest.approx(expected, abs=0.002)
    assert all(frame.timestamp_quality == TimestampQuality.EXACT for frame in index)
    assert index.timing_mode == TimingMode.VARIABLE_FPS
    # A nominal-FPS estimate would be wrong for at least one frame.
    if index.fps:
        naive = [frame.frame_index / index.fps for frame in index]
        assert max(abs(a - b) for a, b in zip(naive, times)) > 0.05
    report = validate_frame_index(index)
    assert report.is_valid
    assert "variable_frame_rate" in _codes(report.warnings)


def test_vfr_sampling_keeps_source_timestamps(tmp_path):
    video, expected = _make_vfr(tmp_path)
    index = build_frame_index(video, video_id="vfr")
    sample = sample_frame_refs(index, SamplerConfig(max_frames=5, strategy="uniform", min_uniform_coverage=1.0))
    for ref in sample.frames:
        canonical = index.by_index(ref.frame_index)
        assert ref.timestamp_seconds == canonical.timestamp_seconds
        assert ref.timestamp_ms == canonical.timestamp_ms
        assert ref.timestamp_quality == canonical.timestamp_quality


# --------------------------------------------------------------------------
# 3. Missing / unusual timestamps
# --------------------------------------------------------------------------


def test_nonzero_start_time_is_preserved_and_dense_sampling_spans_clip(tmp_path):
    _need_ffmpeg()
    video = tmp_path / "offset.ts"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=160x96:rate=10", "-t", "2",
            "-c:v", "mpeg4", "-output_ts_offset", "3.5", "-f", "mpegts", str(video))
    index = build_frame_index(video, video_id="ts")
    assert index.start_time_seconds is not None and index.start_time_seconds > 1.0
    assert index.frames[0].timestamp_seconds == pytest.approx(index.start_time_seconds, abs=0.01)
    assert any("not shifted to 0" in item for item in index.limitations)

    # Regression: dense sampling used to start at t=0 and collapse to frame 0.
    sample = sample_frame_refs(
        index,
        SamplerConfig(max_frames=5, strategy="dense", dense_interval_seconds=0.5),
    )
    indexes = [ref.frame_index for ref in sample.frames]
    assert len(indexes) == 5
    assert indexes[0] == 0
    assert indexes[-1] == len(index) - 1


def test_non_monotonic_timestamps_flagged():
    index = _synthetic_index([0.0, 0.1, 0.1, 0.05, 0.3])
    assert index.timestamps_monotonic is False
    report = validate_frame_index(index)
    assert report.is_valid  # usable, but caveated
    assert "non_monotonic_timestamps" in _codes(report.warnings)


def test_unavailable_timestamps_warn_and_block_time_range_sampling():
    index = _synthetic_index([None] * 6, fps=None)
    report = validate_frame_index(index)
    assert {"timestamps_not_exact", "fps_unavailable"} <= _codes(report.warnings)
    # Index-based sampling still works, explicitly.
    sample = sample_frame_refs(index, SamplerConfig(max_frames=3, strategy="uniform", min_uniform_coverage=1.0))
    assert [ref.frame_index for ref in sample.frames] == [0, 2, 5]
    assert all(ref.timestamp_seconds is None for ref in sample.frames)
    # Time-range sampling refuses to guess.
    with pytest.raises(ValueError, match="requires timestamps"):
        sample_frame_refs(index, SamplerConfig(start_seconds=0.0, end_seconds=1.0))


# --------------------------------------------------------------------------
# 4/5. Invalid, corrupted, empty, truncated and stream-less files
# --------------------------------------------------------------------------


def test_empty_file_rejected(tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        build_frame_index(empty)
    with pytest.raises(ValueError):
        inspect_video(str(empty))


def test_garbage_bytes_rejected_without_leaking_server_path(tmp_path):
    bogus = tmp_path / "secret_dir" / "upload.mp4"
    bogus.parent.mkdir()
    bogus.write_bytes(b"this is not a video" * 100)
    with pytest.raises(ValueError) as info:
        inspect_video(str(bogus))
    assert "not a readable video" in str(info.value)
    assert str(bogus.parent) not in str(info.value)


def test_truncated_upload_rejected(tmp_path):
    _need_ffmpeg()
    full = tmp_path / "full.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=160x96:rate=10", "-t", "4",
            "-c:v", "mpeg4", "-movflags", "+faststart", str(full))
    truncated = tmp_path / "truncated.mp4"
    data = full.read_bytes()
    truncated.write_bytes(data[: len(data) * 6 // 10])

    index = build_frame_index(truncated, video_id="t")
    assert index.container_frame_count == 40
    assert len(index) < 40
    report = validate_frame_index(index)
    assert "incomplete_video" in _codes(report.errors)

    with pytest.raises(VideoValidationError) as info:
        inspect_video(str(truncated))
    assert info.value.codes == ["incomplete_video"]
    assert isinstance(info.value, ValueError)  # router maps ValueError -> 400
    assert "truncated" in str(info.value)


def test_audio_only_file_reports_missing_video_stream(tmp_path):
    _need_ffmpeg()
    audio = tmp_path / "audio.mp4"
    _ffmpeg("-f", "lavfi", "-i", "sine=d=1", str(audio))
    with pytest.raises(NoVideoStreamError):
        probe_video(str(audio))
    with pytest.raises(ValueError, match="no video stream"):
        inspect_video(str(audio))


def test_cover_art_stream_is_not_used_as_video(tmp_path):
    _need_ffmpeg()
    clip = _write_indexed_video(tmp_path / "clip.mp4", frames=10)
    cover = tmp_path / "cover.png"
    Image.new("RGB", (64, 64), (255, 0, 255)).save(cover)
    out = tmp_path / "with_cover.mp4"
    _ffmpeg("-i", str(cover), "-i", str(clip), "-map", "0", "-map", "1", "-c", "copy",
            "-disposition:v:0", "attached_pic", str(out))
    index = build_frame_index(out, video_id="c")
    assert any(stream["attached_pic"] for stream in index.streams)
    chosen = next(s for s in index.streams if s["index"] == index.stream_index)
    assert chosen["attached_pic"] is False
    assert (index.width, index.height) == (160, 96)
    assert len(index) == 10


def test_stream_selection_skips_cover_art_regardless_of_order():
    # The MP4 muxer reorders streams, so ordering is checked at the unit level.
    streams = [
        {"index": 0, "codec_type": "audio"},
        {"index": 1, "codec_type": "video", "disposition": {"attached_pic": 1}},
        {"index": 2, "codec_type": "video", "disposition": {"attached_pic": 0}},
    ]
    assert _select_video_stream(streams)["index"] == 2
    assert _select_video_stream(streams[:2]) is None


# --------------------------------------------------------------------------
# 6/7. Frame-index and timestamp consistency
# --------------------------------------------------------------------------


def test_frame_index_consistency_between_index_retrieval_and_export(tmp_path):
    _need_ffmpeg()
    video = _write_indexed_video(tmp_path / "idx.mp4", frames=20)
    index = build_frame_index(video, video_id="i")

    # The OpenCV decoder used for retrieval sees the same number of frames.
    cap = cv2.VideoCapture(str(video))
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    cap.release()
    assert decoded == len(index)

    for frame_index in (0, 7, 19):
        image = get_frame_bgr(index, index.frames[frame_index].frame_id)
        assert _gray_level(image) == pytest.approx(frame_index * 10, abs=4)

    sample = sample_frame_refs(index, SamplerConfig(max_frames=4, strategy="uniform", min_uniform_coverage=1.0))
    manifest = export_sampled_frames(index, sample, tmp_path / "out")
    for exported in manifest.frames:
        image = Image.open(tmp_path / "out" / exported.image_path)
        assert _gray_level(image) == pytest.approx(exported.frame_index * 10, abs=4)
        assert exported.frame_id == index.by_index(exported.frame_index).frame_id


def test_timestamp_consistency_across_fields(tmp_path):
    _need_ffmpeg()
    video = _write_indexed_video(tmp_path / "ts.mp4", frames=15, fps=10)
    index = build_frame_index(video, video_id="ts")
    previous = None
    for frame in index:
        assert frame.timestamp_ms == int(round(frame.timestamp_seconds * 1000))
        assert frame.timestamp_seconds == frame.pts_seconds
        if previous is not None:
            assert frame.timestamp_seconds > previous
        previous = frame.timestamp_seconds
    # Persisted index round-trips every field.
    path = save_frame_index(tmp_path / "fi.json", index)
    assert load_frame_index(path).to_dict() == index.to_dict()


# --------------------------------------------------------------------------
# 8/9/10. Sampling limits, uniform behaviour, very short videos
# --------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["uniform", "dense", "auto", "event_biased"])
@pytest.mark.parametrize("max_frames", [1, 3, 8, 50])
def test_sampling_never_exceeds_max_frames(strategy, max_frames):
    index = _synthetic_index([i * 0.1 for i in range(30)])
    events = [CandidateEvent(timestamp_seconds=1.5, label="candidate_overlap:1-2", frame_index=15)]
    config = SamplerConfig(max_frames=max_frames, strategy=strategy, dense_interval_seconds=0.2)
    sample = sample_frame_refs(index, config, candidate_events=events)
    indexes = [ref.frame_index for ref in sample.frames]
    assert 1 <= len(indexes) <= min(max_frames, len(index))
    assert indexes == sorted(set(indexes))


def test_uniform_sampling_expected_positions():
    index = _synthetic_index([i * 0.1 for i in range(11)])
    sample = sample_frame_refs(index, SamplerConfig(max_frames=5, strategy="uniform", min_uniform_coverage=1.0))
    assert [ref.frame_index for ref in sample.frames] == [0, 2, 5, 8, 10]
    again = sample_frame_refs(index, SamplerConfig(max_frames=5, strategy="uniform", min_uniform_coverage=1.0))
    assert again.to_dict() == sample.to_dict()  # deterministic


def test_single_frame_video_is_accepted_with_warning(tmp_path):
    _need_ffmpeg()
    video = tmp_path / "one.mp4"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=160x96:rate=10", "-frames:v", "1", "-c:v", "mpeg4", str(video))
    index = build_frame_index(video, video_id="one")
    assert len(index) == 1
    report = validate_frame_index(index)
    assert report.is_valid
    assert "very_short_video" in _codes(report.warnings)
    for strategy in ("uniform", "dense", "auto"):
        sample = sample_frame_refs(index, SamplerConfig(max_frames=8, strategy=strategy))
        assert [ref.frame_index for ref in sample.frames] == [0]


def test_empty_index_cannot_be_sampled_or_validated_as_valid():
    index = _synthetic_index([])
    with pytest.raises(ValueError, match="empty"):
        sample_frame_refs(index, SamplerConfig())
    assert "no_decodable_frames" in _codes(validate_frame_index(index).errors)


# --------------------------------------------------------------------------
# Time-range sampling (M1.3)
# --------------------------------------------------------------------------


def test_time_range_sampling_respects_bounds_and_events():
    index = _synthetic_index([i * 0.1 for i in range(40)])
    events = [
        CandidateEvent(timestamp_seconds=1.5, label="in", frame_index=15),
        CandidateEvent(timestamp_seconds=3.5, label="out", frame_index=35),
    ]
    config = SamplerConfig(max_frames=4, strategy="uniform", start_seconds=1.0, end_seconds=2.0)
    sample = sample_frame_refs(index, config, candidate_events=events)
    assert [ref.frame_index for ref in sample.frames] == [10, 13, 17, 20]
    assert all(1.0 - 1e-9 <= ref.timestamp_seconds <= 2.0 + 1e-9 for ref in sample.frames)
    assert sample.video_id == index.video_id

    biased = sample_frame_refs(
        index,
        SamplerConfig(max_frames=6, strategy="auto", start_seconds=1.0, end_seconds=2.0),
        candidate_events=events,
    )
    assert all(10 <= ref.frame_index <= 20 for ref in biased.frames)
    assert [event.label for event in biased.candidate_events] == ["in"]
    assert any("outside the time range" in item for item in biased.limitations)


def test_time_range_config_errors():
    with pytest.raises(ValueError):
        SamplerConfig(start_seconds=2.0, end_seconds=1.0)
    index = _synthetic_index([i * 0.1 for i in range(10)])
    with pytest.raises(ValueError, match="No frames"):
        sample_frame_refs(index, SamplerConfig(start_seconds=5.0))


# --------------------------------------------------------------------------
# 11. Missing / invalid metadata and validation thresholds
# --------------------------------------------------------------------------


def test_validation_thresholds():
    tiny = _synthetic_index([0.0, 0.1])
    tiny.width, tiny.height = 16, 16
    assert "resolution_too_low" in _codes(validate_frame_index(tiny).errors)

    absurd = _synthetic_index([0.0, 0.1], fps=5000.0)
    assert "implausible_fps" in _codes(validate_frame_index(absurd).errors)

    slow = _synthetic_index([0.0, 0.5, 1.0], fps=2.0)
    report = validate_frame_index(slow)
    assert report.is_valid and "unusual_fps" in _codes(report.warnings)

    # A one-frame shortfall vs. the container header is tolerated (edit lists).
    near = _synthetic_index([i * 0.1 for i in range(29)])
    near.container_frame_count = 30
    assert validate_frame_index(near).is_valid
    strict = VideoValidationPolicy(max_missing_frames_tolerated=0, max_missing_frame_ratio=0.0)
    assert "incomplete_video" in _codes(validate_frame_index(near, strict).errors)


def test_validation_policy_rejects_bad_configuration():
    with pytest.raises(ValueError):
        VideoValidationPolicy(min_frames=0)
    with pytest.raises(ValueError):
        VideoValidationPolicy(min_fps_hard=10.0, max_fps_hard=5.0)


# --------------------------------------------------------------------------
# 12. Backward compatibility
# --------------------------------------------------------------------------


def test_pre_m1_frame_index_json_still_loads(tmp_path):
    legacy = {
        "video_id": "old",
        "video_path": "old.mp4",
        "fps": 10.0,
        "fps_is_reliable": True,
        "timing_mode": "constant_fps",
        "duration_seconds": 0.2,
        "rotation_degrees": 0,
        "width": 160,
        "height": 96,
        "codec_name": "h264",
        "probe_backend": "ffprobe",
        "limitations": [],
        "frame_count": 2,
        "frames": [
            {
                "frame_id": f"old:{i:08d}",
                "video_id": "old",
                "frame_index": i,
                "pts_seconds": i * 0.1,
                "timestamp_ms": i * 100,
                "width": 160,
                "height": 96,
                "source": {"video_path": "old.mp4", "stream_index": 0, "retrieval": "sequential_index"},
                "timestamp_quality": "exact",
            }
            for i in range(2)
        ],
    }
    path = tmp_path / "frame_index.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    index = load_frame_index(path)
    assert len(index) == 2
    assert index.pixel_format is None
    assert index.container_frame_count is None
    assert index.timestamps_monotonic is None
    assert index.decode_warnings == [] and index.streams == []
    metadata = index.legacy_metadata()
    assert metadata["fps"] == 10.0 and metadata["frame_count"] == 2
    assert validate_frame_index(index).is_valid


def test_default_sampler_config_is_unchanged():
    config = SamplerConfig()
    assert config.start_seconds is None and config.end_seconds is None
    assert not config.has_time_range
    snapshot = config.snapshot()
    for key in ("max_frames", "strategy", "dense_interval_seconds", "min_uniform_coverage"):
        assert key in snapshot


# --------------------------------------------------------------------------
# Export provenance & determinism
# --------------------------------------------------------------------------


def test_export_is_deterministic_and_records_provenance(tmp_path):
    _need_ffmpeg()
    video = _write_indexed_video(tmp_path / "exp.mp4", frames=12)
    original = video.read_bytes()
    index = build_frame_index(video, video_id="exp")
    sample = sample_frame_refs(index, SamplerConfig(max_frames=3, strategy="uniform", min_uniform_coverage=1.0))

    first = export_sampled_frames(index, sample, tmp_path / "a")
    second = export_sampled_frames(index, sample, tmp_path / "b")
    for left, right in zip(first.frames, second.frames):
        assert (tmp_path / "a" / left.image_path).read_bytes() == (tmp_path / "b" / right.image_path).read_bytes()

    manifest = json.loads(Path(first.manifest_path).read_text(encoding="utf-8"))
    assert manifest["video_id"] == "exp"
    assert manifest["source_video_path"] == str(video.resolve())
    assert manifest["source_file_size_bytes"] == len(original)
    assert [f["frame_index"] for f in manifest["frames"]] == [0, 6, 11]
    for entry in manifest["frames"]:
        assert entry["frame_id"] == f"exp:{entry['frame_index']:08d}"
        assert entry["timestamp_quality"] == "exact"
        assert entry["timestamp_seconds"] == pytest.approx(entry["frame_index"] / 10, abs=0.002)
    assert video.read_bytes() == original  # source untouched


def test_export_fails_explicitly_when_frames_cannot_be_decoded(tmp_path):
    index = _synthetic_index([0.0, 0.1, 0.2])
    sample = sample_frame_refs(index, SamplerConfig(max_frames=2, strategy="uniform"))
    with pytest.raises(FrameRetrievalError):
        export_sampled_frames(index, sample, tmp_path / "out")
    assert not (tmp_path / "out" / "frames_manifest.json").exists()
