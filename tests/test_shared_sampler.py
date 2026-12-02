"""Phase 1B tests for the shared VLM frame sampler."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.video_index import (
    FrameRetrievalError,
    SamplerConfig,
    build_frame_index,
    materialize_frames,
    sample_and_materialize,
    sample_frame_refs,
)
from src.video_index.models import CanonicalFrame, FrameIndex, FrameSource, TimestampQuality
from src.video_index.sampler import CandidateEvent


def _write_video(path: Path, *, frames: int = 20, fps: int = 10, size=(160, 96)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    width, height = size
    for i in range(frames):
        frame = np.full((height, width, 3), (i * 12) % 255, dtype=np.uint8)
        cv2.rectangle(frame, (i * 3, 20), (i * 3 + 20, 50), (0, 255, 0), -1)
        writer.write(frame)
    writer.release()
    return path


def test_uniform_sampling_covers_timeline(tmp_path):
    video = _write_video(tmp_path / "clip.mp4", frames=20)
    index = build_frame_index(video, video_id="u")
    config = SamplerConfig(max_frames=5, strategy="uniform", min_uniform_frames=5, min_uniform_coverage=1.0)
    sample = sample_frame_refs(index, config)
    assert sample.strategy == "uniform"
    assert sample.frame_ids == [
        "u:00000000",
        "u:00000005",
        "u:00000010",
        "u:00000014",
        "u:00000019",
    ]
    assert sample.frames[0].reason == "uniform"
    assert sample.frames[0].timestamp_seconds == pytest.approx(0.0, abs=0.05)
    assert sample.frames[-1].timestamp_seconds == pytest.approx(1.9, abs=0.05)


def test_dense_sampling_uses_interval(tmp_path):
    video = _write_video(tmp_path / "clip.mp4", frames=20, fps=10)
    index = build_frame_index(video, video_id="d")
    config = SamplerConfig(
        max_frames=6,
        strategy="dense",
        dense_interval_seconds=0.5,
        min_uniform_frames=0,
        min_uniform_coverage=0.0,
    )
    sample = sample_frame_refs(index, config)
    assert sample.strategy == "dense"
    assert len(sample.frames) <= 6
    assert sample.frames[0].frame_index == 0
    assert sample.frames[-1].frame_index == len(index) - 1
    assert all(frame.reason.startswith("dense") for frame in sample.frames)


def test_event_biased_sampling_and_uniform_fallback(tmp_path):
    video = _write_video(tmp_path / "clip.mp4", frames=30, fps=10)
    index = build_frame_index(video, video_id="e")
    tracking = {
        "accident_candidates": [
            {
                "vehicle_ids": ["1", "2"],
                "overlap_frame": 15,
                "relative_motion": {"frame": 14},
                "deceleration": {"1": {"detected": True, "frame": 16}},
                "evidence": ["bounding_box_overlap"],
            }
        ]
    }
    config = SamplerConfig(
        max_frames=8,
        strategy="event_biased",
        event_pre_seconds=0.4,
        event_post_seconds=0.4,
        event_frames_per_window=4,
        min_uniform_frames=2,
        min_uniform_coverage=0.25,
    )
    sample = sample_frame_refs(index, config, tracking_data=tracking)
    assert sample.strategy == "event_biased"
    assert any(frame.reason == "uniform_fallback" for frame in sample.frames)
    assert any(frame.reason == "event_window" for frame in sample.frames)
    event_indexes = [frame.frame_index for frame in sample.frames if frame.reason == "event_window"]
    assert event_indexes
    assert min(event_indexes) <= 15 <= max(event_indexes)
    assert any("not confirmed collisions" in item for item in sample.limitations)


def test_auto_falls_back_to_uniform_without_candidates(tmp_path):
    video = _write_video(tmp_path / "clip.mp4", frames=12)
    index = build_frame_index(video, video_id="a")
    config = SamplerConfig(max_frames=4, strategy="auto")
    sample = sample_frame_refs(index, config, tracking_data={"accident_candidates": []})
    assert sample.strategy == "uniform"
    assert len(sample.frame_ids) == 4


def test_overlapping_event_windows_dedupe(tmp_path):
    video = _write_video(tmp_path / "clip.mp4", frames=25, fps=10)
    index = build_frame_index(video, video_id="o")
    events = [
        CandidateEvent(1.0, "candidate_overlap:1-2", frame_index=10),
        CandidateEvent(1.05, "candidate_closing:1-2", frame_index=11),
    ]
    config = SamplerConfig(
        max_frames=6,
        strategy="event_biased",
        event_pre_seconds=0.3,
        event_post_seconds=0.3,
        event_frames_per_window=4,
        min_uniform_frames=2,
        min_uniform_coverage=0.3,
    )
    sample = sample_frame_refs(index, config, candidate_events=events)
    indexes = [frame.frame_index for frame in sample.frames]
    assert indexes == sorted(set(indexes))
    assert len(sample.frames) <= 6


def test_short_and_long_videos(tmp_path):
    short = _write_video(tmp_path / "short.mp4", frames=3)
    long = _write_video(tmp_path / "long.mp4", frames=60)
    short_index = build_frame_index(short, video_id="s")
    long_index = build_frame_index(long, video_id="l")
    config = SamplerConfig(max_frames=8, strategy="uniform", min_uniform_coverage=1.0, min_uniform_frames=8)
    short_sample = sample_frame_refs(short_index, config)
    long_sample = sample_frame_refs(long_index, config)
    assert len(short_sample.frames) == 3
    assert len(long_sample.frames) == 8
    assert short_sample.frames[0].frame_index == 0
    assert short_sample.frames[-1].frame_index == 2
    assert long_sample.frames[0].frame_index == 0
    assert long_sample.frames[-1].frame_index == 59


def test_missing_timestamps_still_sample_by_index():
    source = FrameSource(video_path="synthetic.mp4")
    frames = [
        CanonicalFrame(
            frame_id=f"m:{i:08d}",
            video_id="m",
            frame_index=i,
            pts_seconds=None,
            timestamp_ms=None,
            width=8,
            height=8,
            source=source,
            timestamp_quality=TimestampQuality.UNAVAILABLE,
        )
        for i in range(10)
    ]
    index = FrameIndex(
        video_id="m",
        video_path="synthetic.mp4",
        frames=frames,
        fps=None,
        fps_is_reliable=False,
        width=8,
        height=8,
        probe_backend="test",
    )
    config = SamplerConfig(max_frames=4, strategy="uniform", min_uniform_coverage=1.0)
    sample = sample_frame_refs(index, config)
    assert sample.frame_ids == ["m:00000000", "m:00000003", "m:00000006", "m:00000009"]
    assert all(frame.timestamp_seconds is None for frame in sample.frames)
    assert any("lack timestamps" in item for item in sample.limitations)


def test_failed_frame_retrieval_is_explicit(tmp_path):
    video = _write_video(tmp_path / "clip.mp4", frames=8)
    index = build_frame_index(video, video_id="f")
    config = SamplerConfig(max_frames=3, strategy="uniform", min_uniform_coverage=1.0)
    sample = sample_frame_refs(index, config)
    # Point the index at a missing file to force decode failure.
    broken = FrameIndex(
        video_id=index.video_id,
        video_path=str(tmp_path / "missing.mp4"),
        frames=list(index.frames),
        fps=index.fps,
        fps_is_reliable=index.fps_is_reliable,
        timing_mode=index.timing_mode,
        duration_seconds=index.duration_seconds,
        width=index.width,
        height=index.height,
        probe_backend=index.probe_backend,
    )
    with pytest.raises(FrameRetrievalError) as exc:
        materialize_frames(broken, sample)
    assert exc.value.missing_frame_ids


def test_deterministic_selection(tmp_path):
    video = _write_video(tmp_path / "clip.mp4", frames=24)
    index = build_frame_index(video, video_id="det")
    tracking = {
        "accident_candidates": [
            {"vehicle_ids": ["3", "4"], "overlap_frame": 12, "evidence": ["bounding_box_overlap"]}
        ]
    }
    config = SamplerConfig(max_frames=7, strategy="auto")
    first = sample_frame_refs(index, config, tracking_data=tracking)
    second = sample_frame_refs(index, config, tracking_data=tracking)
    assert first.frame_ids == second.frame_ids
    assert [frame.reason for frame in first.frames] == [frame.reason for frame in second.frames]


def test_local_and_hosted_receive_identical_frame_ids(tmp_path, monkeypatch):
    video = _write_video(tmp_path / "clip.mp4", frames=16)
    # Persist the index beside the video so both provider calls reuse the same file.
    from src.video_index import save_frame_index

    index = build_frame_index(video, video_id="same")
    save_frame_index(tmp_path / "frame_index.json", index)
    tracking = {
        "accident_candidates": [
            {"vehicle_ids": ["1", "2"], "overlap_frame": 8, "evidence": ["bounding_box_overlap"]}
        ]
    }

    captured = {}

    def fake_hosted(*args, **kwargs):
        captured["hosted"] = [item.ref.frame_id for item in kwargs["materialized_frames"]]
        return "hosted-ok"

    def fake_local(*args, **kwargs):
        captured["local"] = [item.ref.frame_id for item in kwargs["materialized_frames"]]
        return "local-ok"

    from src.api.services import vlm_service
    from src.video_understanding import analyze_video as local_mod
    from src.video_understanding import hosted as hosted_mod

    class Settings:
        vlm_mock = False
        video_vlm_api = "openai"
        vlm_model = "test"
        vlm_api_key = "key"
        vlm_base_url = "http://example.invalid/v1"
        vlm_model_id = "Qwen/Qwen2-VL-7B-Instruct"
        vlm_n_frames = 5
        vlm_max_images = 2
        vlm_max_tokens = 64
        vlm_extra_params = {}
        vlm_sample_strategy = "event_biased"
        vlm_dense_interval_seconds = 0.5
        vlm_event_pre_seconds = 0.5
        vlm_event_post_seconds = 0.5
        vlm_event_frames_per_window = 3
        vlm_min_uniform_frames = 2
        vlm_min_uniform_coverage = 0.25

    monkeypatch.setattr(hosted_mod, "analyze_hosted", fake_hosted)
    monkeypatch.setattr(local_mod, "analyze", fake_local)
    monkeypatch.setattr(local_mod, "load_model", lambda model_id: (object(), object()))
    monkeypatch.setattr(vlm_service, "_vlm_model", None)
    monkeypatch.setattr(vlm_service, "_vlm_processor", None)
    monkeypatch.setattr(vlm_service, "_vlm_model_id", None)

    from src.video_understanding import backend as video_backend
    from src.video_index.sampler import sampler_config_from_settings

    settings = Settings()
    expected = sample_frame_refs(
        index,
        sampler_config_from_settings(settings),
        tracking_data=tracking,
    ).frame_ids

    monkeypatch.setattr(video_backend, "select_backend", lambda value: "openai")
    monkeypatch.setattr(video_backend, "configuration_error", lambda settings, backend: None)
    assert vlm_service.analyze_video(str(video), "same", settings, tracking) == "hosted-ok"

    monkeypatch.setattr(video_backend, "select_backend", lambda value: "local")
    assert vlm_service.analyze_video(str(video), "same", settings, tracking) == "local-ok"
    assert captured["hosted"] == captured["local"] == expected


def test_materialize_preserves_metadata(tmp_path):
    video = _write_video(tmp_path / "clip.mp4", frames=10)
    index = build_frame_index(video, video_id="meta")
    config = SamplerConfig(max_frames=3, strategy="uniform", min_uniform_coverage=1.0)
    sample, materialized = sample_and_materialize(index, config)
    assert len(materialized) == 3
    for item in materialized:
        assert isinstance(item.image, Image.Image)
        assert item.ref.frame_id == item.canonical.frame_id
        assert item.ref.timestamp_quality == item.canonical.timestamp_quality
