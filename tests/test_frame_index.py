"""Phase 1A tests for the canonical video frame index."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.video_index import (
    TimestampQuality,
    TimingMode,
    build_frame_index,
    get_frame_bgr,
    load_frame_index,
    make_frame_id,
    save_frame_index,
)
from src.video_index.builder import _fill_missing_estimated_timestamps
from src.video_index.models import CanonicalFrame, FrameIndex, FrameSource
from src.video_index.probe import ffprobe_available


def _write_cfr_mp4(path: Path, *, frames: int = 12, fps: int = 10, size=(160, 96)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    width, height = size
    for i in range(frames):
        frame = np.full((height, width, 3), i * 15, dtype=np.uint8)
        cv2.rectangle(frame, (i * 4, 30), (i * 4 + 25, 60), (0, 255, 0), -1)
        writer.write(frame)
    writer.release()
    return path


def _ffprobe_or_skip():
    if not ffprobe_available():
        pytest.skip("ffprobe is not available")


def test_stable_frame_ids(tmp_path):
    video = _write_cfr_mp4(tmp_path / "clip.mp4")
    first = build_frame_index(video, video_id="accident-1")
    second = build_frame_index(video, video_id="accident-1")
    assert [frame.frame_id for frame in first] == [frame.frame_id for frame in second]
    assert first.frames[0].frame_id == make_frame_id("accident-1", 0)
    assert first.frames[3].frame_id == "accident-1:00000003"


def test_timestamp_conversion_ms_and_seconds(tmp_path):
    video = _write_cfr_mp4(tmp_path / "clip.mp4", frames=5, fps=10)
    index = build_frame_index(video, video_id="vid")
    frame = index.by_index(2)
    assert frame.timestamp_seconds is not None
    assert frame.timestamp_ms == pytest.approx(round(frame.timestamp_seconds * 1000))
    assert abs(frame.timestamp_seconds - 0.2) < 0.05


def test_constant_fps_video(tmp_path):
    video = _write_cfr_mp4(tmp_path / "cfr.mp4", frames=12, fps=10)
    index = build_frame_index(video, video_id="cfr")
    assert len(index) == 12
    assert index.timing_mode in {TimingMode.CONSTANT_FPS, TimingMode.UNKNOWN}
    assert index.fps == pytest.approx(10.0, abs=0.1)
    assert index.duration_seconds == pytest.approx(1.2, abs=0.05)
    # Uniform cadence within tolerance.
    times = [frame.timestamp_seconds for frame in index]
    assert all(t is not None for t in times)
    deltas = [b - a for a, b in zip(times, times[1:])]
    assert max(deltas) - min(deltas) < 0.02


def test_variable_fps_fixture_with_ffprobe(tmp_path):
    _ffprobe_or_skip()
    # Build a short VFR clip via concat demuxer + mjpeg (works without h264).
    pngs = []
    for i, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]):
        path = tmp_path / f"f{i}.png"
        Image.new("RGB", (160, 96), color).save(path)
        pngs.append(path)
    list_path = tmp_path / "list.txt"
    list_path.write_text(
        "\n".join(
            [
                f"file '{pngs[0]}'",
                "duration 0.05",
                f"file '{pngs[1]}'",
                "duration 0.25",
                f"file '{pngs[2]}'",
                "duration 0.10",
                f"file '{pngs[3]}'",
                "duration 0.40",
                f"file '{pngs[3]}'",
            ]
        ),
        encoding="utf-8",
    )
    video = tmp_path / "vfr.mp4"
    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-vsync",
            "vfr",
            "-c:v",
            "mjpeg",
            "-q:v",
            "5",
            str(video),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0 or not video.is_file():
        pytest.skip(f"Could not create VFR fixture: {completed.stderr[-400:]}")

    index = build_frame_index(video, video_id="vfr")
    assert len(index) >= 4
    assert index.probe_backend == "ffprobe"
    times = [frame.timestamp_seconds for frame in index if frame.timestamp_seconds is not None]
    assert len(times) >= 4
    deltas = [b - a for a, b in zip(times, times[1:]) if b > a]
    assert deltas, "expected positive PTS deltas"
    # Variable spacing should be detectable either via timing_mode or delta spread.
    mid = sorted(deltas)[len(deltas) // 2]
    spread = max(deltas) - min(deltas)
    assert index.timing_mode == TimingMode.VARIABLE_FPS or (mid > 0 and spread / mid > 0.15)
    assert all(
        frame.timestamp_quality in {TimestampQuality.EXACT, TimestampQuality.BEST_EFFORT}
        for frame in index
        if frame.timestamp_seconds is not None
    )


def test_missing_timestamps_marked_estimated_or_unavailable():
    source = FrameSource(video_path="missing.mp4")
    frames = [
        CanonicalFrame(
            frame_id=make_frame_id("x", 0),
            video_id="x",
            frame_index=0,
            pts_seconds=None,
            timestamp_ms=None,
            width=10,
            height=10,
            source=source,
            timestamp_quality=TimestampQuality.UNAVAILABLE,
        ),
        CanonicalFrame(
            frame_id=make_frame_id("x", 1),
            video_id="x",
            frame_index=1,
            pts_seconds=0.1,
            timestamp_ms=100,
            width=10,
            height=10,
            source=source,
            timestamp_quality=TimestampQuality.EXACT,
        ),
        CanonicalFrame(
            frame_id=make_frame_id("x", 2),
            video_id="x",
            frame_index=2,
            pts_seconds=None,
            timestamp_ms=None,
            width=10,
            height=10,
            source=source,
            timestamp_quality=TimestampQuality.UNAVAILABLE,
        ),
    ]
    _fill_missing_estimated_timestamps(frames, fallback_fps=10.0)
    assert frames[0].timestamp_quality == TimestampQuality.ESTIMATED
    assert frames[0].pts_seconds == pytest.approx(0.0, abs=1e-6)
    assert frames[2].timestamp_quality == TimestampQuality.ESTIMATED
    assert frames[2].pts_seconds == pytest.approx(0.2, abs=1e-6)


def test_missing_fps_metadata_uses_pts_or_marks_limitation(tmp_path, monkeypatch):
    video = _write_cfr_mp4(tmp_path / "clip.mp4")

    def fake_opencv_index(path, video_id):
        source = FrameSource(video_path=str(path))
        frames = [
            CanonicalFrame(
                frame_id=make_frame_id(video_id, i),
                video_id=video_id,
                frame_index=i,
                pts_seconds=None,
                timestamp_ms=None,
                width=160,
                height=96,
                source=source,
                timestamp_quality=TimestampQuality.UNAVAILABLE,
            )
            for i in range(3)
        ]
        return FrameIndex(
            video_id=video_id,
            video_path=str(path),
            frames=frames,
            fps=None,
            fps_is_reliable=False,
            timing_mode=TimingMode.UNKNOWN,
            duration_seconds=None,
            width=160,
            height=96,
            probe_backend="opencv",
            limitations=["OpenCV FPS metadata missing or invalid; timestamps unavailable."],
        )

    monkeypatch.setattr("src.video_index.builder.ffprobe_available", lambda bin=None: False)
    monkeypatch.setattr("src.video_index.builder._index_from_opencv", fake_opencv_index)
    index = build_frame_index(video, video_id="nofps")
    assert index.fps is None
    assert all(frame.timestamp_quality == TimestampQuality.UNAVAILABLE for frame in index)
    assert any("FPS" in item or "unavailable" in item.lower() for item in index.limitations)
    with pytest.raises(ValueError, match="invalid frame rate"):
        index.legacy_metadata()


def test_rotation_metadata_recorded(tmp_path):
    _ffprobe_or_skip()
    source = _write_cfr_mp4(tmp_path / "source.mp4")
    rotated = tmp_path / "rotated.mp4"
    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-display_rotation",
            "90",
            "-i",
            str(source),
            "-c",
            "copy",
            str(rotated),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0 or not rotated.is_file():
        pytest.skip(f"Could not create rotated fixture: {completed.stderr[-400:]}")
    index = build_frame_index(rotated, video_id="rot")
    assert index.rotation_degrees % 360 == 90
    assert index.display_width == 96
    assert index.display_height == 160
    assert any("rotation" in item.lower() for item in index.limitations)


def test_frame_retrieval_by_frame_id(tmp_path):
    video = _write_cfr_mp4(tmp_path / "clip.mp4", frames=8)
    index = build_frame_index(video, video_id="ret")
    target = index.by_index(4)
    image = get_frame_bgr(index, target.frame_id)
    assert image.shape[0] == 96
    assert image.shape[1] == 160
    # Green rectangle moves with frame index; sampled x should be near 4*4=16.
    green = image[:, :, 1]
    ys, xs = np.where(green > 200)
    assert xs.size > 0
    assert abs(int(xs.mean()) - 28) < 20


def test_save_load_roundtrip_and_contact_sheet_compatibility(tmp_path, video_bytes):
    video = tmp_path / "clip.mp4"
    video.write_bytes(video_bytes)
    index = build_frame_index(video, video_id="sheet")
    path = save_frame_index(tmp_path / "frame_index.json", index)
    loaded = load_frame_index(path)
    assert len(loaded) == len(index)
    assert loaded.frames[1].frame_id == index.frames[1].frame_id

    from src.video_understanding.contact_sheet import sample_frames

    frames = sample_frames(str(video), 32, frame_index=loaded)
    assert len(frames) == 12
    assert len({timestamp for timestamp, _ in frames}) == 12


def test_inspect_video_additive_metadata(tmp_path, video_bytes):
    video = tmp_path / "clip.mp4"
    video.write_bytes(video_bytes)
    from src.api.services.video_service import inspect_video

    metadata = inspect_video(str(video), video_id="meta", index_path=str(tmp_path / "frame_index.json"))
    for key in ("fps", "frame_count", "width", "height", "duration_seconds"):
        assert key in metadata
    assert metadata["frame_count"] == 12
    assert metadata["width"] == 160
    assert metadata["height"] == 96
    assert metadata["fps"] == pytest.approx(10.0)
    assert metadata["duration_seconds"] == pytest.approx(1.2)
    assert "timing_mode" in metadata
    assert "timestamp_quality_summary" in metadata
    assert Path(metadata["frame_index_path"]).is_file()


def test_upload_persists_frame_index(test_client, video_bytes):
    response = test_client.post(
        "/api/accidents/upload",
        files={"file": ("clip.mp4", video_bytes, "video/mp4")},
        data={"location": "Test junction"},
    )
    assert response.status_code == 201
    record = response.json()
    metadata = record["video_metadata"]
    assert metadata["fps"] == pytest.approx(10.0)
    assert metadata["frame_count"] == 12
    assert metadata["width"] == 160
    assert metadata["height"] == 96
    assert metadata["duration_seconds"] == pytest.approx(1.2)
    assert "timing_mode" in metadata
    index_path = Path(metadata["frame_index_path"])
    assert index_path.is_file()
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert payload["frame_count"] == 12
    assert payload["frames"][0]["frame_id"].endswith(":00000000")
