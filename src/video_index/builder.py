"""Build and persist canonical frame indexes."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from statistics import median

from .models import (
    CanonicalFrame,
    FrameIndex,
    FrameSource,
    TimingMode,
    TimestampQuality,
    make_frame_id,
)
from .probe import NoVideoStreamError, ProbeResult, ffprobe_available, probe_video

logger = logging.getLogger(__name__)


def build_frame_index(
    video_path: str | Path,
    *,
    video_id: str | None = None,
    prefer_ffprobe: bool = True,
    ffprobe_bin: str = "ffprobe",
) -> FrameIndex:
    """Build a canonical frame index for ``video_path``.

    Preference order:
    1. ffprobe per-frame PTS / best-effort timestamps when available.
    2. OpenCV sequential decode with estimated timestamps from FPS.

    The original media timeline is preserved: frames are indexed in decode
    order starting at ``frame_index=0``. Pixel buffers are not rewritten for
    rotation; rotation is recorded as metadata only.
    """
    path = Path(video_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    resolved_id = video_id or path.stem

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise ValueError("The video file is empty (0 bytes).")

    probe_error: str | None = None
    if prefer_ffprobe and ffprobe_available(ffprobe_bin):
        try:
            probe = probe_video(str(path), ffprobe_bin=ffprobe_bin)
            if probe.frames:
                index = _index_from_ffprobe(path, resolved_id, probe)
                index.source_file_size_bytes = size_bytes
                return index
            probe_error = "ffprobe returned no frames"
        except NoVideoStreamError as exc:
            # ffprobe read the container and found no video stream: the answer
            # is definitive, so do not retry with OpenCV (on Windows the MSMF
            # backend can block indefinitely on audio-only files).
            raise ValueError(f"The uploaded file is not a readable video. (ffprobe: {exc})") from exc
        except Exception as exc:  # noqa: BLE001 - intentional fallback
            # Messages may reach API clients: never expose server filesystem paths.
            probe_error = " ".join(str(exc).replace(str(path), path.name).split())
            logger.info("ffprobe indexing unavailable for %s: %s", path, exc)

    try:
        index = _index_from_opencv(path, resolved_id)
    except ValueError as exc:
        # Keep the original message (existing callers/tests rely on it) but
        # surface the more specific ffprobe reason when one exists.
        if probe_error:
            raise ValueError(f"{exc} (ffprobe: {probe_error})") from exc
        raise
    index.source_file_size_bytes = size_bytes
    if probe_error:
        index.limitations.append(f"ffprobe unavailable or failed: {probe_error}")
    return index


def save_frame_index(path: str | Path, index: FrameIndex) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(index.to_dict(), indent=2), encoding="utf-8")
    return destination


def load_frame_index(path: str | Path) -> FrameIndex:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return FrameIndex.from_dict(payload)


def load_or_build_frame_index(
    video_path: str | Path,
    index_path: str | Path | None = None,
    *,
    video_id: str | None = None,
) -> FrameIndex:
    if index_path is not None:
        candidate = Path(index_path)
        if candidate.is_file():
            return load_frame_index(candidate)
    index = build_frame_index(video_path, video_id=video_id)
    if index_path is not None:
        save_frame_index(index_path, index)
    return index


def rebase_video_path(index: FrameIndex, video_path: str | Path) -> FrameIndex:
    """Return a copy of ``index`` pointing at a relocated video file."""
    new_path = str(Path(video_path).resolve())
    source = FrameSource(video_path=new_path, retrieval="sequential_index")
    frames = [
        CanonicalFrame(
            frame_id=frame.frame_id,
            video_id=frame.video_id,
            frame_index=frame.frame_index,
            pts_seconds=frame.pts_seconds,
            timestamp_ms=frame.timestamp_ms,
            width=frame.width,
            height=frame.height,
            source=source,
            timestamp_quality=frame.timestamp_quality,
            rotation_degrees=frame.rotation_degrees,
            display_width=frame.display_width,
            display_height=frame.display_height,
        )
        for frame in index.frames
    ]
    return FrameIndex(
        video_id=index.video_id,
        video_path=new_path,
        frames=frames,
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
        pixel_format=index.pixel_format,
        container_format=index.container_format,
        start_time_seconds=index.start_time_seconds,
        container_frame_count=index.container_frame_count,
        stream_index=index.stream_index,
        streams=[dict(item) for item in index.streams],
        timestamps_monotonic=index.timestamps_monotonic,
        decode_warnings=list(index.decode_warnings),
        source_file_size_bytes=index.source_file_size_bytes,
    )


def _index_from_ffprobe(path: Path, video_id: str, probe: ProbeResult) -> FrameIndex:
    stream = probe.stream
    width = stream.width
    height = stream.height
    rotation = stream.rotation_degrees
    source = FrameSource(video_path=str(path), retrieval="sequential_index")

    frames: list[CanonicalFrame] = []
    qualities: list[TimestampQuality] = []
    for frame_index, item in enumerate(probe.frames):
        pts = item.pts_seconds
        quality = TimestampQuality.EXACT
        if pts is None and item.best_effort_seconds is not None:
            pts = item.best_effort_seconds
            quality = TimestampQuality.BEST_EFFORT
        if pts is None:
            quality = TimestampQuality.UNAVAILABLE
        timestamp_ms = None if pts is None else int(round(pts * 1000))
        frame_width = item.width or width
        frame_height = item.height or height
        frames.append(
            CanonicalFrame(
                frame_id=make_frame_id(video_id, frame_index),
                video_id=video_id,
                frame_index=frame_index,
                pts_seconds=pts,
                timestamp_ms=timestamp_ms,
                width=int(frame_width or 0),
                height=int(frame_height or 0),
                source=source,
                timestamp_quality=quality,
                rotation_degrees=rotation,
                display_width=None,
                display_height=None,
            )
        )
        qualities.append(quality)

    # Fill missing timestamps by estimation only when neighboring timeline exists.
    _fill_missing_estimated_timestamps(frames, stream.avg_frame_rate or stream.r_frame_rate)

    fps, fps_reliable = _choose_fps(stream.avg_frame_rate, stream.r_frame_rate, frames)
    timing_mode = _detect_timing_mode(stream.avg_frame_rate, stream.r_frame_rate, frames)
    duration = _duration_seconds(probe, frames, fps)
    display_width, display_height = _display_dims(width, height, rotation)

    limitations: list[str] = []
    if timing_mode == TimingMode.VARIABLE_FPS:
        limitations.append(
            "Variable frame rate detected; use per-frame PTS rather than frame_index/fps."
        )
    if not fps_reliable:
        limitations.append("Container FPS metadata is missing or unreliable.")
    if any(frame.timestamp_quality == TimestampQuality.ESTIMATED for frame in frames):
        limitations.append("One or more timestamps were estimated because PTS was missing.")
    if any(frame.timestamp_quality == TimestampQuality.UNAVAILABLE for frame in frames):
        limitations.append("One or more frames have unavailable timestamps.")
    if rotation:
        limitations.append(
            f"Video reports rotation={rotation}°; pixels are not auto-rotated by the indexer."
        )
    monotonic = _timestamps_monotonic(frames)
    if monotonic is False:
        limitations.append(
            "Frame timestamps repeat or decrease; ordering follows decode order, not PTS."
        )
    if stream.start_time_seconds is not None and abs(stream.start_time_seconds) > 1e-3:
        limitations.append(
            f"Stream starts at {stream.start_time_seconds:.3f}s; timestamps are not shifted to 0."
        )
    if probe.decode_warnings:
        limitations.append(
            f"Decoder reported {len(probe.decode_warnings)} warning/error message(s) "
            "while reading frames; the file may be damaged or incomplete."
        )
    if stream.nb_frames is not None and stream.nb_frames != len(frames):
        limitations.append(
            f"Container declares nb_frames={stream.nb_frames} but {len(frames)} frames were decoded."
        )

    if width <= 0 or height <= 0:
        # Prefer first frame dimensions if stream headers omitted them.
        for frame in frames:
            if frame.width > 0 and frame.height > 0:
                width, height = frame.width, frame.height
                break

    return FrameIndex(
        video_id=video_id,
        video_path=str(path),
        frames=frames,
        fps=fps,
        fps_is_reliable=fps_reliable,
        timing_mode=timing_mode,
        duration_seconds=duration,
        rotation_degrees=rotation,
        width=int(width or 0),
        height=int(height or 0),
        display_width=display_width,
        display_height=display_height,
        codec_name=stream.codec_name,
        probe_backend="ffprobe",
        limitations=limitations,
        pixel_format=stream.pix_fmt,
        container_format=probe.container_format,
        start_time_seconds=stream.start_time_seconds,
        container_frame_count=stream.nb_frames,
        stream_index=stream.stream_index,
        streams=list(probe.streams),
        timestamps_monotonic=monotonic,
        decode_warnings=list(probe.decode_warnings),
    )


def _index_from_opencv(path: Path, video_id: str) -> FrameIndex:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("The uploaded file is not a readable video.")
        fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        rotation = 0
        if hasattr(cv2, "CAP_PROP_ORIENTATION_META"):
            meta = cap.get(cv2.CAP_PROP_ORIENTATION_META)
            if meta and math.isfinite(meta):
                rotation = int(round(meta)) % 360

        fps = fps_raw if math.isfinite(fps_raw) and fps_raw > 0 else None
        source = FrameSource(video_path=str(path), retrieval="sequential_index")
        frames: list[CanonicalFrame] = []
        frame_index = 0
        while True:
            ok, image = cap.read()
            if not ok or image is None:
                break
            if width <= 0 or height <= 0:
                height, width = image.shape[:2]
            if fps is not None:
                pts = frame_index / fps
                quality = TimestampQuality.ESTIMATED
                timestamp_ms = int(round(pts * 1000))
            else:
                pts = None
                quality = TimestampQuality.UNAVAILABLE
                timestamp_ms = None
            frames.append(
                CanonicalFrame(
                    frame_id=make_frame_id(video_id, frame_index),
                    video_id=video_id,
                    frame_index=frame_index,
                    pts_seconds=pts,
                    timestamp_ms=timestamp_ms,
                    width=width,
                    height=height,
                    source=source,
                    timestamp_quality=quality,
                    rotation_degrees=rotation,
                )
            )
            frame_index += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError("The video contains no decodable frames.")

    limitations = [
        "Timestamps estimated via OpenCV frame_index/fps (no ffprobe PTS).",
    ]
    if fps is None:
        limitations.append("OpenCV FPS metadata missing or invalid; timestamps unavailable.")
    if reported_count and reported_count != len(frames):
        limitations.append(
            f"OpenCV reported frame_count={reported_count} but decoded {len(frames)} frames."
        )
    if rotation:
        limitations.append(
            f"Video reports rotation={rotation}°; pixels are not auto-rotated by the indexer."
        )

    duration = None
    if fps is not None:
        duration = len(frames) / fps
    display_width, display_height = _display_dims(width, height, rotation)
    return FrameIndex(
        video_id=video_id,
        video_path=str(path),
        frames=frames,
        fps=fps,
        fps_is_reliable=False,
        timing_mode=TimingMode.CONSTANT_FPS if fps is not None else TimingMode.UNKNOWN,
        duration_seconds=duration,
        rotation_degrees=rotation,
        width=width,
        height=height,
        display_width=display_width,
        display_height=display_height,
        codec_name=_opencv_codec_name(fourcc),
        probe_backend="opencv",
        limitations=limitations,
        container_frame_count=reported_count if reported_count > 0 else None,
        timestamps_monotonic=_timestamps_monotonic(frames),
    )


def _fill_missing_estimated_timestamps(
    frames: list[CanonicalFrame],
    fallback_fps: float | None,
) -> None:
    """Replace UNAVAILABLE entries with estimates when a cadence is known."""
    deltas = []
    for previous, current in zip(frames, frames[1:]):
        if previous.pts_seconds is None or current.pts_seconds is None:
            continue
        delta = current.pts_seconds - previous.pts_seconds
        if delta > 0:
            deltas.append(delta)
    step = median(deltas) if deltas else (1.0 / fallback_fps if fallback_fps and fallback_fps > 0 else None)
    if step is None:
        return

    # Forward fill from known anchors.
    last_pts = None
    last_index = None
    for offset, frame in enumerate(frames):
        if frame.pts_seconds is not None:
            last_pts = frame.pts_seconds
            last_index = frame.frame_index
            continue
        if last_pts is None or last_index is None:
            continue
        estimated = last_pts + step * (frame.frame_index - last_index)
        frames[offset] = CanonicalFrame(
            frame_id=frame.frame_id,
            video_id=frame.video_id,
            frame_index=frame.frame_index,
            pts_seconds=estimated,
            timestamp_ms=int(round(estimated * 1000)),
            width=frame.width,
            height=frame.height,
            source=frame.source,
            timestamp_quality=TimestampQuality.ESTIMATED,
            rotation_degrees=frame.rotation_degrees,
            display_width=frame.display_width,
            display_height=frame.display_height,
        )

    # Backward fill leading gaps from the first known timestamp.
    first_known = next((frame for frame in frames if frame.pts_seconds is not None), None)
    if first_known is None:
        # Pure estimation from FPS if absolutely nothing else exists.
        if fallback_fps and fallback_fps > 0:
            for offset, frame in enumerate(frames):
                estimated = frame.frame_index / fallback_fps
                frames[offset] = CanonicalFrame(
                    frame_id=frame.frame_id,
                    video_id=frame.video_id,
                    frame_index=frame.frame_index,
                    pts_seconds=estimated,
                    timestamp_ms=int(round(estimated * 1000)),
                    width=frame.width,
                    height=frame.height,
                    source=frame.source,
                    timestamp_quality=TimestampQuality.ESTIMATED,
                    rotation_degrees=frame.rotation_degrees,
                    display_width=frame.display_width,
                    display_height=frame.display_height,
                )
        return

    for offset, frame in enumerate(frames):
        if frame.pts_seconds is not None:
            break
        estimated = first_known.pts_seconds - step * (first_known.frame_index - frame.frame_index)
        frames[offset] = CanonicalFrame(
            frame_id=frame.frame_id,
            video_id=frame.video_id,
            frame_index=frame.frame_index,
            pts_seconds=estimated,
            timestamp_ms=int(round(estimated * 1000)),
            width=frame.width,
            height=frame.height,
            source=frame.source,
            timestamp_quality=TimestampQuality.ESTIMATED,
            rotation_degrees=frame.rotation_degrees,
            display_width=frame.display_width,
            display_height=frame.display_height,
        )


def _choose_fps(
    avg_fps: float | None,
    r_fps: float | None,
    frames: list[CanonicalFrame],
) -> tuple[float | None, bool]:
    if avg_fps and avg_fps > 0 and r_fps and r_fps > 0:
        if abs(avg_fps - r_fps) / max(avg_fps, r_fps) <= 0.02:
            return avg_fps, True
        # VFR: keep avg as a descriptive rate, mark unreliable for index/fps math.
        return avg_fps, False
    if avg_fps and avg_fps > 0:
        return avg_fps, True
    if r_fps and r_fps > 0:
        return r_fps, True
    deltas = [
        current.pts_seconds - previous.pts_seconds
        for previous, current in zip(frames, frames[1:])
        if previous.pts_seconds is not None
        and current.pts_seconds is not None
        and current.pts_seconds > previous.pts_seconds
    ]
    if deltas:
        step = median(deltas)
        if step > 0:
            return 1.0 / step, False
    return None, False


def _detect_timing_mode(
    avg_fps: float | None,
    r_fps: float | None,
    frames: list[CanonicalFrame],
) -> TimingMode:
    if avg_fps and r_fps and avg_fps > 0 and r_fps > 0:
        if abs(avg_fps - r_fps) / max(avg_fps, r_fps) > 0.02:
            return TimingMode.VARIABLE_FPS
    deltas = [
        current.pts_seconds - previous.pts_seconds
        for previous, current in zip(frames, frames[1:])
        if previous.pts_seconds is not None
        and current.pts_seconds is not None
        and current.pts_seconds >= previous.pts_seconds
    ]
    positive = [delta for delta in deltas if delta > 0]
    if len(positive) >= 3:
        mid = median(positive)
        if mid > 0:
            spread = max(positive) - min(positive)
            if spread / mid > 0.15:
                return TimingMode.VARIABLE_FPS
            return TimingMode.CONSTANT_FPS
    if avg_fps or r_fps:
        return TimingMode.CONSTANT_FPS
    return TimingMode.UNKNOWN


def _duration_seconds(
    probe: ProbeResult,
    frames: list[CanonicalFrame],
    fps: float | None,
) -> float | None:
    if probe.format_duration_seconds and probe.format_duration_seconds > 0:
        return probe.format_duration_seconds
    if probe.stream.duration_seconds and probe.stream.duration_seconds > 0:
        return probe.stream.duration_seconds
    known = [frame.pts_seconds for frame in frames if frame.pts_seconds is not None]
    if known:
        last = max(known)
        if fps and fps > 0:
            return last + (1.0 / fps)
        if len(known) >= 2:
            return last + max(1e-6, (known[-1] - known[0]) / max(1, len(known) - 1))
        return last
    if fps and fps > 0 and frames:
        return len(frames) / fps
    return None


def _timestamps_monotonic(frames: list[CanonicalFrame]) -> bool | None:
    """True if known timestamps strictly increase in index order.

    Returns None when fewer than two frames carry timestamps.
    """
    known = [frame.timestamp_seconds for frame in frames if frame.timestamp_seconds is not None]
    if len(known) < 2:
        return None
    return all(later > earlier for earlier, later in zip(known, known[1:]))


def _opencv_codec_name(fourcc: int) -> str | None:
    if fourcc <= 0:
        return None
    text = "".join(chr((fourcc >> (8 * shift)) & 0xFF) for shift in range(4)).strip("\x00 ")
    if not text or not text.isprintable():
        return None
    return text.lower()


def _display_dims(width: int, height: int, rotation: int) -> tuple[int | None, int | None]:
    if width <= 0 or height <= 0:
        return None, None
    if abs(rotation) % 180 == 90:
        return height, width
    return width, height
