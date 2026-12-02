"""M1 preprocessing benchmark: decode, index, validate, sample, export.

Runs only local preprocessing (no tracking, VLM, RAG, reasoning, paid APIs,
model downloads, or CUDA). Stage definitions mirror the M0 experiment so
numbers can be compared on the *same* video and host:

- ``full_decode``: OpenCV sequential decode of every frame.
- ``frame_index``: :func:`build_frame_index` (ffprobe PTS when available).
- ``validation``: :func:`validate_frame_index` (new in M1).
- ``shared_sampler``: :func:`sample_frame_refs` + :func:`materialize_frames`.
- ``export``: :func:`export_sampled_frames` (new in M1; PNG + manifest).

Usage::

    # Synthetic clip shaped like the M0 video (640x360, 29.97 fps, 210 frames)
    uv run python -m evaluation.video.m1_preprocessing_benchmark \\
        --output-dir evaluation/video/experiments/m1_preprocessing_<YYYYMMDD>

    # Your own (private) video, e.g. the M0 upload, for a like-for-like comparison
    uv run python -m evaluation.video.m1_preprocessing_benchmark --video path/to/video.mp4 \\
        --output-dir evaluation/video/experiments/m1_preprocessing_<YYYYMMDD>_m0video

Private videos are read in place and never copied into the repository.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.video_index import (  # noqa: E402
    SamplerConfig,
    build_frame_index,
    export_sampled_frames,
    materialize_frames,
    sample_frame_refs,
    validate_frame_index,
)

SYNTHETIC_SPEC = {
    "generator": "ffmpeg lavfi testsrc2",
    "width": 640,
    "height": 360,
    "frame_rate": "30000/1001",
    "frames": 210,
    "pix_fmt": "yuv420p",
}


def _make_synthetic(directory: Path) -> tuple[Path, str]:
    """Create the synthetic clip; prefer H.264, fall back to MPEG-4 Part 2."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg is required to generate the synthetic benchmark clip.")
    spec = SYNTHETIC_SPEC
    for codec in ("libx264", "mpeg4"):
        target = directory / f"synthetic_{codec}.mp4"
        command = [
            ffmpeg, "-nostdin", "-v", "error", "-y",
            "-f", "lavfi",
            "-i", f"testsrc2=size={spec['width']}x{spec['height']}:rate={spec['frame_rate']}",
            "-frames:v", str(spec["frames"]),
            "-c:v", codec, "-pix_fmt", spec["pix_fmt"],
        ]
        if codec == "libx264":
            command += ["-preset", "veryfast", "-crf", "23"]
        command.append(str(target))
        completed = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        if completed.returncode == 0 and target.is_file():
            return target, codec
    raise SystemExit("Could not generate a synthetic clip with libx264 or mpeg4.")


def _timed(func: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    result = func()
    return result, time.perf_counter() - start


def _full_decode(path: Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
    finally:
        cap.release()
    return count


def _run_once(video: Path, sample_frames: int, export_dir: Path) -> dict[str, Any]:
    decoded, decode_s = _timed(lambda: _full_decode(video))
    index, index_s = _timed(lambda: build_frame_index(video, video_id="m1-bench"))
    report, validate_s = _timed(lambda: validate_frame_index(index))
    config = SamplerConfig(max_frames=sample_frames, strategy="auto")

    def _sample() -> tuple[Any, int]:
        sample = sample_frame_refs(index, config)
        return sample, len(materialize_frames(index, sample))

    (sample, materialized), sample_s = _timed(_sample)
    shutil.rmtree(export_dir, ignore_errors=True)
    manifest, export_s = _timed(lambda: export_sampled_frames(index, sample, export_dir))
    return {
        "seconds": {
            "full_decode": decode_s,
            "frame_index": index_s,
            "validation": validate_s,
            "shared_sampler": sample_s,
            "export": export_s,
        },
        "frames_decoded_opencv": decoded,
        "index": index,
        "report": report,
        "sample": sample,
        "materialized": materialized,
        "exported": len(manifest.frames),
    }


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--video", type=Path, help="Video to benchmark (default: synthetic clip).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--sample-frames", type=int, default=8)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="m1-bench-") as tmp:
        tmp_dir = Path(tmp)
        if args.video is not None:
            video = args.video.resolve()
            source = {"kind": "user_supplied", "file_name": video.name}
        else:
            video, codec = _make_synthetic(tmp_dir)
            source = {"kind": "synthetic", "encoder": codec, **SYNTHETIC_SPEC}

        # One untimed warm-up so OS file caches and lazy imports do not
        # dominate the first measurement.
        _run_once(video, args.sample_frames, tmp_dir / "warmup")
        runs = [_run_once(video, args.sample_frames, tmp_dir / f"run{i}") for i in range(args.repeats)]

    last = runs[-1]
    index = last["index"]
    stages = list(last["seconds"])
    timings = {stage: [run["seconds"][stage] for run in runs] for stage in stages}
    result = {
        "experiment": "m1_preprocessing",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "measurement_kind": "measured (wall clock, time.perf_counter)",
        "inference": "none — preprocessing only; no tracking/VLM/RAG/reasoning",
        "paid_api_calls": False,
        "model_weight_downloads": False,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or None,
            "cpu_count": __import__("os").cpu_count(),
            "opencv": __import__("cv2").__version__,
            "ffprobe": shutil.which("ffprobe") is not None,
        },
        "source": source,
        "repeats": args.repeats,
        "video": {
            "width": index.width,
            "height": index.height,
            "fps": index.fps,
            "timing_mode": index.timing_mode.value,
            "frames_indexed": len(index),
            "frames_decoded_opencv": last["frames_decoded_opencv"],
            "container_frame_count": index.container_frame_count,
            "duration_seconds": index.duration_seconds,
            "codec_name": index.codec_name,
            "pixel_format": index.pixel_format,
            "probe_backend": index.probe_backend,
            "timestamp_quality_summary": index.timestamp_quality_summary(),
        },
        "validation": last["report"].to_dict(),
        "sampler": {
            "strategy": last["sample"].strategy,
            "selected_frame_ids": last["sample"].frame_ids,
            "materialized_count": last["materialized"],
            "exported_count": last["exported"],
        },
        "seconds_per_run": {stage: [round(v, 4) for v in values] for stage, values in timings.items()},
        "seconds_summary": {stage: _summary(values) for stage, values in timings.items()},
    }
    out_path = args.output_dir / "m1_preprocessing_report.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["seconds_summary"], indent=2))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
