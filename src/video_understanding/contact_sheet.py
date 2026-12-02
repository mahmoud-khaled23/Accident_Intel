#!/usr/bin/env python3
"""Build a contact sheet of evenly sampled video frames (for visual inspection).

Example:
    python contact_sheet.py --video trimmed.mp4 --n-frames 32 -o sheet.png
"""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw


def sample_frames(video_path: str, n_frames: int, frame_index=None):
    """Extract evenly spaced frames using the shared canonical sampler.

    Returns the legacy ``(timestamp_seconds, PIL.Image)`` tuples expected by
    existing callers. Retrieval failures raise instead of being skipped.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be at least 1")

    from src.video_index import load_or_build_frame_index
    from src.video_index.sampler import (
        FrameRetrievalError,
        SamplerConfig,
        materialize_frames,
        sample_frame_refs,
    )

    video = Path(video_path)
    sibling_index = video.parent / "frame_index.json"
    index = frame_index or load_or_build_frame_index(
        video,
        index_path=sibling_index if sibling_index.is_file() else None,
        video_id=video.stem,
    )
    if len(index) <= 0:
        raise ValueError("Could not read video.")

    config = SamplerConfig(
        max_frames=min(n_frames, len(index)),
        strategy="uniform",
        min_uniform_frames=1,
        min_uniform_coverage=1.0,
    )
    sample = sample_frame_refs(index, config)
    try:
        materialized = materialize_frames(index, sample)
    except FrameRetrievalError as exc:
        raise ValueError(str(exc)) from exc

    frames = []
    for item in materialized:
        timestamp = item.ref.timestamp_seconds
        if timestamp is None:
            fps = index.fps or 0.0
            if not (fps > 0):
                raise ValueError(
                    f"Selected frame {item.ref.frame_id} has unavailable timestamp "
                    "and FPS metadata is missing."
                )
            timestamp = item.ref.frame_index / fps
        frames.append((timestamp, item.image))
    return frames


def make_sheet(frames, cols=4, thumb_w=320, thumb_h=190, label_h=25):
    """Assemble a grid of thumbnail images into a single contact sheet."""
    rows = math.ceil(len(frames) / cols)
    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (ts, frame) in enumerate(frames):
        x = (i % cols) * thumb_w
        y = (i // cols) * (thumb_h + label_h)
        frame.thumbnail((thumb_w, thumb_h))
        sheet.paste(frame, (x, y))
        draw.text((x + 5, y + thumb_h + 3), f"Frame {i + 1} | {ts:.2f}s", fill="black")
    return sheet


def main():
    """Parse CLI arguments, build the contact sheet, and save it to disk."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--n-frames", type=int, default=32)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("-o", "--output", default="contact_sheet.png")
    args = p.parse_args()

    sheet = make_sheet(sample_frames(args.video, args.n_frames), cols=args.cols)
    sheet.save(args.output)
    print(f"Saved contact sheet to {args.output}")


if __name__ == "__main__":
    main()
