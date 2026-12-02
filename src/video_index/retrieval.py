"""Retrieve decoded frame images by canonical frame ID or index."""

from __future__ import annotations

from pathlib import Path

from .models import CanonicalFrame, FrameIndex


def get_frame_bgr(index: FrameIndex, frame_id: str):
    """Return a BGR ``numpy`` image for ``frame_id``.

    Uses sequential OpenCV decode to the requested ``frame_index``. This avoids
    relying on inaccurate ``CAP_PROP_POS_FRAMES`` seeks for the canonical path.
    """
    frame = index.get(frame_id)
    return get_frame_bgr_by_index(index, frame.frame_index)


def get_frame_bgr_by_index(index: FrameIndex, frame_index: int):
    import cv2
    import numpy as np

    frame = index.by_index(frame_index)
    path = Path(frame.source.video_path)
    if not path.is_file():
        # Fall back to index-level path if per-frame source was relocated.
        path = Path(index.video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found for frame retrieval: {path}")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for frame retrieval: {path}")
        current = 0
        image = None
        while current <= frame.frame_index:
            ok, image = cap.read()
            if not ok or image is None:
                raise RuntimeError(
                    f"Could not decode frame_index={frame.frame_index} from {path}"
                )
            if current == frame.frame_index:
                break
            current += 1
        assert image is not None
        return np.asarray(image)
    finally:
        cap.release()


def get_canonical_frame(index: FrameIndex, frame_id: str) -> CanonicalFrame:
    return index.get(frame_id)
