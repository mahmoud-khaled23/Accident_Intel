"""OpenAI-compatible hosted vision analysis of shared sampled frames."""
from __future__ import annotations

import base64
import io
import math
from typing import Sequence


def analyze_hosted(
    video_path: str,
    prompt: str,
    *,
    model: str,
    api_key: str,
    base_url: str | None = None,
    n_frames: int = 16,
    max_images: int = 3,
    max_tokens: int = 1400,
    extra_params: dict | None = None,
    materialized_frames: Sequence | None = None,
    sample_meta: dict | None = None,
) -> str:
    """Format already-selected frames into contact sheets and call a vision model.

    When ``materialized_frames`` is provided, this function does **not** sample.
    Sampling must happen in the shared sampler before calling this adapter.
    """
    import openai
    if max_images < 1 or n_frames < 1 or max_tokens < 1:
        raise ValueError("Frame, image, and token limits must be positive.")

    if __package__:
        from .contact_sheet import make_sheet
        from .prompts import SYSTEM_PROMPT
    else:
        from contact_sheet import make_sheet
        from prompts import SYSTEM_PROMPT

    if not model:
        raise RuntimeError("Set VLM_MODEL to a vision-capable model for VIDEO_VLM_API=openai.")
    if not api_key:
        raise RuntimeError("Set VLM_API_KEY for the hosted visual model.")

    if materialized_frames is None:
        raise RuntimeError(
            "hosted.analyze_hosted requires shared-sampler materialized_frames; "
            "provider-side sampling is disabled."
        )
    if not materialized_frames:
        raise RuntimeError("No frames could be extracted from this video.")

    frames = []
    for item in materialized_frames:
        ref = item.ref
        # Keep unavailable timestamps explicit; do not invent seconds.
        frames.append((ref.timestamp_seconds, item.image.copy(), ref))

    selection_note = ""
    if sample_meta:
        selection_note = (
            "\nShared sampler selection (heuristic candidate windows are not confirmed collisions): "
            + str(sample_meta.get("frame_ids", []))
        )

    content = [
        {
            "type": "text",
            "text": (
                prompt
                + selection_note
                + "\nImages may be contact sheets: read panels left-to-right, top-to-bottom. "
                "Each panel is a different time, labelled in seconds; they are not simultaneous objects."
            ),
        }
    ]
    def _format_ts(ts: float | None) -> str:
        return "unavailable" if ts is None else f"{ts:.3f} seconds"

    group_size = math.ceil(len(frames) / max_images)
    for offset in range(0, len(frames), group_size):
        group = frames[offset : offset + group_size]
        if len(group) == 1:
            ts, picture, ref = group[0]
            picture.thumbnail((384, 384))
            caption = (
                f"Frame at {_format_ts(ts)} | frame_id={ref.frame_id} | "
                f"quality={ref.timestamp_quality.value} | reason={ref.reason}"
            )
        else:
            # Contact-sheet labels need a numeric stand-in for layout only when
            # timestamp is unavailable; the caption text stays explicit.
            sheet_frames = [
                (0.0 if ts is None else ts, picture) for ts, picture, _ref in group
            ]
            picture = make_sheet(
                sheet_frames,
                cols=math.ceil(math.sqrt(len(sheet_frames))),
                thumb_w=192,
                thumb_h=108,
            )
            caption = "Video frames at " + ", ".join(
                f"{_format_ts(ts)} ({ref.frame_id})" for ts, _picture, ref in group
            )
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG", quality=85)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        content.append({"type": "text", "text": caption})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})

    with openai.OpenAI(
        api_key=api_key,
        base_url=base_url or None,
        timeout=180.0,
        max_retries=1,
    ) as client:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            max_tokens=max_tokens,
            extra_body=extra_params or None,
        )
    try:
        from src.api.model_cost.usage import record_usage  # noqa: PLC0415
        usage = getattr(response, "usage", None)
        if usage is not None:
            record_usage(
                model_id=model,
                stage="vlm_hosted",
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
            )
        else:
            record_usage(
                model_id=model,
                stage="vlm_hosted",
                prompt_tokens=0,
                completion_tokens=0,
            )
    except Exception as exc:
        import logging  # noqa: PLC0415
        logging.getLogger(__name__).warning(
            "model_cost: instrumentation skipped: %s", exc
        )
    return response.choices[0].message.content or ""
