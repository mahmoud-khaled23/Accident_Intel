"""VLM video analysis service — wraps src/video_understanding (local Qwen2-VL or hosted vision API).

Provides a single public entry point :func:`analyze_video` that dispatches to
the appropriate backend based on ``settings.video_vlm_api``.  A realistic mock
description is returned when ``settings.vlm_mock`` is ``True``.

Helper functions:
    :func:`backend_info` — expose the active backend without leaking credentials.
    :func:`_compact_tracking_context` — shrink tracking data for hosted APIs.
    :func:`_analysis_prompt` — build the full VLM prompt with optional tracking context.
"""
import json
import logging
from src.video_understanding import backend as video_backend

logger = logging.getLogger(__name__)
_vlm_model = None
_vlm_processor = None
_vlm_model_id = None


_MOCK_DESCRIPTION = """\
Scene Overview: The video shows a two-lane urban road with moderate traffic during daytime. \
A set of traffic lights is visible at an intersection approximately 30 metres ahead. \
Three vehicles are visible at the start of the clip: a white sedan in the left lane, \
a dark hatchback in the right lane, and a motorcycle entering from the right side street.

Chronological Events: At the beginning of the clip the white sedan is travelling at a \
steady speed through the intersection while the traffic light shows green. The dark hatchback \
accelerates from a stationary position at the side of the road and merges into the left lane \
without signalling. Approximately mid-clip the hatchback encroaches on the sedan's path, \
causing the sedan to brake sharply. The motorcycle, which was following the hatchback, \
cannot stop in time and strikes the rear of the sedan.

Incident Evidence: Physical contact between the motorcycle and the sedan is clearly observed \
in the middle section of the clip. The rear bumper of the sedan shows visible displacement \
in the frames immediately following impact. The hatchback performs an abrupt lane-change \
manoeuvre without an indicator signal, which is clearly observed.

Final Observed State: The sedan has come to a stop partially blocking the left lane. The \
motorcycle is stationary behind it, the rider standing beside the vehicle. The hatchback \
has continued out of frame. Other vehicles have slowed and are queuing behind the stopped \
vehicles.

Uncertainties and Limitations: Vehicle licence plates are not legible due to resolution \
constraints. The precise speed of each vehicle before the incident cannot be determined \
from the available frames. The initial position of the motorcycle is partially obscured \
by the hatchback for several frames prior to impact.\
"""
"""Canned scene description returned when ``settings.vlm_mock = True``."""


_HOSTED_ANALYSIS_PROMPT = """You are a cautious traffic-video evidence analyst. Inspect the supplied video frames in time order. Do not assume an accident occurred and do not infer fault, intent, exact speed, or traffic-law violations.

Write a concise report with exactly these headings:
Scene Overview:
Chronological Events:
Incident Evidence:
Final Observed State:
Uncertainties and Limitations:

Report only what is visually supported. For contact, a fall, a traffic signal, or any critical detail that is blurry, hidden, or not captured, say "unclear" rather than guessing. The tracking notes below are only approximate image-space observations; they do not prove contact or speed."""
"""System prompt used for hosted OpenAI-compatible vision APIs."""


def _compact_tracking_context(tracking_data: dict) -> dict:
    """Compress tracking data to fit within a hosted model's vision token budget.

    Limits to 12 vehicles and 5 accident candidates; omits per-frame detail.

    Args:
        tracking_data: Full tracking result dict from the tracking service.

    Returns:
        A minimal dict with ``vehicle_count``, ``duration_seconds``,
        ``vehicles`` (up to 12), and ``candidate_notes`` (up to 5).
    """
    vehicles = []
    for track in tracking_data.get("trajectories", [])[:12]:
        frames = track.get("frames", [])
        vehicles.append({
            "id": track.get("id"),
            "class": track.get("class", "vehicle"),
            "first_seen_s": frames[0].get("timestamp") if frames else None,
            "last_seen_s": frames[-1].get("timestamp") if frames else None,
            "sampled_positions": [
                {"timestamp": frames[index].get("timestamp"), "bbox": frames[index].get("bbox")}
                for index in sorted({0, len(frames) // 2, len(frames) - 1})
            ] if frames else [],
        })
    candidates = []
    for candidate in (tracking_data.get("accident_candidates") or [])[:5]:
        candidates.append({
            "vehicle_ids": candidate.get("vehicle_ids"),
            "overlap_frame": candidate.get("overlap_frame"),
            "evidence": candidate.get("evidence", []),
        })
    return {
        "vehicle_count": tracking_data.get("vehicle_count", len(vehicles)),
        "duration_seconds": tracking_data.get("duration_seconds"),
        "width": tracking_data.get("width"),
        "height": tracking_data.get("height"),
        "vehicles": vehicles,
        "candidate_notes": candidates,
    }


def _analysis_prompt(tracking_data: dict | None, *, compact: bool = False) -> str:
    """Build the VLM analysis prompt, optionally appending tracking observations.

    When ``compact=True`` the hosted-API prompt template is used and tracking
    data is compacted to conserve vision-API token quota.  When ``compact=False``
    the full local-model prompt from ``src/video_understanding/prompts.py`` is used.

    Args:
        tracking_data: Optional tracking result dict. When provided, the
            tracking observations are serialised to JSON and appended.
        compact: Use the compact hosted-API prompt and compacted tracking.

    Returns:
        The complete prompt string ready to send to the VLM.
    """
    from src.video_understanding.prompts import TRAFFIC_ANALYSIS_PROMPT
    from .tracking_service import summarize_tracking

    prompt = _HOSTED_ANALYSIS_PROMPT if compact else TRAFFIC_ANALYSIS_PROMPT
    if tracking_data:
        context = _compact_tracking_context(tracking_data) if compact else summarize_tracking(tracking_data)
        prompt += "\nTracking observations from this video:\n" + json.dumps(context, separators=(",", ":"))
        prompt += ("\nUse these track IDs only when spatial and temporal correspondence is clear. "
                   "Do not infer speed, contact, or fault from bounding-box overlap alone. "
                   "Give timestamps in seconds when supported by the sampled frames.")
    return prompt


def _prepare_shared_sample(video_path: str, accident_id: str, settings, tracking_data: dict | None):
    """Run the provider-independent sampler and materialize selected frames."""
    from pathlib import Path

    from src.video_index import load_or_build_frame_index, sample_and_materialize
    from src.video_index.sampler import sampler_config_from_settings

    video = Path(video_path)
    sibling = video.parent / "frame_index.json"
    index = load_or_build_frame_index(
        video_path,
        index_path=sibling if sibling.is_file() else sibling,
        video_id=str(accident_id),
    )
    config = sampler_config_from_settings(settings)
    sample, materialized = sample_and_materialize(
        index,
        config,
        tracking_data=tracking_data,
    )
    logger.info(
        "Analysis %s: shared sampler strategy=%s selected %s frames",
        accident_id,
        sample.strategy,
        len(sample.frames),
    )
    return sample, materialized


def _analyze_via_openai_api(
    video_path: str,
    settings,
    tracking_data: dict | None = None,
    *,
    accident_id: str = "video",
    sample=None,
    materialized_frames=None,
) -> str:
    """Run video analysis through an OpenAI-compatible hosted vision API.

    Uses the shared sampler for frame selection, then formats contact sheets.
    """
    from src.video_understanding.hosted import analyze_hosted

    if sample is None or materialized_frames is None:
        sample, materialized_frames = _prepare_shared_sample(
            video_path, accident_id, settings, tracking_data
        )
    return analyze_hosted(
        video_path,
        _analysis_prompt(tracking_data, compact=True),
        model=settings.vlm_model,
        api_key=settings.vlm_api_key,
        base_url=settings.vlm_base_url or None,
        n_frames=settings.vlm_n_frames,
        max_images=settings.vlm_max_images,
        max_tokens=settings.vlm_max_tokens,
        extra_params=settings.vlm_extra_params or None,
        materialized_frames=materialized_frames,
        sample_meta=sample.to_dict(),
    )


def backend_info(settings) -> dict:
    """Expose the selected video VLM backend without leaking credentials.

    Args:
        settings: Application settings.

    Returns:
        A dict with ``backend``, ``model``, and ``module`` keys describing
        the active VLM backend.
    """
    backend = "mock" if settings.vlm_mock else video_backend.select_backend(settings.video_vlm_api)
    error = None if backend == "mock" else video_backend.configuration_error(settings, backend)
    return {
        "requested": settings.video_vlm_api,
        "backend": backend,
        "model": None if backend == "mock" else settings.vlm_model if backend == "openai" else settings.vlm_model_id,
        "module": None if backend == "mock" else f"src.video_understanding.{'hosted' if backend == 'openai' else 'analyze_video'}",
        "gpu_available": video_backend.cuda_available(),
        "api_configured": bool(settings.vlm_model.strip() and settings.vlm_api_key.strip()),
        "ready": error is None,
        "error": error,
    }


def analyze_video(video_path: str, accident_id: str, settings, tracking_data: dict | None = None) -> str:
    """Analyse a video using the configured VLM backend.

    Dispatches to the mock, hosted OpenAI-compatible, or local Qwen2-VL
    backend depending on ``settings``.  The local model is loaded lazily and
    cached in module-level variables to avoid reloading on every call.

    Args:
        video_path: Path to the input video file.
        accident_id: Accident identifier used for logging.
        settings: Application settings controlling which backend to use.
        tracking_data: Optional tracking context from the tracking service.
            When provided, a summary is appended to the VLM prompt.

    Returns:
        A multi-paragraph scene description string produced by the VLM.
    """
    if settings.vlm_mock:
        return _MOCK_DESCRIPTION
    info = backend_info(settings)
    if not info["ready"]:
        raise RuntimeError(info["error"])
    logger.info("Analysis %s: running %s with model %s", accident_id, info["module"], info["model"])

    # Shared selection happens once so local and hosted paths see identical frame_ids.
    sample, materialized = _prepare_shared_sample(
        video_path, accident_id, settings, tracking_data
    )

    if info["backend"] == "openai":
        return _analyze_via_openai_api(
            video_path,
            settings,
            tracking_data,
            accident_id=accident_id,
            sample=sample,
            materialized_frames=materialized,
        )

    global _vlm_model, _vlm_processor, _vlm_model_id
    from src.video_understanding.analyze_video import analyze, load_model
    if _vlm_model is None or _vlm_model_id != settings.vlm_model_id:
        # Drop the previous weights before loading a different model on the GPU.
        _vlm_model = _vlm_processor = _vlm_model_id = None
        _vlm_model, _vlm_processor = load_model(settings.vlm_model_id)
        _vlm_model_id = settings.vlm_model_id
    return analyze(
        _vlm_model,
        _vlm_processor,
        video_path,
        _analysis_prompt(tracking_data),
        settings.vlm_n_frames,
        settings.vlm_max_tokens,
        materialized_frames=materialized,
        sample_meta=sample.to_dict(),
    )
