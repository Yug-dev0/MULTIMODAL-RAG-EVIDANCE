from dataclasses import dataclass
import uuid
from app.linking.scoring_utils import cosine_similarity

PAUSE_NORM_SECONDS = 2.0
BOUNDARY_THRESHOLD = 0.5
MIN_WINDOW_DURATION_SECONDS = 1.0


@dataclass
class SemanticWindow:
    start: float
    end: float
    evidence_unit_ids: list[uuid.UUID]


def _boundary_strength(prev, curr, scene_timestamps: list[float]) -> float:
    sim_drop = 0.0
    if prev.embedding is not None and curr.embedding is not None:
        sim_drop = max(0.0, 1.0 - cosine_similarity(prev.embedding, curr.embedding))

    prev_speaker = getattr(prev, "metadata_json", {}).get("speaker") if hasattr(prev, "metadata_json") else None
    curr_speaker = getattr(curr, "metadata_json", {}).get("speaker") if hasattr(curr, "metadata_json") else None
    speaker_change = 1.0 if prev_speaker and curr_speaker and prev_speaker != curr_speaker else 0.0

    p_end = prev.timestamp_end if prev.timestamp_end is not None else 0.0
    c_start = curr.timestamp_start if curr.timestamp_start is not None else 0.0
    gap = max(0.0, c_start - p_end)
    pause_norm = min(1.0, gap / PAUSE_NORM_SECONDS)

    scene_change = 1.0 if any(p_end <= t <= c_start for t in scene_timestamps) else 0.0
    return 0.40 * sim_drop + 0.25 * speaker_change + 0.20 * scene_change + 0.15 * pause_norm


def segment_into_windows(
    speech_units: list,
    scene_timestamps: list[float] | None = None,
    threshold: float = BOUNDARY_THRESHOLD,
    min_duration: float = MIN_WINDOW_DURATION_SECONDS,
) -> list[SemanticWindow]:
    """Partitions speech units into coherent semantic windows using multi-signal boundary detection."""
    scene_timestamps = scene_timestamps or []
    valid_units = [u for u in speech_units if getattr(u, "timestamp_start", None) is not None]
    ordered = sorted(valid_units, key=lambda u: u.timestamp_start)
    if not ordered:
        return []

    windows: list[SemanticWindow] = []
    current_ids = [ordered[0].id]
    current_start = ordered[0].timestamp_start
    current_end = ordered[0].timestamp_end

    for prev, curr in zip(ordered, ordered[1:]):
        curr_window_duration = (curr.timestamp_start or 0.0) - (current_start or 0.0)
        is_boundary = _boundary_strength(prev, curr, scene_timestamps) >= threshold
        # Only split if current window meets minimum duration threshold to prevent micro-segmentation
        if is_boundary and curr_window_duration >= min_duration:
            windows.append(SemanticWindow(current_start, current_end, current_ids))
            current_ids = [curr.id]
            current_start = curr.timestamp_start
        else:
            current_ids.append(curr.id)
        current_end = curr.timestamp_end

    windows.append(SemanticWindow(current_start, current_end, current_ids))
    return windows
