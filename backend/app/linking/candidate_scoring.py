from app.linking.scoring_utils import cosine_similarity


def _mean_embedding(units) -> list[float]:
    if not units or not units[0].embedding:
        return []
    dim = len(units[0].embedding)
    sums = [0.0] * dim
    for u in units:
        for i, v in enumerate(u.embedding):
            sums[i] += v
    return [s / len(units) for s in sums]


def _keyword_overlap(text_a: str, text_b: str) -> float:
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def _timestamp_proximity(window_units, candidate, norm: float) -> float:
    if candidate.timestamp_start is None:
        return 0.0
    valid_starts = [u.timestamp_start for u in window_units if u.timestamp_start is not None]
    valid_ends = [u.timestamp_end for u in window_units if u.timestamp_end is not None]
    if not valid_starts or not valid_ends:
        return 0.0
    start = min(valid_starts)
    end = max(valid_ends)
    t = candidate.timestamp_start
    distance = 0.0 if start <= t <= end else min(abs(t - start), abs(t - end))
    return 1.0 - min(1.0, distance / norm)


def score_candidates(
    window_units,
    candidates,
    top_k: int = 3,
    timestamp_norm: float = 15.0,
    weights: tuple[float, float, float] = (0.35, 0.30, 0.35),
    min_score_threshold: float = 0.0,
):
    """Calculates multi-signal alignment scores (time proximity, word overlap, semantic embedding)."""
    if not window_units or not candidates:
        return []

    window_text = " ".join(u.content_text for u in window_units)
    window_embedding = _mean_embedding(window_units)
    w_time, w_kw, w_emb = weights
    scored = []

    for candidate in candidates:
        proximity = _timestamp_proximity(window_units, candidate, timestamp_norm)
        overlap = _keyword_overlap(window_text, candidate.content_text)
        emb_sim = (
            cosine_similarity(window_embedding, candidate.embedding)
            if window_embedding and candidate.embedding
            else 0.0
        )
        score = (w_time * proximity) + (w_kw * overlap) + (w_emb * emb_sim)
        if score >= min_score_threshold:
            scored.append((candidate, score))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_k]
