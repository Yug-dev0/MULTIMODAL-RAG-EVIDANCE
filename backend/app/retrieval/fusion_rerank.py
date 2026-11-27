from dataclasses import dataclass


@dataclass
class RankedItem:
    id: str
    score: float
    superseded: bool = False


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    """Combines multiple ordered ranking lists into aggregated RRF scores.
    
    RRF score formula: sum(1.0 / (k + rank_index + 1))
    """
    scores: dict[str, float] = {}
    for r_list in ranked_lists:
        for rank, item_id in enumerate(r_list):
            scores[item_id] = scores.get(item_id, 0.0) + (1.0 / (k + rank + 1))
    return scores


def fuse_and_rerank(
    *,
    vector_hits: dict,
    graph_hit_ids: set,
    entity_hit_ids: set,
    confidences: dict,
    superseded_by: dict | None = None,
    weights: dict[str, float] | None = None,
    superseded_penalty: float = 0.5,
) -> list[RankedItem]:
    """Fuses multi-path vector, graph traversal, and entity matches with confidence weighting."""
    superseded_by = superseded_by or {}
    w = weights or {"vector": 0.5, "graph": 0.3, "entity": 0.2}
    w_vec = w.get("vector", 0.5)
    w_graph = w.get("graph", 0.3)
    w_ent = w.get("entity", 0.2)

    all_ids = set(vector_hits) | graph_hit_ids | entity_hit_ids
    items = []
    for item_id in all_ids:
        base = (
            w_vec * vector_hits.get(item_id, 0.0)
            + w_graph * (1.0 if item_id in graph_hit_ids else 0.0)
            + w_ent * (1.0 if item_id in entity_hit_ids else 0.0)
        )
        score = base * confidences.get(item_id, 1.0)
        is_superseded = item_id in superseded_by
        if is_superseded:
            score *= superseded_penalty
        items.append(RankedItem(id=item_id, score=score, superseded=is_superseded))
    items.sort(key=lambda r: r.score, reverse=True)
    return items
