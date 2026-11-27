from app.retrieval.fusion_rerank import fuse_and_rerank, reciprocal_rank_fusion


def test_fuse_and_rerank_orders_by_weighted_score():
    ranked = fuse_and_rerank(
        vector_hits={"a": 0.9, "b": 0.3},
        graph_hit_ids={"b"},
        entity_hit_ids={"a", "b"},
        confidences={"a": 1.0, "b": 1.0},
    )
    ids = [r.id for r in ranked]
    assert set(ids) == {"a", "b"}
    assert ranked[0].score >= ranked[1].score


def test_fuse_and_rerank_downweights_superseded_evidence():
    ranked = fuse_and_rerank(
        vector_hits={"old": 0.9, "new": 0.9},
        graph_hit_ids=set(), entity_hit_ids=set(),
        confidences={"old": 1.0, "new": 1.0},
        superseded_by={"old": "new"},
    )
    old_item = next(r for r in ranked if r.id == "old")
    new_item = next(r for r in ranked if r.id == "new")
    assert old_item.superseded is True
    assert old_item.score < new_item.score


def test_reciprocal_rank_fusion_scoring():
    list1 = ["doc_a", "doc_b", "doc_c"]
    list2 = ["doc_b", "doc_a", "doc_d"]
    rrf_scores = reciprocal_rank_fusion([list1, list2], k=60)
    assert "doc_a" in rrf_scores
    assert "doc_b" in rrf_scores
    # doc_a: rank 0 in list1, rank 1 in list2 => 1/61 + 1/62
    # doc_b: rank 1 in list1, rank 0 in list2 => 1/62 + 1/61
    assert abs(rrf_scores["doc_a"] - rrf_scores["doc_b"]) < 1e-9
    assert rrf_scores["doc_a"] > rrf_scores["doc_c"]
