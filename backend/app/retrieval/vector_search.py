import re
import unicodedata
from sqlalchemy import select, func
from app.storage.models import EvidenceUnit, KnowledgeEvent

# Transcript segmentation emits stubs -- single tokens like "AI." or "Okay." --
# that carry almost no meaning but embed very close to any short question, so
# they outranked substantive passages and filled the top of every result list.
# A unit this short can't support a claim regardless of its score. Deliberately
# low: terse-but-real evidence ("Revenue: $4.2M") must still survive, so this
# only excludes what is unusable by any reading.
MIN_EVIDENCE_CHARS = 10


def normalize_query_text(query: str) -> str:
    """Normalizes query text: strips extra whitespace, normalizes unicode, and cleans stubs."""
    if not query:
        return ""
    normalized = unicodedata.normalize("NFKC", query.strip())
    # Collapse multiple whitespaces and control characters
    return re.sub(r"\s+", " ", normalized)


async def vector_search_evidence(
    session,
    query_embedding: list[float],
    top_k: int = 10,
    allowed_source_ids: list | None = None,
):
    """Executes pgvector cosine distance search over EvidenceUnit records."""
    if allowed_source_ids is not None and len(allowed_source_ids) == 0:
        return []

    distance = EvidenceUnit.embedding.cosine_distance(query_embedding)
    stmt = select(EvidenceUnit, distance.label("distance")).where(
        EvidenceUnit.embedding.is_not(None),
        func.length(func.trim(EvidenceUnit.content_text)) >= MIN_EVIDENCE_CHARS,
    )
    if allowed_source_ids is not None:
        stmt = stmt.where(EvidenceUnit.source_id.in_(allowed_source_ids))
    stmt = stmt.order_by(distance).limit(max(1, top_k))
    result = await session.execute(stmt)
    return [(row.EvidenceUnit, max(0.0, min(1.0, 1.0 - float(row.distance)))) for row in result]


async def vector_search_events(
    session,
    query_embedding: list[float],
    top_k: int = 10,
    allowed_source_ids: list | None = None,
):
    """Executes pgvector cosine distance search over KnowledgeEvent records."""
    if allowed_source_ids is not None and len(allowed_source_ids) == 0:
        return []

    distance = KnowledgeEvent.embedding.cosine_distance(query_embedding)
    stmt = select(KnowledgeEvent, distance.label("distance")).where(KnowledgeEvent.embedding.is_not(None))
    if allowed_source_ids is not None:
        # An event has no source_id of its own -- scope it via its member
        # evidence units instead, so cross-topic events can't surface either.
        scoped_event_ids = select(EvidenceUnit.event_id).where(
            EvidenceUnit.source_id.in_(allowed_source_ids), EvidenceUnit.event_id.is_not(None)
        )
        stmt = stmt.where(KnowledgeEvent.id.in_(scoped_event_ids))
    stmt = stmt.order_by(distance).limit(max(1, top_k))
    result = await session.execute(stmt)
    return [(row.KnowledgeEvent, max(0.0, min(1.0, 1.0 - float(row.distance)))) for row in result]
