from app.extraction.embeddings import embed_texts
from app.linking.scoring_utils import cosine_similarity
from app.storage.repository import list_entities, persist_entity

DEFAULT_CANONICAL_ALIASES: dict[str, str] = {
    "pg": "PostgreSQL",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "redis": "Redis",
    "kvs": "Key-Value Store",
    "key-value store": "Key-Value Store",
    "memcache": "Memcached",
    "memcached": "Memcached",
    "db": "Database",
    "database": "Database",
    "rdbms": "Relational Database",
    "nosql": "NoSQL Database",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "mit 6.824": "MIT 6.824",
    "distributed systems": "Distributed Systems",
    "rag": "Retrieval-Augmented Generation",
    "llm": "Large Language Model",
    "asr": "Automatic Speech Recognition",
    "ocr": "Optical Character Recognition",
}


async def resolve_entity(session, mention_text: str, mention_type: str, threshold: float = 0.85):
    """Resolves an entity mention using alias dictionary, embedding match, or creates new entity."""
    raw_clean = mention_text.strip()
    normalized = raw_clean.lower()
    canonical_target = DEFAULT_CANONICAL_ALIASES.get(normalized)

    existing = await list_entities(session)
    for entity in existing:
        entity_canonical_norm = entity.canonical_name.strip().lower()
        if normalized == entity_canonical_norm:
            return entity
        if canonical_target and entity_canonical_norm == canonical_target.lower():
            if raw_clean not in entity.aliases:
                entity.aliases = entity.aliases + [raw_clean]
            return entity
        if normalized in (a.strip().lower() for a in entity.aliases):
            return entity

    candidates_with_embedding = [e for e in existing if e.embedding is not None]
    if candidates_with_embedding:
        mention_embedding = (await embed_texts([mention_text]))[0]
        best_entity, best_similarity = None, 0.0
        for entity in candidates_with_embedding:
            similarity = cosine_similarity(mention_embedding, entity.embedding)
            if similarity > best_similarity:
                best_entity, best_similarity = entity, similarity
        if best_entity is not None and best_similarity >= threshold:
            if raw_clean not in best_entity.aliases:
                best_entity.aliases = best_entity.aliases + [raw_clean]
            return best_entity

    created_name = canonical_target if canonical_target else raw_clean
    aliases = [raw_clean] if canonical_target and canonical_target.lower() != normalized else []
    return await persist_entity(session, canonical_name=created_name, entity_type=mention_type, aliases=aliases)
