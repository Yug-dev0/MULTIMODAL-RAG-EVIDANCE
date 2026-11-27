from app.extraction.ner import extract_entities
from app.linking.entity_resolution import resolve_entity


async def entities_for_query(session, query_text: str) -> list:
    """Extracts entities from the user query and resolves each to canonical IDs."""
    if not query_text or not query_text.strip():
        return []
    mentions = await extract_entities(query_text)
    return [await resolve_entity(session, m.text, m.entity_type) for m in mentions]


async def evidence_linked_to_entities(driver, entity_ids: list) -> list[str]:
    """Finds evidence units that directly mention the specified entities."""
    if not entity_ids:
        return []
    async with driver.session() as session:
        result = await session.run(
            "MATCH (v:EvidenceUnit)-[:MENTIONS]->(e:Entity) WHERE e.id IN $ids RETURN DISTINCT v.id AS id",
            ids=[str(i) for i in entity_ids],
        )
        return [record["id"] async for record in result]


async def graph_expand(
    driver,
    seed_ids: list[str],
    hops: int = 2,
    edge_types: list[str] | None = None,
) -> list[str]:
    """Expands seed node IDs across the Neo4j graph within the specified hop radius."""
    if not seed_ids:
        return []
    safe_hops = max(1, min(4, int(hops)))
    rel_filter = ""
    if edge_types:
        safe_types = "|".join(f":`{t.upper()}`" for t in edge_types if t.isalnum() or "_" in t)
        if safe_types:
            rel_filter = f"[{safe_types}*1..{safe_hops}]"

    if not rel_filter:
        rel_filter = f"[*1..{safe_hops}]"

    query = (
        f"MATCH (start) WHERE start.id IN $ids "
        f"MATCH (start)-{rel_filter}-(connected) "
        f"RETURN DISTINCT connected.id AS id"
    )
    async with driver.session() as session:
        result = await session.run(query, ids=[str(i) for i in seed_ids])
        return [record["id"] async for record in result]
