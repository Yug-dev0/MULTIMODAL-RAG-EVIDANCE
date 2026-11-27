import logging
from sqlalchemy import text
from app.storage.db import get_session
from app.storage.graph import get_driver

logger = logging.getLogger(__name__)


async def check_postgres_connection() -> dict:
    """Verifies PostgreSQL connectivity and returns diagnostic info."""
    try:
        async with get_session() as session:
            result = await session.execute(text("SELECT 1"))
            val = result.scalar()
            return {"status": "healthy" if val == 1 else "unhealthy", "connected": True}
    except Exception as exc:
        logger.warning("Postgres health check failed: %s", exc)
        return {"status": "unhealthy", "connected": False, "error": str(exc)}


async def check_neo4j_connection() -> dict:
    """Verifies Neo4j graph database connectivity."""
    driver = None
    try:
        driver = get_driver()
        async with driver.session() as session:
            result = await session.run("RETURN 1 AS val")
            record = await result.single()
            is_ok = record is not None and record["val"] == 1
            return {"status": "healthy" if is_ok else "unhealthy", "connected": is_ok}
    except Exception as exc:
        logger.warning("Neo4j health check failed: %s", exc)
        return {"status": "unhealthy", "connected": False, "error": str(exc)}
    finally:
        if driver is not None:
            await driver.close()


async def check_all_datastores() -> dict:
    """Aggregates health diagnostics across all persistence systems."""
    pg_health = await check_postgres_connection()
    neo4j_health = await check_neo4j_connection()
    overall = "healthy" if (pg_health.get("connected") and neo4j_health.get("connected")) else "degraded"
    return {
        "status": overall,
        "postgres": pg_health,
        "neo4j": neo4j_health,
    }
