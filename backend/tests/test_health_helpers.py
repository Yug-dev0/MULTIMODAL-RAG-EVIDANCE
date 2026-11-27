from unittest.mock import patch, AsyncMock, MagicMock
from app.storage.health import check_postgres_connection, check_neo4j_connection, check_all_datastores


async def test_check_postgres_connection_success():
    mock_session = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalar.return_value = 1
    mock_session.execute = AsyncMock(return_value=mock_result)

    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_session
    mock_cm.__aexit__.return_value = None

    with patch("app.storage.health.get_session", return_value=mock_cm):
        res = await check_postgres_connection()
        assert res["status"] == "healthy"
        assert res["connected"] is True


async def test_check_postgres_connection_failure():
    with patch("app.storage.health.get_session", side_effect=Exception("DB unreachable")):
        res = await check_postgres_connection()
        assert res["status"] == "unhealthy"
        assert res["connected"] is False
        assert "DB unreachable" in res["error"]


async def test_check_neo4j_connection_success():
    mock_driver = MagicMock()
    mock_driver.close = AsyncMock()
    mock_session = AsyncMock()
    mock_result = MagicMock()
    mock_result.single = AsyncMock(return_value={"val": 1})
    mock_session.run = AsyncMock(return_value=mock_result)

    mock_cm = AsyncMock()
    mock_cm.__aenter__.return_value = mock_session
    mock_cm.__aexit__.return_value = None
    mock_driver.session = MagicMock(return_value=mock_cm)

    with patch("app.storage.health.get_driver", return_value=mock_driver):
        res = await check_neo4j_connection()
        assert res["status"] == "healthy"
        assert res["connected"] is True


async def test_check_all_datastores_aggregation():
    with (
        patch("app.storage.health.check_postgres_connection", new=AsyncMock(return_value={"connected": True})),
        patch("app.storage.health.check_neo4j_connection", new=AsyncMock(return_value={"connected": False})),
    ):
        res = await check_all_datastores()
        assert res["status"] == "degraded"
        assert res["postgres"]["connected"] is True
        assert res["neo4j"]["connected"] is False
