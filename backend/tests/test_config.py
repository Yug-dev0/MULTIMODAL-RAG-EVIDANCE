from app.config import AppSettings, get_settings


def test_app_settings_defaults():
    settings = get_settings()
    assert isinstance(settings, AppSettings)
    assert settings.embedding_dim == 1536
    assert "postgresql" in settings.postgres_url
    assert "bolt://" in settings.neo4j_uri


def test_app_settings_override():
    settings = AppSettings(
        POSTGRES_URL="postgresql+asyncpg://test:test@localhost:5432/test",
        FIREBASE_AUTH_MOCK=False,
    )
    assert "test:test" in settings.postgres_url
    assert settings.firebase_auth_mock is False
