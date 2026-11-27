import os
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Centralized, type-safe settings for Multimodal RAG backend."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env", "../../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database connections
    postgres_url: str = Field(
        default="postgresql+asyncpg://ragdb:ragdb@localhost:5432/ragdb",
        alias="POSTGRES_URL",
    )
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="ragdb_neo4j", alias="NEO4J_PASSWORD")

    # Storage paths
    media_storage_dir: str = Field(default="./data/media", alias="MEDIA_STORAGE_DIR")

    # External AI providers
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    hf_token: str = Field(default="", alias="HF_TOKEN")

    # Firebase Authentication
    firebase_auth_mock: bool = Field(default=True, alias="FIREBASE_AUTH_MOCK")
    firebase_project_id: str = Field(default="", alias="FIREBASE_PROJECT_ID")
    firebase_service_account_json: str = Field(
        default="", alias="FIREBASE_SERVICE_ACCOUNT_JSON"
    )

    # Models & Embeddings
    embedding_dim: int = 1536
    whisper_model_size: str = Field(default="small", alias="WHISPER_MODEL_SIZE")
    whisper_device: str = Field(default="cpu", alias="WHISPER_DEVICE")

    # Server configuration
    api_title: str = "Multimodal Evidence Console"
    api_version: str = "1.0.0"
    cors_origins: list[str] = ["*"]


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Returns cached application settings instance."""
    return AppSettings()
