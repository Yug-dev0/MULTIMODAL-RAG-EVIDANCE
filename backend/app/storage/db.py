import os
from contextlib import asynccontextmanager
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import declarative_base
from sqlalchemy.pool import NullPool

raw_db_url = os.environ.get(
    "POSTGRES_URL",
    "postgresql+asyncpg://ragdb:ragdb@127.0.0.1:5432/ragdb",
)
if "@localhost:" in raw_db_url:
    raw_db_url = raw_db_url.replace("@localhost:", "@127.0.0.1:")

DATABASE_URL = raw_db_url

# NullPool ensures each async checkout receives a fresh connection,
# avoiding event loop mismatch issues in pytest and concurrent tasks.
engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    poolclass=NullPool,
    pool_pre_ping=True,
    connect_args={"timeout": 15},
)

SessionLocal = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
Base = declarative_base()


@asynccontextmanager
async def get_session():
    """Async context manager providing a scoped database session."""
    async with SessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def dispose_engine():
    """Cleanly disposes database connection pool on application shutdown."""
    await engine.dispose()
