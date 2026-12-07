"""Async SQLAlchemy session management with PostGIS circuit breaker protection."""

from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import settings
from app.core.circuit_breaker import CircuitBreaker

db_circuit_breaker = CircuitBreaker(
    service_name="postgis",
    failure_threshold=settings.circuit_breaker_failure_threshold,
    recovery_seconds=settings.circuit_breaker_recovery_seconds,
)

DB_CONNECTION_EXCEPTIONS: tuple[type[BaseException], ...] = (
    OSError,
    TimeoutError,
    OperationalError,
    InterfaceError,
)


def build_async_engine(database_url: str | None = None) -> AsyncEngine:
    url = database_url or settings.database_url
    return create_async_engine(
        url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_pre_ping=True,
        connect_args={"timeout": settings.db_connect_timeout_seconds},
    )


engine: AsyncEngine = build_async_engine()
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def check_db_health(
    session_factory: async_sessionmaker[AsyncSession] = AsyncSessionLocal,
) -> bool:
    async def _ping() -> bool:
        async with session_factory() as session:
            await session.execute(text("SELECT 1"))
            return True

    return await db_circuit_breaker.call(_ping, trip_exceptions=DB_CONNECTION_EXCEPTIONS)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    async def _acquire() -> AsyncSession:
        session = AsyncSessionLocal()
        try:
            await session.execute(text("SELECT 1"))
            return session
        except Exception:
            await session.close()
            raise

    session = await db_circuit_breaker.call(_acquire, trip_exceptions=DB_CONNECTION_EXCEPTIONS)
    try:
        yield session
    except DB_CONNECTION_EXCEPTIONS as exc:
        await session.rollback()
        await db_circuit_breaker.record_failure(exc)
        from app.core.exceptions import UpstreamUnavailableError

        raise UpstreamUnavailableError(
            service_name="postgis",
            message="PostgreSQL/PostGIS connection lost during request.",
            retry_after_seconds=db_circuit_breaker.retry_after_seconds(),
        ) from exc
    except DBAPIError:
        await session.rollback()
        raise
    finally:
        await session.close()
