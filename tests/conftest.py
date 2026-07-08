import os
import pytest
import asyncio
from typing import AsyncGenerator

# CRITICAL: Configure mock environment variables before importing any local settings/modules
os.environ["ENVIRONMENT"] = "testing"
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["POSTGRES_USER"] = "postgres"
os.environ["POSTGRES_PASSWORD"] = "postgres"
os.environ["POSTGRES_DB"] = "ai_data_scientist"
os.environ["POSTGRES_HOST"] = "localhost"
os.environ["POSTGRES_PORT"] = "5432"

import httpx
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from src.database import Base, get_db
from src.main import app
from src.agents.state import PipelineState

# Setup test in-memory SQLite database engine
test_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
test_session_local = async_sessionmaker(
    bind=test_engine,
    class_=AsyncSession,
    expire_on_commit=False
)

# Unify the database engine and session maker across the entire app space for tests
import src.database
src.database.engine = test_engine
src.database.AsyncSessionLocal = test_session_local

@pytest.fixture(scope="session", autouse=True)
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()

@pytest.fixture(scope="session", autouse=True)
async def initialize_test_db():
    """Create test schemas on startup."""
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    """Provide a transactional database session for tests, rolling back changes."""
    async with test_session_local() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

@pytest.fixture(autouse=True)
def override_database_dependency(db_session):
    """Override FastAPI get_db dependency to point to the test session."""
    async def _override_get_db():
        yield db_session
    app.dependency_overrides[get_db] = _override_get_db
    yield
    app.dependency_overrides.pop(get_db, None)

@pytest.fixture
async def client() -> AsyncGenerator[httpx.AsyncClient, None]:
    """Provide an HTTP client using the ASGITransport for testing endpoints."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

@pytest.fixture
def mock_pipeline_state() -> PipelineState:
    """Fixture to generate an empty PipelineState for agent testing."""
    return {
        "session_id": "test-session-123",
        "dataset_path": "data/test.csv",
        "raw_df": None,
        "cleaned_df": None,
        "eda_report": None,
        "feature_df": None,
        "problem_type": None,
        "best_model": None,
        "model_metrics": None,
        "shap_values": None,
        "mlflow_run_id": None,
        "deployment_url": None,
        "errors": [],
        "status": "running"
    }
