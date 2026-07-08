import pytest
import os
import uuid
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock, AsyncMock
from sqlalchemy.ext.asyncio import AsyncSession
from src.auth.models import User, Session, Dataset, Experiment, UserRole
from src.tasks.orchestrator import run_pipeline_orchestrator, orchestrator_app
from src.tasks.pipeline import process_dataset_task
from src.agents.state import PipelineState
from src.agents.providers.base import LLMResponse

@pytest.fixture
async def orchestrator_env_setup(db_session: AsyncSession) -> tuple[str, str, str]:
    """Insert unique user, session, and dataset schema containing understanding reports to DB."""
    # 1. Create User with unique email to avoid uniqueness constraint errors
    unique_id = uuid.uuid4().hex[:8]
    user = User(
        email=f"orch_user_{unique_id}@example.com",
        hashed_password="hashed_pwd",
        role=UserRole.ANALYST
    )
    db_session.add(user)
    await db_session.flush()

    # 2. Create Session
    session = Session(
        user_id=user.id,
        status="processing"
    )
    db_session.add(session)
    await db_session.flush()

    # 3. Create Dataset with schema metadata
    dummy_schema = {
        "num_rows": 100,
        "num_cols": 3,
        "columns": {
            "income": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 100, "has_nulls": False},
            "age": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 100, "has_nulls": False},
            "label": {"dtype": "int64", "role": "numerical", "null_count": 0, "unique_count": 2, "has_nulls": False}
        },
        "understanding_report": {
            "problem_type": "classification",
            "target_column": "label",
            "summary": "Mock understanding schema summary",
            "key_insights": [],
            "potential_issues": []
        }
    }
    
    dataset = Dataset(
        id=uuid.uuid4(),
        session_id=session.id,
        user_id=user.id,
        file_name="feature_data.parquet",
        file_path="mock/path/feature_data.parquet",
        file_size=2048,
        schema_definition=dummy_schema
    )
    db_session.add(dataset)
    await db_session.commit()

    return str(user.id), str(session.id), str(dataset.id)

@pytest.mark.asyncio
@patch("src.agents.providers.ollama.OllamaProvider.generate_async")
async def test_langgraph_orchestrator_end_to_end(mock_generate, db_session, orchestrator_env_setup, tmp_path):
    """Test full LangGraph agent pipeline execution end-to-end (mocking LLM calls)."""
    user_id, session_id, dataset_id = orchestrator_env_setup

    # Write a dummy mock Parquet file representing features
    parquet_file = tmp_path / f"feature_{session_id}.parquet"
    np.random.seed(42)
    df = pd.DataFrame({
        "income": np.random.normal(loc=50000.0, scale=10000.0, size=100),
        "age":    np.random.normal(loc=35.0, scale=8.0, size=100),
        "label":  [1, 0] * 50
    })
    df.to_parquet(parquet_file, index=False)

    # Configure mock responses for DatasetUnderstandingAgent and EDAAgent
    mock_content_understanding = """
    {
      "problem_type": "classification",
      "target_column": "label",
      "summary": "Mock understanding schema summary",
      "key_insights": ["Insight 1", "Insight 2", "Insight 3"],
      "potential_issues": ["Issue 1"]
    }
    """
    mock_content_eda = """
    {
      "key_findings": ["Key finding 1", "Key finding 2"],
      "correlation_analysis": "Mock correlation analysis description",
      "multicollinearity_warnings": ["Warning 1"],
      "feature_engineering_recommendations": ["Recommendation 1", "Recommendation 2"]
    }
    """
    
    mock_generate.side_effect = [
        LLMResponse(content=mock_content_understanding, prompt_tokens=10, completion_tokens=10, cost=0.0001, provider="ollama", model="llama3"),
        LLMResponse(content=mock_content_eda, prompt_tokens=10, completion_tokens=10, cost=0.0001, provider="ollama", model="llama3")
    ]

    # Trigger orchestrator
    final_state = await run_pipeline_orchestrator(session_id, str(parquet_file))

    # Verify final execution state
    assert final_state["status"] == "completed"
    assert len(final_state["errors"]) == 0
    assert final_state["best_model"] is not None
    assert final_state["mlflow_run_id"] is not None

    # Check that database status for session was updated to completed in ModelTraining stage
    from sqlalchemy.future import select
    result = await db_session.execute(
        select(Session).where(Session.id == uuid.UUID(session_id))
    )
    session_row = result.scalars().first()
    assert session_row.status == "completed"

@pytest.mark.asyncio
async def test_langgraph_orchestrator_node_error_handling(db_session, orchestrator_env_setup, tmp_path):
    """Test that errors in one node propagate correctly, abort downstream pipeline stages, and mark DB failed."""
    user_id, session_id, dataset_id = orchestrator_env_setup

    # Write a bad file path (which triggers FileNotFoundError in first node)
    bad_file_path = "non_existent_file.parquet"

    # Trigger orchestrator
    final_state = await run_pipeline_orchestrator(session_id, bad_file_path)

    # Verify final failed state
    assert final_state["status"] == "failed"
    assert len(final_state["errors"]) > 0
    assert any("FileNotFoundError" in err or "DatasetUnderstandingNode" in err for err in final_state["errors"])

    # Check that database status for session was updated to failed
    from sqlalchemy.future import select
    result = await db_session.execute(
        select(Session).where(Session.id == uuid.UUID(session_id))
    )
    session_row = result.scalars().first()
    assert session_row.status == "failed"

@pytest.mark.asyncio
@patch("src.tasks.pipeline.update_db_metadata")
@patch("src.tasks.orchestrator.run_pipeline_orchestrator")
async def test_celery_pipeline_task_success(mock_run_orch, mock_update_db, orchestrator_env_setup, tmp_path):
    """Test Celery wrapper task process_dataset_task invokes orchestrator correctly."""
    mock_update_db.side_effect = AsyncMock()
    user_id, session_id, dataset_id = orchestrator_env_setup
    
    # Mock parquet dataset file
    csv_file = tmp_path / "mock_dataset.csv"
    df = pd.DataFrame({
        "income": [50000, 60000, 70000, 80000, 90000],
        "age": [25, 30, 35, 40, 45],
        "label": [1, 0, 1, 0, 1]
    })
    df.to_csv(csv_file, index=False)

    # Mock the run_pipeline_orchestrator async call to return successful state immediately
    async def mock_run_orch_impl(sess_id, path):
        return {
            "status": "completed",
            "errors": []
        }
    
    mock_run_orch.side_effect = mock_run_orch_impl

    # Execute task
    result = process_dataset_task(dataset_id, session_id, str(csv_file))
    
    assert result["status"] == "completed"
    assert len(result["errors"]) == 0
    assert "schema" in result
