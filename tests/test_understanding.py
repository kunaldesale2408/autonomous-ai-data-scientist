import pytest
import os
import pandas as pd
from unittest.mock import MagicMock, AsyncMock, patch
from sqlalchemy.ext.asyncio import AsyncSession
from src.auth.models import User, Session, Dataset, UserRole
from src.agents.understanding import DatasetUnderstandingAgent
from src.agents.state import PipelineState
from src.agents.providers.base import LLMResponse

@pytest.fixture
async def test_env_setup(db_session: AsyncSession) -> tuple[str, str, str]:
    """Helper fixture to insert dummy user, session, and dataset with schema in test DB."""
    # 1. Create a dummy user
    user = User(
        email="test_agent_user@example.com",
        hashed_password="hashed_pwd",
        role=UserRole.ANALYST
    )
    db_session.add(user)
    await db_session.flush()

    # 2. Create a session
    session = Session(
        user_id=user.id,
        status="processing"
    )
    db_session.add(session)
    await db_session.flush()

    # 3. Create a dataset with schema_definition
    dummy_schema = {
        "num_rows": 100,
        "num_cols": 3,
        "columns": {
            "income": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 98, "has_nulls": False},
            "class": {"dtype": "object", "role": "categorical", "null_count": 0, "unique_count": 2, "has_nulls": False},
            "name": {"dtype": "object", "role": "text", "null_count": 0, "unique_count": 100, "has_nulls": False}
        }
    }
    
    dataset = Dataset(
        session_id=session.id,
        user_id=user.id,
        file_name="test_agent_data.csv",
        file_path="mock/path/test_agent_data.csv",
        file_size=1024,
        schema_definition=dummy_schema
    )
    db_session.add(dataset)
    await db_session.commit()

    return str(user.id), str(session.id), str(dataset.id)

@pytest.mark.asyncio
@patch("src.agents.providers.ollama.OllamaProvider.generate_async")
async def test_dataset_understanding_agent(mock_generate, db_session, test_env_setup, tmp_path):
    """Test DatasetUnderstandingAgent execution lifecycle and database writes."""
    user_id, session_id, dataset_id = test_env_setup

    # Write a dummy CSV file to load
    csv_file = tmp_path / "test_agent_data.csv"
    df = pd.DataFrame({
        "income": [50000.0, 60000.0, 75000.0],
        "class": ["high", "low", "high"],
        "name": ["A", "B", "C"]
    })
    df.to_csv(csv_file, index=False)

    # Initialize state
    state: PipelineState = {
        "session_id": session_id,
        "dataset_path": str(csv_file),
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

    # Mock LLM Response
    mock_content = """
    {
      "problem_type": "classification",
      "target_column": "class",
      "summary": "Mock summary of the test income dataset.",
      "key_insights": ["Income is numerical", "Class represents target segments", "Name is unique"],
      "potential_issues": ["Low sample size"]
    }
    """
    mock_generate.return_value = LLMResponse(
        content=mock_content,
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        cost=0.0,
        latency=0.5
    )

    # Execute Agent
    agent = DatasetUnderstandingAgent()
    updated_state = await agent.run(state)

    # Verify PipelineState updates
    assert updated_state["status"] == "completed"
    assert updated_state["problem_type"] == "classification"
    assert "understanding" in updated_state["eda_report"]
    assert updated_state["eda_report"]["understanding"]["target_column"] == "class"

    # Verify Database updates
    from sqlalchemy.future import select
    import uuid
    result = await db_session.execute(
        select(Dataset).where(Dataset.id == uuid.UUID(dataset_id))
    )
    dataset_row = result.scalars().first()
    assert dataset_row is not None
    assert "understanding_report" in dataset_row.schema_definition
    assert dataset_row.schema_definition["understanding_report"]["problem_type"] == "classification"
