import pytest
import os
import pandas as pd
from unittest.mock import MagicMock, AsyncMock, patch
from sqlalchemy.ext.asyncio import AsyncSession
from src.auth.models import User, Session, Dataset, UserRole
from src.agents.eda import EDAAgent
from src.agents.state import PipelineState
from src.agents.providers.base import LLMResponse

@pytest.fixture
async def eda_env_setup(db_session: AsyncSession) -> tuple[str, str, str]:
    """Insert user, session, and dataset schema containing understanding reports to DB."""
    # 1. Create User
    user = User(
        email="eda_agent_user@example.com",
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

    # 3. Create Dataset with schema metadata and target column definition in understanding_report
    dummy_schema = {
        "num_rows": 5,
        "num_cols": 3,
        "columns": {
            "income": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 5, "has_nulls": False},
            "category": {"dtype": "object", "role": "categorical", "null_count": 0, "unique_count": 2, "has_nulls": False},
            "label": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 2, "has_nulls": False}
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
        session_id=session.id,
        user_id=user.id,
        file_name="cleaned_data.parquet",
        file_path="mock/path/cleaned_data.parquet",
        file_size=2048,
        schema_definition=dummy_schema
    )
    db_session.add(dataset)
    await db_session.commit()

    return str(user.id), str(session.id), str(dataset.id)

@pytest.mark.asyncio
@patch("src.agents.providers.ollama.OllamaProvider.generate_async")
async def test_eda_agent_logic(mock_generate, db_session, eda_env_setup, tmp_path):
    """Test EDAAgent execution lifecycle, statistics calculation, and database writes."""
    user_id, session_id, dataset_id = eda_env_setup

    # Write a dummy Parquet file
    parquet_file = tmp_path / f"cleaned_{session_id}.parquet"
    df = pd.DataFrame({
        "income":   [50000.0, 60000.0, 75000.0, 45000.0, 80000.0],
        "category": ["A",     "B",     "A",     "B",     "A"],
        "label":    [1.0,     0.0,     1.0,     0.0,     1.0]
    })
    df.to_parquet(parquet_file, index=False)

    # Initialize PipelineState
    state: PipelineState = {
        "session_id": session_id,
        "dataset_path": str(parquet_file),
        "raw_df": df,
        "cleaned_df": df,
        "eda_report": None,
        "feature_df": None,
        "problem_type": "classification",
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
      "key_findings": ["Income is strongly distributed", "Category has high imbalance"],
      "correlation_analysis": "Income correlates positively with label.",
      "multicollinearity_warnings": ["No multicollinearity detected"],
      "feature_engineering_recommendations": ["Log scale income"]
    }
    """
    mock_generate.return_value = LLMResponse(
        content=mock_content,
        prompt_tokens=150,
        completion_tokens=60,
        total_tokens=210,
        cost=0.0,
        latency=0.6
    )

    # Execute Agent
    agent = EDAAgent()
    updated_state = await agent.run(state)

    # Verify state updates
    assert updated_state["status"] == "completed"
    assert updated_state["eda_report"] is not None
    assert "statistics" in updated_state["eda_report"]
    assert "insights" in updated_state["eda_report"]
    
    # Assert correlation calculations
    stats = updated_state["eda_report"]["statistics"]
    assert "correlation_matrix" in stats
    assert "income" in stats["correlation_matrix"]
    assert "label" in stats["correlation_matrix"]["income"]

    # Assert distribution calculations (histograms)
    assert "distributions" in stats
    assert "income" in stats["distributions"]
    assert "counts" in stats["distributions"]["income"]
    assert len(stats["distributions"]["income"]["counts"]) == 10  # 10 default bins

    # Assert value counts
    assert "value_counts" in stats
    assert "category" in stats["value_counts"]
    assert stats["value_counts"]["category"]["A"] == 3

    # Verify database update
    from sqlalchemy.future import select
    import uuid
    result = await db_session.execute(
        select(Dataset).where(Dataset.id == uuid.UUID(dataset_id))
    )
    dataset_row = result.scalars().first()
    assert dataset_row is not None
    assert "eda_report" in dataset_row.schema_definition
    assert dataset_row.schema_definition["eda_report"]["insights"]["correlation_analysis"] == "Income correlates positively with label."
