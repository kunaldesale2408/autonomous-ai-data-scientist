import pytest
import os
import pandas as pd
import numpy as np
import joblib
from sqlalchemy.ext.asyncio import AsyncSession
from src.auth.models import User, Session, Dataset, Experiment, UserRole
from src.agents.training import ModelTrainingAgent
from src.agents.state import PipelineState

@pytest.fixture
async def training_env_setup(db_session: AsyncSession) -> tuple[str, str, str]:
    """Insert user, session, and dataset schema containing understanding reports to DB."""
    # 1. Create User
    user = User(
        email="train_agent_user@example.com",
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
        "num_rows": 100,
        "num_cols": 4,
        "columns": {
            "income": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 100, "has_nulls": False},
            "age": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 100, "has_nulls": False},
            "purchased_at_day": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 10, "has_nulls": False},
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
async def test_model_training_agent_classification(db_session, training_env_setup, tmp_path):
    """Test ModelTrainingAgent execution lifecycle for a classification task."""
    user_id, session_id, dataset_id = training_env_setup

    # Write a dummy mock Parquet file representing features
    parquet_file = tmp_path / f"feature_{session_id}.parquet"
    
    np.random.seed(42)
    df = pd.DataFrame({
        "income":           np.random.normal(loc=0.0, scale=1.0, size=100),
        "age":              np.random.normal(loc=0.0, scale=1.0, size=100),
        "purchased_at_day": np.random.normal(loc=0.0, scale=1.0, size=100),
        "label":            [1, 0] * 50
    })
    df.to_parquet(parquet_file, index=False)

    # Initialize PipelineState
    state: PipelineState = {
        "session_id": session_id,
        "dataset_path": str(parquet_file),
        "raw_df": df,
        "cleaned_df": df,
        "eda_report": None,
        "feature_df": df,
        "problem_type": "classification",
        "best_model": None,
        "model_metrics": None,
        "shap_values": None,
        "mlflow_run_id": None,
        "deployment_url": None,
        "errors": [],
        "status": "running"
    }

    # Execute Agent
    agent = ModelTrainingAgent()
    updated_state = await agent.run(state)

    # Verify PipelineState
    assert updated_state["status"] == "completed"
    assert updated_state["best_model"] is not None
    assert updated_state["model_metrics"] is not None
    assert updated_state["mlflow_run_id"] is not None
    
    # Assert classification metrics present
    metrics = updated_state["model_metrics"]
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics

    # Verify Best model file created on disk
    best_model_path = tmp_path / f"best_model_{session_id}.joblib"
    assert os.path.exists(best_model_path)
    
    # Verify loaded model is functional
    loaded_model = joblib.load(best_model_path)
    assert hasattr(loaded_model, "predict")

    # Verify Database updates
    from sqlalchemy.future import select
    import uuid
    
    # Verify Experiment record created
    result = await db_session.execute(
        select(Experiment).where(Experiment.session_id == uuid.UUID(session_id))
    )
    experiment_row = result.scalars().first()
    assert experiment_row is not None
    assert experiment_row.problem_type == "classification"
    assert experiment_row.mlflow_run_id == updated_state["mlflow_run_id"]
    assert "f1" in experiment_row.metrics
    assert experiment_row.model_name in ["LogisticRegression", "RandomForestClassifier", "XGBClassifier"]

    # Verify Session status updated to completed
    result = await db_session.execute(
        select(Session).where(Session.id == uuid.UUID(session_id))
    )
    session_row = result.scalars().first()
    assert session_row.status == "completed"
