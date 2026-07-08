import pytest
import os
import pandas as pd
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from sklearn.ensemble import RandomForestClassifier
from src.auth.models import User, Session, Dataset, Experiment, UserRole
from src.agents.xai import XAIAgent
from src.agents.state import PipelineState

@pytest.fixture
async def xai_env_setup(db_session: AsyncSession) -> tuple[str, str, str, str]:
    """Insert user, session, dataset, and experiment records to DB."""
    # 1. Create User
    user = User(
        email="xai_agent_user@example.com",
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

    # 3. Create Dataset with target label info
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
        session_id=session.id,
        user_id=user.id,
        file_name="feature_data.parquet",
        file_path="mock/path/feature_data.parquet",
        file_size=2048,
        schema_definition=dummy_schema
    )
    db_session.add(dataset)
    await db_session.flush()

    # 4. Create Experiment entry
    mlflow_run_id = "test_mlflow_run_12345"
    experiment = Experiment(
        session_id=session.id,
        user_id=user.id,
        mlflow_run_id=mlflow_run_id,
        problem_type="classification",
        model_name="RandomForestClassifier",
        metrics={"accuracy": 0.90},
        parameters={"n_estimators": 10}
    )
    db_session.add(experiment)
    await db_session.commit()

    return str(user.id), str(session.id), str(dataset.id), mlflow_run_id

@pytest.mark.asyncio
async def test_xai_agent_logic(db_session, xai_env_setup, tmp_path):
    """Test XAIAgent calculation of global SHAP feature importances, local force summaries, and database logging."""
    user_id, session_id, dataset_id, mlflow_run_id = xai_env_setup

    # Write a dummy Parquet file
    parquet_file = tmp_path / f"feature_{session_id}.parquet"
    np.random.seed(42)
    df = pd.DataFrame({
        "income": np.random.normal(loc=0.0, scale=1.0, size=100),
        "age":    np.random.normal(loc=0.0, scale=1.0, size=100),
        "label":  [1, 0] * 50
    })
    df.to_parquet(parquet_file, index=False)

    # Train a quick RandomForest Classifier
    X = df.drop(columns=["label"])
    y = df["label"]
    rf = RandomForestClassifier(n_estimators=10, random_state=42)
    rf.fit(X, y)

    # Initialize PipelineState
    state: PipelineState = {
        "session_id": session_id,
        "dataset_path": str(parquet_file),
        "raw_df": df,
        "cleaned_df": df,
        "eda_report": None,
        "feature_df": df,
        "problem_type": "classification",
        "best_model": rf,
        "model_metrics": {"accuracy": 0.90},
        "shap_values": None,
        "mlflow_run_id": mlflow_run_id,
        "deployment_url": None,
        "errors": [],
        "status": "running"
    }

    # Execute Agent
    agent = XAIAgent()
    updated_state = await agent.run(state)

    # Verify PipelineState
    assert updated_state["status"] == "completed"
    assert updated_state["shap_values"] is not None
    assert updated_state["eda_report"] is not None
    assert "shap_report" in updated_state["eda_report"]
    
    # Assert global feature importance calculations
    shap_report = updated_state["eda_report"]["shap_report"]
    assert "global_importance" in shap_report
    assert "income" in shap_report["global_importance"]
    assert "age" in shap_report["global_importance"]

    # Assert local explanations calculations
    assert "local_explanations" in shap_report
    assert len(shap_report["local_explanations"]) == 3
    assert "base_value" in shap_report["local_explanations"][0]
    assert "prediction" in shap_report["local_explanations"][0]
    assert "contributions" in shap_report["local_explanations"][0]

    # Verify PostgreSQL DB updates
    from sqlalchemy.future import select
    import uuid
    result = await db_session.execute(
        select(Experiment).where(Experiment.mlflow_run_id == mlflow_run_id)
    )
    experiment_row = result.scalars().first()
    assert experiment_row is not None
    assert "shap_report" in experiment_row.metrics
    assert "global_importance" in experiment_row.metrics["shap_report"]
