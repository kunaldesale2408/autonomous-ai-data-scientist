import pytest
import os
import pandas as pd
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from src.auth.models import User, Session, Dataset, UserRole
from src.agents.feature_engineering import FeatureEngineeringAgent
from src.agents.state import PipelineState

@pytest.fixture
async def feature_env_setup(db_session: AsyncSession) -> tuple[str, str, str]:
    """Insert user, session, and dataset schema containing understanding reports to DB."""
    # 1. Create User
    user = User(
        email="feature_agent_user@example.com",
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
        "num_cols": 6,
        "columns": {
            "income": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 100, "has_nulls": False},
            "category": {"dtype": "object", "role": "categorical", "null_count": 0, "unique_count": 2, "has_nulls": False},
            "purchased_at": {"dtype": "object", "role": "datetime", "null_count": 0, "unique_count": 100, "has_nulls": False},
            "constant_col": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 1, "has_nulls": False},
            "skewed_col": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 100, "has_nulls": False},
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
async def test_feature_engineering_agent_logic(db_session, feature_env_setup, tmp_path):
    """Test FeatureEngineeringAgent preprocessing, engineering, selection, and caching."""
    user_id, session_id, dataset_id = feature_env_setup

    # Write a dummy mock Parquet file
    parquet_file = tmp_path / f"cleaned_{session_id}.parquet"
    
    # Generate skewed distribution data
    np.random.seed(42)
    skewed_data = np.random.exponential(scale=10.0, size=100) + 1.0  # highly positive skewed
    
    # DateTime series strings
    date_series = pd.date_range(start="2023-01-01 10:00:00", periods=100, freq="h").strftime("%Y-%m-%d %H:%M:%S")

    df = pd.DataFrame({
        "income":       np.random.normal(loc=50000.0, scale=10000.0, size=100),
        "category":     ["A", "B"] * 50,
        "purchased_at": date_series,
        "constant_col": [1.5] * 100,  # Zero/low variance column -> should be dropped
        "skewed_col":   skewed_data,
        "label":        [1.0, 0.0] * 50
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

    # Execute Agent
    agent = FeatureEngineeringAgent()
    updated_state = await agent.run(state)

    assert updated_state["status"] == "completed"
    
    feature_df = updated_state["feature_df"]
    assert feature_df is not None

    # 1. Datetime check: 'purchased_at' dropped and components extracted
    assert "purchased_at" not in feature_df.columns
    assert "purchased_at_day" in feature_df.columns
    assert "purchased_at_hour" in feature_df.columns

    # 2. Skewness transform: 'skewed_col' was log-transformed. Check range of values.
    # Original data had values up to 50+; log1p(x) limits maximum values.
    assert feature_df["skewed_col"].max() < 10.0

    # 3. Categorical encoding check: 'category' column converted into dummies
    assert "category" not in feature_df.columns
    assert "category_B" in feature_df.columns

    # 4. Standard Scaling: numeric columns are normalized (excluding label target)
    # Target column should be unmodified
    assert feature_df["label"].max() == 1.0
    
    # Normalized features have mean close to 0 and standard deviation close to 1
    income_mean = feature_df["income"].mean()
    income_std = feature_df["income"].std()
    assert abs(income_mean) < 1e-7
    assert abs(income_std - 1.0) < 1e-2

    # 5. Low-variance selection check: 'constant_col' was dropped (variance = 0)
    assert "constant_col" not in feature_df.columns

    # 6. Parquet cache check
    assert updated_state["dataset_path"].endswith(".parquet")
    assert os.path.exists(updated_state["dataset_path"])
