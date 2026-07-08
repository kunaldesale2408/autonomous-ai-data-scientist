import pytest
import os
import pandas as pd
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from src.auth.models import User, Session, Dataset, UserRole
from src.agents.cleaning import DataCleaningAgent
from src.agents.state import PipelineState

@pytest.fixture
async def cleaning_env_setup(db_session: AsyncSession) -> tuple[str, str, str]:
    """Insert user, session, and dataset schema containing understanding reports to DB."""
    # 1. Create User
    user = User(
        email="clean_agent_user@example.com",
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
        "num_rows": 10,
        "num_cols": 6,
        "columns": {
            "income": {"dtype": "float64", "role": "numerical", "null_count": 1, "unique_count": 9, "has_nulls": True},
            "category": {"dtype": "object", "role": "categorical", "null_count": 1, "unique_count": 3, "has_nulls": True},
            "leakage_col": {"dtype": "float64", "role": "numerical", "null_count": 0, "unique_count": 10, "has_nulls": False},
            "mostly_null": {"dtype": "float64", "role": "numerical", "null_count": 9, "unique_count": 1, "has_nulls": True},
            "label": {"dtype": "float64", "role": "numerical", "null_count": 1, "unique_count": 2, "has_nulls": True}
        },
        "understanding_report": {
            "problem_type": "regression",
            "target_column": "label",
            "summary": "Mock understanding schema summary",
            "key_insights": [],
            "potential_issues": []
        }
    }
    
    dataset = Dataset(
        session_id=session.id,
        user_id=user.id,
        file_name="dirty_data.csv",
        file_path="mock/path/dirty_data.csv",
        file_size=2048,
        schema_definition=dummy_schema
    )
    db_session.add(dataset)
    await db_session.commit()

    return str(user.id), str(session.id), str(dataset.id)

@pytest.mark.asyncio
async def test_data_cleaning_agent_logic(db_session, cleaning_env_setup, tmp_path):
    """Test DataCleaningAgent preprocessing pipeline, guardrails, and file output caching."""
    user_id, session_id, dataset_id = cleaning_env_setup

    # Write a dirty mock CSV file
    csv_file = tmp_path / "dirty_data.csv"
    
    # Raw dataframe structures:
    # 1. Row 1 & 2 are identical duplicates.
    # 2. Row 6 has a null value in target column 'label' -> should be dropped.
    # 3. Column 'mostly_null' has 9 nulls (90% nulls) -> column should be dropped.
    # 4. Column 'leakage_col' correlates 100% with target 'label' -> column should be dropped.
    # 5. Row 7 has null in 'income' -> should be imputed using median.
    # 6. Row 8 has null in 'category' -> should be imputed using mode.
    # 7. Row 9 has an extreme outlier in 'income' (9999.0) -> should be winsorized.
    df = pd.DataFrame({
        "income":      [100.0, 100.0, 120.0, 130.0, 110.0, 150.0, None,  140.0, 9999.0, 125.0],
        "category":    ["A",   "A",   "B",   "C",   "A",   "B",   "B",   None,  "A",    "C"],
        "leakage_col": [1.0,   1.0,   2.0,   3.0,   4.0,   5.0,   6.0,   7.0,   8.0,    9.0],
        "mostly_null": [None,  None,  1.0,   None,  None,  None,  None,  None,  None,   None],
        "label":       [1.0,   1.0,   2.0,   3.0,   4.0,   None,  6.0,   7.0,   8.0,    9.0]
    })
    df.to_csv(csv_file, index=False)

    # Initialize PipelineState
    state: PipelineState = {
        "session_id": session_id,
        "dataset_path": str(csv_file),
        "raw_df": None,
        "cleaned_df": None,
        "eda_report": None,
        "feature_df": None,
        "problem_type": "regression",
        "best_model": None,
        "model_metrics": None,
        "shap_values": None,
        "mlflow_run_id": None,
        "deployment_url": None,
        "errors": [],
        "status": "running"
    }

    # Execute Agent
    agent = DataCleaningAgent()
    updated_state = await agent.run(state)

    assert updated_state["status"] == "completed"
    
    cleaned_df = updated_state["cleaned_df"]
    assert cleaned_df is not None
    
    # 1. Duplicates check: dropped duplicate row
    assert len(cleaned_df) < 10
    
    # 2. Target null checks: dropped row with null 'label'
    assert cleaned_df["label"].isna().sum() == 0

    # 3. High-null check: 'mostly_null' dropped
    assert "mostly_null" not in cleaned_df.columns

    # 4. Data Leakage check: 'leakage_col' dropped (correlates 1.0 with label)
    assert "leakage_col" not in cleaned_df.columns

    # 5. Numerical Imputation: null 'income' is imputed (not null)
    assert cleaned_df["income"].isna().sum() == 0

    # 6. Categorical Imputation: null 'category' is imputed (not null)
    assert cleaned_df["category"].isna().sum() == 0

    # 7. Winsorization: outlier '9999.0' in 'income' is clamped to upper IQR bound
    assert cleaned_df["income"].max() < 1000.0

    # 8. Caching verification: path updated to Parquet cache and file exists
    assert updated_state["dataset_path"].endswith(".parquet")
    assert os.path.exists(updated_state["dataset_path"])
