import pytest
import os
import uuid
import json
import joblib
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi import HTTPException, Request
from sqlalchemy.future import select
from src.auth.models import User, Session, Dataset, UserRole, Experiment, PredictionLog
from src.serving.router import (
    preprocess_row,
    get_shap_explanation,
    predict_serving,
    predict_serving_batch,
    get_model_info,
    get_serving_task_status
)
from src.tasks.pipeline import (
    update_db_metadata,
    run_batch_prediction_task
)
from src.database import get_db

# --- Serving Router Direct Unit Tests ---

def test_preprocess_row_edge_cases():
    """Test preprocessing helper with various transformation edge cases."""
    meta = {
        "datetime_cols": {
            "created_at": {"year_median": 2024.0}
        },
        "skewed_cols": ["income"],
        "categorical_cols": ["occupation"],
        "dropped_cols": ["low_var_col"],
        "scaling_params": {
            "income": {"mean": 10.0, "std": 2.0},
            "age": {"mean": 30.0, "std": 0.0}  # Std is 0
        },
        "final_features": ["income", "age", "occupation_engineer"]
    }
    
    # 1. Row containing datetime, skewed, categorical
    features = {
        "created_at": "2023-05-15 14:30:00",
        "income": 100.0,
        "occupation": "engineer",
        "low_var_col": 1.0,
        "age": 35.0
    }
    
    df_res = preprocess_row(features, meta)
    assert isinstance(df_res, pd.DataFrame)
    assert "income" in df_res.columns
    assert "age" in df_res.columns
    # Std = 0 scaling is ignored
    assert df_res.loc[0, "age"] == 35.0
    # A single row's category must still be one-hot encoded (not dropped as "first")
    assert df_res.loc[0, "occupation_engineer"] == 1
    df_other = preprocess_row({**features, "occupation": "teacher"}, meta)
    assert df_other.loc[0, "occupation_engineer"] == 0


def test_get_shap_explanation_exception_fallback():
    """Test that SHAP explanation falls back gracefully and handles errors."""
    X_input = pd.DataFrame({"income": [50000.0], "age": [30.0]})
    X_bg = pd.DataFrame({"income": [60000.0], "age": [35.0]})
    
    # Pass an invalid model to trigger the fallback and eventually the exception block
    invalid_model = "not-a-model-object"
    res = get_shap_explanation(invalid_model, X_input, X_bg)
    assert "error" in res
    assert "SHAP Calculation Error" in res["error"]


@pytest.mark.asyncio
async def test_predict_serving_http_exceptions(db_session):
    """Test predict_serving triggers correct HTTP exceptions for missing database entities."""
    # Create a mock Request
    mock_request = MagicMock(spec=Request)
    mock_request.state = MagicMock()
    
    # Mock payload with non-existent session
    from src.serving.router import PredictionRequest
    payload = PredictionRequest(
        session_id=str(uuid.uuid4()),
        features={"income": 50000.0},
        explain=False
    )
    
    # Create dummy user
    user = User(email="booster@example.com", hashed_password="pwd", role=UserRole.ANALYST)
    
    # 1. Expect 404 Session Not Found
    with pytest.raises(HTTPException) as exc_info:
        await predict_serving(mock_request, payload, user, db_session)
    assert exc_info.value.status_code == 404
    assert "Session not found" in exc_info.value.detail

    # 2. Expect 400 Bad Request on invalid UUID
    payload.session_id = "invalid-uuid"
    with pytest.raises(HTTPException) as exc_info:
        await predict_serving(mock_request, payload, user, db_session)
    assert exc_info.value.status_code == 400
    assert "Invalid session ID UUID" in exc_info.value.detail


@pytest.mark.asyncio
async def test_predict_serving_batch_exceptions(db_session):
    """Test predict_serving_batch triggers HTTP exceptions."""
    from src.serving.router import BatchPredictionRequest
    payload = BatchPredictionRequest(
        session_id=str(uuid.uuid4()),
        features=[{"income": 50000.0}],
        explain=False
    )
    user = User(email="booster2@example.com", hashed_password="pwd", role=UserRole.ANALYST)
    
    with pytest.raises(HTTPException) as exc_info:
        await predict_serving_batch(payload, False, user, db_session)
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_get_model_info_exceptions(db_session):
    """Test get_model_info triggers HTTP exceptions."""
    user = User(email="booster3@example.com", hashed_password="pwd", role=UserRole.ANALYST)
    
    # 1. Invalid UUID
    with pytest.raises(HTTPException) as exc_info:
        await get_model_info("invalid-uuid", user, db_session)
    assert exc_info.value.status_code == 400
    
    # 2. Session Not Found
    with pytest.raises(HTTPException) as exc_info:
        await get_model_info(str(uuid.uuid4()), user, db_session)
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_get_serving_task_status_failure(monkeypatch):
    """Test get_serving_task_status returns FAILURE details properly."""
    class MockAsyncResult:
        def __init__(self, task_id, app=None):
            self.state = "FAILURE"
            self.result = Exception("Task executing failure error")

    monkeypatch.setattr("celery.result.AsyncResult", MockAsyncResult)
    
    user = User(email="booster4@example.com", hashed_password="pwd", role=UserRole.ANALYST)
    res = await get_serving_task_status("mock-id", user)
    assert res["status"] == "FAILURE"
    assert "Task executing failure" in res["error"]


# --- Pipeline Tasks Unit Tests ---

@pytest.mark.asyncio
async def test_update_db_metadata_execution(db_session):
    """Test update_db_metadata updates Dataset schema_definition in SQLite."""
    unique_id = uuid.uuid4().hex[:8]
    user = User(email=f"task_{unique_id}@example.com", hashed_password="pwd", role=UserRole.ANALYST)
    db_session.add(user)
    await db_session.flush()

    session = Session(user_id=user.id, status="processing")
    db_session.add(session)
    await db_session.flush()

    dataset = Dataset(
        session_id=session.id,
        user_id=user.id,
        file_name="task_data.csv",
        file_path="mock/path.csv",
        file_size=100,
        schema_definition={}
    )
    db_session.add(dataset)
    await db_session.commit()

    # Call update_db_metadata helper
    schema_data = {"num_rows": 50, "columns": {}}
    
    # Patch AsyncSessionLocal to return db_session context manager
    class MockSessionContextManager:
        async def __aenter__(self):
            return db_session
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            pass

    with patch("src.tasks.pipeline.AsyncSessionLocal", return_value=MockSessionContextManager()):
        await update_db_metadata(dataset.id, session.id, schema_data)

    # Verify updates in database
    await db_session.refresh(dataset)
    assert dataset.schema_definition["num_rows"] == 50
    await db_session.refresh(session)
    assert session.status == "ingested"


@pytest.mark.asyncio
async def test_run_batch_prediction_task_logic(db_session, tmp_path):
    """Test run_batch_prediction_task Celery function body directly."""
    # Write a mock model
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    X = np.array([[50000.0, 30.0], [60000.0, 35.0]])
    y = np.array([1, 0])
    model.fit(X, y)

    # Setup database records
    unique_id = uuid.uuid4().hex[:8]
    user = User(email=f"batch_{unique_id}@example.com", hashed_password="pwd", role=UserRole.ANALYST)
    db_session.add(user)
    await db_session.flush()

    session = Session(user_id=user.id, status="completed")
    db_session.add(session)
    await db_session.flush()

    # Paths
    model_path = os.path.join(tmp_path, f"best_model_{session.id}.joblib")
    preprocessing_path = os.path.join(tmp_path, f"preprocessing_{session.id}.json")
    feature_file_path = os.path.join(tmp_path, f"feature_{session.id}.parquet")

    # Save mock artifacts
    joblib.dump(model, model_path)
    
    preprocessing_meta = {
        "final_features": ["income", "age"],
        "scaling_params": {}
    }
    with open(preprocessing_path, "w") as f:
        json.dump(preprocessing_meta, f)
        
    df_features = pd.DataFrame({"income": [50000.0, 60000.0], "age": [30.0, 35.0], "label": [1, 0]})
    df_features.to_parquet(feature_file_path, index=False)

    dataset = Dataset(
        session_id=session.id,
        user_id=user.id,
        file_name="batch.csv",
        file_path=model_path,  # stub path
        file_size=100,
        schema_definition={
            "columns": {
                "income": {"role": "numerical"},
                "age": {"role": "numerical"}
            },
            "understanding_report": {
                "target_column": "label"
            }
        }
    )
    db_session.add(dataset)
    await db_session.commit()

    # Patch AsyncSessionLocal
    class MockSessionContextManager:
        async def __aenter__(self):
            return db_session
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            pass

    # Stub dataset directory path inside task code
    with patch("src.tasks.pipeline.AsyncSessionLocal", return_value=MockSessionContextManager()), \
         patch("os.path.dirname", return_value=str(tmp_path)):
         
        # Execute Celery task body synchronously
        res = run_batch_prediction_task.run(str(session.id), [{"income": 70000.0, "age": 40.0}], False)
        assert "predictions" in res
        assert len(res["predictions"]) == 1


@pytest.mark.asyncio
async def test_predict_serving_success_direct(db_session, tmp_path):
    """Test successful serving router paths directly to bypass HTTP layer coverage tracing."""
    # Setup model, preprocessing meta, and parquet features in tmp_path
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=5, random_state=42)
    X = np.array([[50000.0, 30.0], [60000.0, 35.0]])
    y = np.array([1, 0])
    model.fit(X, y)

    unique_id = uuid.uuid4().hex[:8]
    user = User(email=f"direct_{unique_id}@example.com", hashed_password="pwd", role=UserRole.ANALYST)
    db_session.add(user)
    await db_session.flush()

    session = Session(user_id=user.id, status="completed")
    db_session.add(session)
    await db_session.flush()

    model_path = os.path.join(tmp_path, f"best_model_{session.id}.joblib")
    preprocessing_path = os.path.join(tmp_path, f"preprocessing_{session.id}.json")
    feature_file_path = os.path.join(tmp_path, f"feature_{session.id}.parquet")

    joblib.dump(model, model_path)
    
    preprocessing_meta = {
        "final_features": ["income", "age"],
        "scaling_params": {}
    }
    with open(preprocessing_path, "w") as f:
        json.dump(preprocessing_meta, f)

    df_features = pd.DataFrame({"income": [50000.0, 60000.0], "age": [30.0, 35.0], "label": [1, 0]})
    df_features.to_parquet(feature_file_path, index=False)

    dataset = Dataset(
        session_id=session.id,
        user_id=user.id,
        file_name="direct.csv",
        file_path=feature_file_path,
        file_size=100,
        schema_definition={
            "columns": {
                "income": {"role": "numerical"},
                "age": {"role": "numerical"}
            },
            "understanding_report": {
                "target_column": "label"
            }
        }
    )
    db_session.add(dataset)
    
    # Add experiment
    experiment = Experiment(
        session_id=session.id,
        user_id=user.id,
        mlflow_run_id=f"run_{unique_id}",
        problem_type="classification",
        model_name="RandomForestClassifier",
        metrics={"accuracy": 0.95},
        parameters={}
    )
    db_session.add(experiment)
    await db_session.commit()

    # Stub request
    mock_request = MagicMock(spec=Request)
    
    # 1. Test predict_serving directly
    from src.serving.router import PredictionRequest
    payload = PredictionRequest(
        session_id=str(session.id),
        features={"income": 70000.0, "age": 40.0},
        explain=True
    )
    
    with patch("os.path.dirname", return_value=str(tmp_path)):
        res = await predict_serving(mock_request, payload, user, db_session)
        assert res.session_id == str(session.id)
        assert res.prediction in [0, 1]
        
    # 2. Test predict_serving_batch directly
    from src.serving.router import BatchPredictionRequest
    batch_payload = BatchPredictionRequest(
        session_id=str(session.id),
        features=[{"income": 70000.0, "age": 40.0}],
        explain=True
    )
    with patch("os.path.dirname", return_value=str(tmp_path)):
        batch_res = await predict_serving_batch(batch_payload, False, user, db_session)
        assert batch_res.session_id == str(session.id)
        assert len(batch_res.predictions) == 1

    # 3. Test get_model_info directly
    info_res = await get_model_info(str(session.id), user, db_session)
    assert info_res.model_name == "RandomForestClassifier"

    # 4. Test check_data_drift directly (expect skipped since < 5 logs)
    from src.serving.router import check_data_drift
    drift_res = await check_data_drift(str(session.id), user, db_session)
    assert drift_res["status"] == "skipped"
