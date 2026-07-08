import pytest
import os
import uuid
import json
import joblib
import pandas as pd
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from src.auth.models import User, Session, Dataset, UserRole, Experiment
from src.auth.security import create_access_token

@pytest.fixture
async def serving_env_setup(db_session: AsyncSession, tmp_path) -> tuple[str, str, str, str]:
    """Helper to insert user, session, dataset, and serialize mock model + scaler artifacts to disk."""
    # 1. Create User
    unique_id = uuid.uuid4().hex[:8]
    user = User(
        email=f"serving_{unique_id}@example.com",
        hashed_password="hashed_pwd",
        role=UserRole.ANALYST
    )
    db_session.add(user)
    await db_session.flush()

    # 2. Create Session
    session = Session(
        user_id=user.id,
        status="completed"
    )
    db_session.add(session)
    await db_session.flush()

    # 3. Create Dataset schema metadata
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
    
    # Write mock files to local tmp directory
    upload_dir = tmp_path
    dataset_id = uuid.uuid4()
    parquet_path = os.path.join(upload_dir, f"feature_{session.id}.parquet")
    
    # Save a background dataset
    df_bg = pd.DataFrame({
        "income": [45000.0, 55000.0, 65000.0, 75000.0, 85000.0],
        "age": [25.0, 30.0, 35.0, 40.0, 45.0],
        "label": [1, 0, 1, 0, 1]
    })
    df_bg.to_parquet(parquet_path, index=False)

    dataset = Dataset(
        id=dataset_id,
        session_id=session.id,
        user_id=user.id,
        file_name="feature_data.parquet",
        file_path=parquet_path,
        file_size=2048,
        schema_definition=dummy_schema
    )
    db_session.add(dataset)
    
    # 4. Serialize mock model (RandomForest) using joblib
    from sklearn.ensemble import RandomForestClassifier
    mock_model = RandomForestClassifier(n_estimators=10, random_state=42)
    X = df_bg.drop(columns=["label"])
    y = df_bg["label"]
    mock_model.fit(X, y)
    
    model_path = os.path.join(upload_dir, f"best_model_{session.id}.joblib")
    joblib.dump(mock_model, model_path)

    # 5. Serialize mock preprocessing meta JSON
    prep_meta = {
        "datetime_cols": {},
        "skewed_cols": [],
        "categorical_cols": [],
        "scaling_params": {
            "income": {"mean": 65000.0, "std": 15000.0},
            "age": {"mean": 35.0, "std": 8.0}
        },
        "dropped_cols": [],
        "final_features": ["income", "age"]
    }
    
    prep_path = os.path.join(upload_dir, f"preprocessing_{session.id}.json")
    with open(prep_path, "w") as f:
        json.dump(prep_meta, f, indent=2)

    # 6. Create Experiment metadata record
    experiment = Experiment(
        session_id=session.id,
        user_id=user.id,
        mlflow_run_id=f"run_{unique_id}",
        problem_type="classification",
        model_name="RandomForestClassifier",
        metrics={"accuracy": 0.95, "f1": 0.94},
        parameters={"n_estimators": 10, "random_state": 42}
    )
    db_session.add(experiment)

    await db_session.commit()

    token = create_access_token(data={"sub": user.email})
    return str(session.id), token, str(parquet_path), str(model_path)

@pytest.mark.asyncio
async def test_serving_endpoint_prediction_success(client, serving_env_setup):
    """Test standard serving endpoint returns predictions cleanly."""
    session_id, token, _, _ = serving_env_setup

    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "session_id": session_id,
        "features": {
            "income": 60000.0,
            "age": 32.0
        },
        "explain": False
    }
    
    response = await client.post("/api/v1/serving/predict", json=payload, headers=headers)
    assert response.status_code == 200
    
    data = response.json()
    assert data["session_id"] == session_id
    assert "prediction" in data
    assert data["prediction"] in [0, 1]
    assert data["explanation"] is None

@pytest.mark.asyncio
async def test_serving_endpoint_missing_features_error(client, serving_env_setup):
    """Test serving endpoint returns HTTP 422 if required input features are missing."""
    session_id, token, _, _ = serving_env_setup

    headers = {"Authorization": f"Bearer {token}"}
    # Payload with 'age' missing
    payload = {
        "session_id": session_id,
        "features": {
            "income": 60000.0
        },
        "explain": False
    }
    
    response = await client.post("/api/v1/serving/predict", json=payload, headers=headers)
    assert response.status_code == 422
    assert "Missing expected input features" in response.json()["detail"]

@pytest.mark.asyncio
async def test_serving_endpoint_with_shap_explanation(client, serving_env_setup):
    """Test serving endpoint returns local feature contributions when explain is True."""
    session_id, token, _, _ = serving_env_setup

    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "session_id": session_id,
        "features": {
            "income": 60000.0,
            "age": 32.0
        },
        "explain": True
    }
    
    response = await client.post("/api/v1/serving/predict", json=payload, headers=headers)
    assert response.status_code == 200
    
    data = response.json()
    assert data["session_id"] == session_id
    assert "prediction" in data
    
    explanation = data["explanation"]
    assert explanation is not None
    assert "base_value" in explanation
    assert "contributions" in explanation
    assert "income" in explanation["contributions"]
    assert "age" in explanation["contributions"]


@pytest.mark.asyncio
async def test_serving_endpoint_prediction_rest_success(client, serving_env_setup):
    """Test RESTful serving predict endpoint."""
    session_id, token, _, _ = serving_env_setup

    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "session_id": session_id,
        "features": {
            "income": 60000.0,
            "age": 32.0
        },
        "explain": False
    }
    
    response = await client.post(f"/api/v1/serving/{session_id}/predict", json=payload, headers=headers)
    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]


@pytest.mark.asyncio
async def test_serving_endpoint_batch_prediction_success(client, serving_env_setup):
    """Test batch prediction synchronous serving."""
    session_id, token, _, _ = serving_env_setup

    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "session_id": session_id,
        "features": [
            {"income": 60000.0, "age": 32.0},
            {"income": 80000.0, "age": 44.0}
        ],
        "explain": True
    }
    
    response = await client.post("/api/v1/serving/predict/batch", json=payload, headers=headers)
    assert response.status_code == 200
    
    data = response.json()
    assert data["session_id"] == session_id
    assert len(data["predictions"]) == 2
    assert len(data["explanations"]) == 2
    assert data["explanations"][0] is not None


@pytest.mark.asyncio
async def test_serving_endpoint_batch_prediction_rest_success(client, serving_env_setup):
    """Test RESTful batch prediction serving."""
    session_id, token, _, _ = serving_env_setup

    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "session_id": session_id,
        "features": [
            {"income": 60000.0, "age": 32.0}
        ],
        "explain": False
    }
    
    response = await client.post(f"/api/v1/serving/{session_id}/predict/batch", json=payload, headers=headers)
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1


@pytest.mark.asyncio
async def test_serving_endpoint_model_info_success(client, serving_env_setup):
    """Test retrieving model metadata information."""
    session_id, token, _, _ = serving_env_setup

    headers = {"Authorization": f"Bearer {token}"}
    response = await client.get(f"/api/v1/serving/{session_id}/model-info", headers=headers)
    assert response.status_code == 200
    
    data = response.json()
    assert data["session_id"] == session_id
    assert data["model_name"] == "RandomForestClassifier"
    assert data["metrics"]["accuracy"] == 0.95
    assert data["features"] == ["income", "age"]


@pytest.mark.asyncio
async def test_serving_endpoint_batch_prediction_async_mode(client, serving_env_setup, monkeypatch):
    """Test batch prediction async_mode=True triggers a Celery task stub."""
    session_id, token, _, _ = serving_env_setup

    # Mock Celery delay call
    class MockTask:
        id = "mock-task-id-123"
        
    class MockDelayCall:
        @classmethod
        def delay(cls, *args, **kwargs):
            return MockTask()

    monkeypatch.setattr("src.tasks.pipeline.run_batch_prediction_task", MockDelayCall)

    headers = {"Authorization": f"Bearer {token}"}
    payload = {
        "session_id": session_id,
        "features": [
            {"income": 60000.0, "age": 32.0}
        ],
        "explain": False
    }
    
    response = await client.post("/api/v1/serving/predict/batch?async_mode=true", json=payload, headers=headers)
    assert response.status_code == 200
    assert response.json()["task_id"] == "mock-task-id-123"


@pytest.mark.asyncio
async def test_serving_endpoint_celery_task_status(client, serving_env_setup, monkeypatch):
    """Test querying Celery task state/status checks."""
    _, token, _, _ = serving_env_setup

    class MockAsyncResult:
        def __init__(self, task_id, app=None):
            self.state = "SUCCESS"
            self.result = {"predictions": [1]}

    monkeypatch.setattr("celery.result.AsyncResult", MockAsyncResult)

    headers = {"Authorization": f"Bearer {token}"}
    response = await client.get("/api/v1/serving/tasks/mock-task-id-123", headers=headers)
    assert response.status_code == 200
    assert response.json()["status"] == "SUCCESS"
    assert response.json()["result"] == {"predictions": [1]}
