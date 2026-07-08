import pytest
import os
import uuid
import json
import joblib
import pandas as pd
import numpy as np
from unittest.mock import AsyncMock, patch
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from fastapi import status
from src.auth.models import User, Session, Dataset, UserRole, Experiment, PredictionLog
from src.auth.security import create_access_token

@pytest.fixture
async def monitoring_env_setup(db_session: AsyncSession, tmp_path) -> tuple[str, str, str, str]:
    """Helper to insert user, session, dataset, and serialize mock model + scaler artifacts to disk."""
    # Create User
    unique_id = uuid.uuid4().hex[:8]
    user = User(
        email=f"monitoring_{unique_id}@example.com",
        hashed_password="hashed_pwd",
        role=UserRole.ANALYST
    )
    db_session.add(user)
    await db_session.flush()

    # Create Session
    session = Session(
        user_id=user.id,
        status="completed"
    )
    db_session.add(session)
    await db_session.flush()

    # Create Dataset metadata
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
    
    upload_dir = tmp_path
    parquet_path = os.path.join(upload_dir, f"feature_{session.id}.parquet")
    
    df_bg = pd.DataFrame({
        "income": [45000.0, 55000.0, 65000.0, 75000.0, 85000.0],
        "age": [25.0, 30.0, 35.0, 40.0, 45.0],
        "label": [1, 0, 1, 0, 1]
    })
    df_bg.to_parquet(parquet_path, index=False)

    dataset = Dataset(
        session_id=session.id,
        user_id=user.id,
        file_name="feature_data.parquet",
        file_path=parquet_path,
        file_size=2048,
        schema_definition=dummy_schema
    )
    db_session.add(dataset)
    
    from sklearn.ensemble import RandomForestClassifier
    mock_model = RandomForestClassifier(n_estimators=10, random_state=42)
    X = df_bg.drop(columns=["label"])
    y = df_bg["label"]
    mock_model.fit(X, y)
    
    model_path = os.path.join(upload_dir, f"best_model_{session.id}.joblib")
    joblib.dump(mock_model, model_path)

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
        
    await db_session.commit()

    return str(user.id), str(session.id), str(dataset.id), user.email

@pytest.mark.asyncio
async def test_health_and_readiness_endpoints(client):
    """Test public health and readiness check routes."""
    res = await client.get("/health")
    assert res.status_code == status.HTTP_200_OK
    assert res.json()["status"] == "healthy"

    with patch("redis.asyncio.Redis.ping", new_callable=AsyncMock) as mock_ping:
        mock_ping.return_value = True
        res = await client.get("/ready")
        assert res.status_code in (status.HTTP_200_OK, status.HTTP_503_SERVICE_UNAVAILABLE)
        data = res.json()
        assert "status" in data
        assert "components" in data
        assert data["components"]["database"] == "healthy"

@pytest.mark.asyncio
async def test_logging_middleware_headers(client):
    """Test that the request/response logging middleware injects latency header."""
    res = await client.get("/health")
    assert "X-Process-Time" in res.headers
    val = res.headers["X-Process-Time"].replace("s", "")
    assert float(val) >= 0.0

@pytest.mark.asyncio
async def test_prediction_logging_in_db(client, db_session, monitoring_env_setup):
    """Verify that prediction requests and outputs are successfully saved to PostgreSQL."""
    user_id, session_id, dataset_id, email = monitoring_env_setup

    token = create_access_token(data={"sub": email, "role": "analyst"})
    headers = {"Authorization": f"Bearer {token}"}

    payload = {
        "session_id": session_id,
        "features": {"income": 60000.0, "age": 30.0},
        "explain": False
    }

    res = await client.post("/api/v1/serving/predict", json=payload, headers=headers)
    assert res.status_code == status.HTTP_200_OK

    # Query PredictionLog
    stmt = select(PredictionLog).where(PredictionLog.session_id == uuid.UUID(session_id))
    result = await db_session.execute(stmt)
    logs = result.scalars().all()
    assert len(logs) >= 1
    log = logs[0]
    assert log.features_input["income"] == 60000.0
    assert log.features_input["age"] == 30.0
    assert "prediction" in log.prediction_output
    assert log.latency_ms > 0.0

@pytest.mark.asyncio
async def test_drift_detection_route(client, db_session, monitoring_env_setup):
    """Verify evidently drift analysis behaves as expected."""
    user_id, session_id, dataset_id, email = monitoring_env_setup

    token = create_access_token(data={"sub": email, "role": "analyst"})
    headers = {"Authorization": f"Bearer {token}"}

    res = await client.get(f"/api/v1/serving/{session_id}/drift", headers=headers)
    assert res.status_code == status.HTTP_200_OK
    assert res.json()["status"] == "skipped"

    # Add 5 dummy prediction logs to database to satisfy minimum sample count
    for i in range(5):
        log = PredictionLog(
            session_id=uuid.UUID(session_id),
            features_input={"income": 50000.0 + i*1000, "age": 30.0 + i},
            prediction_output={"prediction": 1},
            latency_ms=10.0
        )
        db_session.add(log)
    await db_session.commit()

    res = await client.get(f"/api/v1/serving/{session_id}/drift", headers=headers)
    if res.status_code != 200:
        print("FAIL DETAILS:", res.status_code, res.text)
    assert res.status_code == status.HTTP_200_OK
    data = res.json()
    assert data["status"] == "success"
    assert "drift_detected" in data
    assert "metrics" in data
