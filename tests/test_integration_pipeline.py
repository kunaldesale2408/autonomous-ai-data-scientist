import pytest
import os
import io
import uuid
import json
import joblib
import pandas as pd
import numpy as np
from unittest.mock import patch, AsyncMock, MagicMock
from sqlalchemy.future import select
from fastapi import status
from src.auth.models import User, Session, Dataset, UserRole, Experiment, PredictionLog
from src.auth.security import create_access_token
from src.tasks.pipeline import process_dataset_task
from src.agents.providers.base import LLMResponse

@pytest.fixture
async def integration_env_setup(db_session, tmp_path) -> tuple[str, str, str, str]:
    """Sets up a complete clean user, session, and raw uploaded dataset in the DB."""
    # 1. Create User
    unique_id = uuid.uuid4().hex[:8]
    user = User(
        email=f"integration_{unique_id}@example.com",
        hashed_password="hashed_pwd",
        role=UserRole.ANALYST
    )
    db_session.add(user)
    await db_session.flush()

    # 2. Create Session
    session = Session(
        user_id=user.id,
        status="uploaded"
    )
    db_session.add(session)
    await db_session.flush()

    # Write a balanced CSV file representing raw uploaded data
    raw_csv_path = os.path.join(tmp_path, f"raw_data_{session.id}.csv")
    np.random.seed(42)
    df_raw = pd.DataFrame({
        "income": np.random.normal(loc=60000.0, scale=12000.0, size=100),
        "age": np.random.normal(loc=35.0, scale=8.0, size=100),
        "label": [1, 0] * 50
    })
    df_raw.to_csv(raw_csv_path, index=False)

    # 3. Create Dataset record
    dataset = Dataset(
        session_id=session.id,
        user_id=user.id,
        file_name="raw_data.csv",
        file_path=raw_csv_path,
        file_size=1024,
        schema_definition={}  # Empty schema before pipeline runs
    )
    db_session.add(dataset)
    await db_session.commit()

    return str(user.id), str(session.id), str(dataset.id), user.email

@pytest.mark.asyncio
@patch("src.agents.providers.anthropic.AnthropicProvider.generate_async")
@patch("src.agents.providers.openai.OpenAIProvider.generate_async")
@patch("src.agents.providers.gemini.GeminiProvider.generate_async")
@patch("src.agents.providers.ollama.OllamaProvider.generate_async")
async def test_end_to_end_automl_pipeline_integration(
    mock_ollama, mock_gemini, mock_openai, mock_anthropic,
    client, db_session, integration_env_setup, tmp_path
):
    """Verify the entire AutoML workflow end-to-end: upload -> ingest -> train -> serve -> monitor."""
    user_id, session_id, dataset_id, email = integration_env_setup

    # Mock all LLM provider generate calls to return valid structured JSONs
    mock_responses = [
        # 1. Dataset Understanding Agent response
        LLMResponse(
            content=json.dumps({
                "problem_type": "classification",
                "target_column": "label",
                "summary": "Mocked dataset summary description",
                "key_insights": ["Insight A", "Insight B"],
                "potential_issues": []
            }),
            raw_response="...",
            token_usage={}
        ),
        # 2. EDA Agent response
        LLMResponse(
            content=json.dumps({
                "key_findings": ["Findings A"],
                "correlation_analysis": "Correlation description",
                "multicollinearity_warnings": [],
                "feature_engineering_recommendations": ["Log scale income"]
            }),
            raw_response="...",
            token_usage={}
        ),
        # 3. Feature Engineering Agent response
        LLMResponse(
            content=json.dumps({
                "datetime_transformations": [],
                "skewness_transformations": [{"column": "income", "method": "log1p"}],
                "categorical_encoding": [],
                "dropped_columns": [],
                "scaling": ["income", "age"]
            }),
            raw_response="...",
            token_usage={}
        ),
        # 4. Training Agent response
        LLMResponse(
            content=json.dumps({
                "recommended_model": "RandomForestClassifier",
                "hyperparameters": {"n_estimators": 10, "random_state": 42},
                "rationale": "Strong performance on tabular classification"
            }),
            raw_response="...",
            token_usage={}
        ),
        # 5. XAI Agent response
        LLMResponse(
            content=json.dumps({
                "global_importance": {"income": 0.6, "age": 0.4},
                "summary": "Income is the primary predictor."
            }),
            raw_response="...",
            token_usage={}
        )
    ]

    for mock_gen in [mock_anthropic, mock_openai, mock_gemini, mock_ollama]:
        mock_gen.side_effect = mock_responses

    # Retrieve raw dataset record
    result = await db_session.execute(select(Dataset).where(Dataset.id == uuid.UUID(dataset_id)))
    dataset = result.scalars().first()
    assert dataset is not None

    # Step 1: Run schema inference and update dataset schema definition
    from src.ingestion.inference import infer_schema
    from src.tasks.orchestrator import run_pipeline_orchestrator
    
    schema_data = infer_schema(dataset.file_path)
    dataset.schema_definition = schema_data
    db_session.add(dataset)
    
    # Set session status to ingested
    stmt = select(Session).where(Session.id == uuid.UUID(session_id))
    sess_result = await db_session.execute(stmt)
    sess_row = sess_result.scalars().first()
    sess_row.status = "ingested"
    await db_session.commit()

    # Mock AsyncSessionLocal to yield the test transaction db_session
    class MockSessionContextManager:
        async def __aenter__(self):
            return db_session
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            pass

    original_begin = getattr(db_session, "begin", None)
    db_session.begin = db_session.begin_nested

    try:
        with patch("src.agents.understanding.AsyncSessionLocal", return_value=MockSessionContextManager()), \
             patch("src.agents.training.AsyncSessionLocal", return_value=MockSessionContextManager()), \
             patch("src.tasks.orchestrator.AsyncSessionLocal", return_value=MockSessionContextManager()):
             
            # Step 2: Execute the full LangGraph AutoML orchestrator directly in same thread
            final_state = await run_pipeline_orchestrator(session_id, dataset.file_path)
            assert final_state["status"] == "completed"
    finally:
        if original_begin:
            db_session.begin = original_begin

    # Step 2b: Verify Session updated to completed
    stmt = select(Session).where(Session.id == uuid.UUID(session_id))
    session_result = await db_session.execute(stmt)
    sess_row = session_result.scalars().first()
    assert sess_row.status == "completed"

    # Step 3: Run real-time prediction using client
    token = create_access_token(data={"sub": email, "role": "analyst"})
    headers = {"Authorization": f"Bearer {token}"}
    
    payload = {
        "session_id": session_id,
        "features": {"income": 70000.0, "age": 35.0},
        "explain": True
    }
    
    pred_res = await client.post("/api/v1/serving/predict", json=payload, headers=headers)
    assert pred_res.status_code == status.HTTP_200_OK
    pred_data = pred_res.json()
    assert pred_data["session_id"] == session_id
    assert "prediction" in pred_data
    assert "explanation" in pred_data

    # Step 4: Verify prediction log saved in database
    stmt = select(PredictionLog).where(PredictionLog.session_id == uuid.UUID(session_id))
    logs_result = await db_session.execute(stmt)
    logs = logs_result.scalars().all()
    assert len(logs) >= 1
    assert logs[0].features_input["income"] == 70000.0

    # Step 5: Test data drift detection route (requires >= 5 logs)
    # Add 4 more dummy logs
    for i in range(4):
        log = PredictionLog(
            session_id=uuid.UUID(session_id),
            features_input={"income": 60000.0 + i*1000, "age": 30.0 + i},
            prediction_output={"prediction": 1},
            latency_ms=5.0
        )
        db_session.add(log)
    await db_session.commit()

    drift_res = await client.get(f"/api/v1/serving/{session_id}/drift", headers=headers)
    assert drift_res.status_code == status.HTTP_200_OK
    drift_data = drift_res.json()
    assert drift_data["status"] == "success"
    assert "drift_detected" in drift_data
