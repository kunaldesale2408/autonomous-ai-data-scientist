import asyncio
import uuid
import concurrent.futures
from celery import shared_task
from sqlalchemy import update
from src.tasks.celery_app import celery_app
from src.database import AsyncSessionLocal
from src.auth.models import Dataset, Session
from src.ingestion.inference import infer_schema
from src.logger import logger

def execute_async(coro):
    """Run a coroutine, managing event loop context safely in both threaded and event-loop-active test environments."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(asyncio.run, coro)
            return future.result()
    else:
        return asyncio.run(coro)

async def update_db_metadata(dataset_id: uuid.UUID, session_id: uuid.UUID, schema_data: dict) -> None:
    """Asynchronously write schema definition and update session status in DB."""
    async with AsyncSessionLocal() as session:
        async with session.begin():
            # Update dataset schema definition
            await session.execute(
                update(Dataset)
                .where(Dataset.id == dataset_id)
                .values(schema_definition=schema_data)
            )
            # Update session status
            await session.execute(
                update(Session)
                .where(Session.id == session_id)
                .values(status="ingested")
            )
        logger.info(f"Database updated for Dataset: {dataset_id} & Session: {session_id}")

@celery_app.task(name="src.tasks.pipeline.process_dataset_task", bind=True)
def process_dataset_task(self, dataset_id_str: str, session_id_str: str, file_path: str) -> dict:
    """Celery task to run schema inference and trigger full LangGraph agent orchestration."""
    logger.info(f"Starting Celery async processing task. Task ID: {self.request.id}")
    dataset_id = uuid.UUID(dataset_id_str)
    session_id = uuid.UUID(session_id_str)
    
    try:
        # Run CPU-bound schema inference
        schema_data = infer_schema(file_path)
        
        # Write metadata results back to Postgres asynchronously
        execute_async(update_db_metadata(dataset_id, session_id, schema_data))
        
        # Trigger full LangGraph orchestration pipeline asynchronously
        from src.tasks.orchestrator import run_pipeline_orchestrator
        final_state = execute_async(run_pipeline_orchestrator(session_id_str, file_path))
        
        logger.info(f"LangGraph Orchestrator completed for Session: {session_id_str}. Status: {final_state.get('status')}")
        return {
            "status": final_state.get("status", "completed"),
            "schema": schema_data,
            "errors": final_state.get("errors", [])
        }
        
    except Exception as e:
        logger.exception(f"Ingestion task failed for Dataset: {dataset_id_str}. Error: {e}")
        
        # Fail the session in the database
        async def fail_session():
            async with AsyncSessionLocal() as session:
                async with session.begin():
                    await session.execute(
                        update(Session)
                        .where(Session.id == session_id)
                        .values(status="failed")
                    )
        execute_async(fail_session())
        
        raise


@celery_app.task(name="src.tasks.pipeline.run_batch_prediction_task", bind=True)
def run_batch_prediction_task(self, session_id_str: str, features_list: list[dict], explain: bool) -> dict:
    """Celery task to run batch predictions in the background using the specified session's model."""
    logger.info(f"Starting Celery async batch prediction task. Task ID: {self.request.id}")
    
    # We import serving functions dynamically to avoid circular imports
    from src.serving.router import preprocess_row, get_shap_explanation
    import joblib
    import json
    import os
    import pandas as pd
    import numpy as np
    import uuid
    from sqlalchemy.future import select
    from src.database import AsyncSessionLocal
    from src.auth.models import Dataset

    # 1. Fetch dataset details from Postgres
    session_id = uuid.UUID(session_id_str)
    
    async def get_dataset():
        async with AsyncSessionLocal() as session:
            result = await session.execute(select(Dataset).where(Dataset.session_id == session_id))
            return result.scalars().first()
            
    dataset = execute_async(get_dataset())
    if not dataset:
        raise ValueError(f"Dataset not found for session {session_id_str}")

    upload_dir = os.path.dirname(dataset.file_path)
    model_path = os.path.join(upload_dir, f"best_model_{session_id_str}.joblib")
    preprocessing_path = os.path.join(upload_dir, f"preprocessing_{session_id_str}.json")
    feature_file_path = os.path.join(upload_dir, f"feature_{session_id_str}.parquet")

    if not os.path.exists(model_path) or not os.path.exists(preprocessing_path):
        raise FileNotFoundError("Trained model or preprocessing metadata files are missing.")

    # 2. Load model and meta
    model = joblib.load(model_path)
    with open(preprocessing_path, "r") as f:
        meta = json.load(f)

    # 3. Load background dataset if SHAP explanations requested
    X_bg = None
    target_col = dataset.schema_definition.get("understanding_report", {}).get("target_column")
    if explain and os.path.exists(feature_file_path):
        df_bg = pd.read_parquet(feature_file_path)
        X_bg = df_bg.drop(columns=[target_col]) if target_col in df_bg.columns else df_bg

    predictions = []
    explanations = []

    # 4. Preprocess and predict row-by-row
    for row in features_list:
        try:
            X_input = preprocess_row(row, meta)
            raw_pred = model.predict(X_input)[0]
            pred = raw_pred.item() if hasattr(raw_pred, "item") else raw_pred
            predictions.append(pred)

            if explain and X_bg is not None:
                exp = get_shap_explanation(model, X_input, X_bg)
                explanations.append(exp)
            else:
                explanations.append(None)
        except Exception as e:
            logger.warning(f"Failed to predict row: {e}")
            predictions.append(None)
            explanations.append({"error": str(e)})

    return {
        "session_id": session_id_str,
        "predictions": predictions,
        "explanations": explanations if explain else None
    }
