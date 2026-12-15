import os
import uuid
import json
import joblib
import pandas as pd
import numpy as np
import shap
from fastapi import APIRouter, HTTPException, Depends, status, Request
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
from sqlalchemy.future import select
from sqlalchemy.ext.asyncio import AsyncSession
from src.database import AsyncSessionLocal, get_db
from src.auth.models import Dataset, Session, User, Experiment, PredictionLog
from src.auth.security import get_current_user
from src.logger import logger
from src.limiter import limiter

router = APIRouter(prefix="/serving", tags=["Model Serving & Inference"])

# --- SCHEMAS ---

class PredictionRequest(BaseModel):
    session_id: str = Field(..., description="The session ID associated with the trained model.")
    features: Dict[str, Any] = Field(..., description="Key-value mapping of feature values to run prediction against.")
    explain: bool = Field(False, description="Flag to request local explainability contributions (SHAP values).")

class PredictionResponse(BaseModel):
    session_id: str
    prediction: Any
    explanation: Optional[Dict[str, Any]] = None

# --- HELPERS ---

def preprocess_row(features_dict: dict, meta: dict) -> pd.DataFrame:
    """Preprocess a single incoming row of features using saved pipeline metadata."""
    # Convert to 1-row DataFrame
    df = pd.DataFrame([features_dict])
    
    # 1. Datetime Extraction
    for col, dt_meta in meta.get("datetime_cols", {}).items():
        if col in df.columns:
            try:
                dt_series = pd.to_datetime(df[col], errors="coerce")
                year_median = dt_meta.get("year_median", 2026.0)
                df[f"{col}_year"] = dt_series.dt.year.fillna(year_median).astype(int)
                df[f"{col}_month"] = dt_series.dt.month.fillna(1).astype(int)
                df[f"{col}_day"] = dt_series.dt.day.fillna(1).astype(int)
                df[f"{col}_dayofweek"] = dt_series.dt.dayofweek.fillna(0).astype(int)
                df[f"{col}_hour"] = dt_series.dt.hour.fillna(0).astype(int)
                df = df.drop(columns=[col])
            except Exception as e:
                logger.warning(f"Failed to parse datetime during inference for '{col}': {e}")

    # 2. Skew Transform (log1p)
    for col in meta.get("skewed_cols", []):
        if col in df.columns:
            try:
                df[col] = np.log1p(df[col].astype(float))
            except Exception as e:
                logger.warning(f"Failed to log-scale skewed column '{col}': {e}")

    # 3. Categorical Encoding (One-Hot Encoding)
    # Build the dummy columns from the training-time feature names. Calling
    # pd.get_dummies(drop_first=True) on a single row would drop the only
    # category present, so every input would encode as the baseline category.
    final_features = meta.get("final_features", [])
    claimed = set()
    # Longest names first so "plan_type_x" is not claimed by a "plan" column
    for col in sorted(meta.get("categorical_cols", []), key=len, reverse=True):
        if col in df.columns:
            prefix = f"{col}_"
            values = df[col].astype(str)
            for feat in final_features:
                if feat.startswith(prefix) and feat not in claimed:
                    df[feat] = (values == feat[len(prefix):]).astype(int)
                    claimed.add(feat)
            df = df.drop(columns=[col])

    # 4. Drop low-variance columns
    for col in meta.get("dropped_cols", []):
        if col in df.columns:
            df = df.drop(columns=[col])

    # 5. Column Alignment with final features
    for col in final_features:
        if col not in df.columns:
            df[col] = 0
            
    df = df[final_features]

    # 6. Standard Scaling
    for col, scale in meta.get("scaling_params", {}).items():
        if col in df.columns:
            mean = scale["mean"]
            std = scale["std"]
            if std > 0:
                df[col] = (df[col].astype(float) - mean) / std

    return df

def get_shap_explanation(model, X_input: pd.DataFrame, X_bg: pd.DataFrame) -> Dict[str, Any]:
    """Calculate local SHAP values for the single input row using X_bg as background."""
    try:
        # Determine explainer type
        try:
            explainer = shap.TreeExplainer(model)
            shap_raw = explainer(X_input)
        except Exception:
            try:
                explainer = shap.LinearExplainer(model, X_bg)
                shap_raw = explainer(X_input)
            except Exception:
                bg_sample = shap.kmeans(X_bg, min(5, len(X_bg))) if len(X_bg) > 5 else X_bg
                explainer = shap.KernelExplainer(model.predict, bg_sample)
                shap_raw = explainer.shap_values(X_input)

        # Normalize outputs (handling class lists or 3D arrays)
        if hasattr(shap_raw, "values"):
            shap_values_array = shap_raw.values
            base_value = shap_raw.base_values
        else:
            shap_values_array = shap_raw
            base_value = getattr(explainer, "expected_value", 0.0)

        # Handle classification shapes
        if isinstance(shap_values_array, list):
            shap_values_array = shap_values_array[1] if len(shap_values_array) > 1 else shap_values_array[0]
        elif len(shap_values_array.shape) == 3:
            shap_values_array = shap_values_array[:, :, 1] if shap_values_array.shape[2] > 1 else shap_values_array[:, :, 0]

        # Extract base expected value for positive class if it's multiclass/multidimensional
        if isinstance(base_value, (list, np.ndarray)):
            base_val_arr = np.array(base_value)
            if len(base_val_arr.shape) == 2:  # (samples, classes)
                base_value = base_val_arr[:, 1] if base_val_arr.shape[1] > 1 else base_val_arr[:, 0]
            elif len(base_val_arr.shape) == 1:  # (classes,) or (samples,)
                if len(base_val_arr) == len(X_input):
                    pass
                else:
                    base_value = base_val_arr[1] if len(base_val_arr) > 1 else base_val_arr[0]

        # Extract values for the single row
        row_contributions = {str(col): float(shap_values_array[0, idx]) for idx, col in enumerate(X_input.columns)}
        
        # Parse scalar base values
        if isinstance(base_value, (list, np.ndarray)):
            base_val_scalar = float(base_value[0])
        else:
            base_val_scalar = float(base_value)

        return {
            "base_value": base_val_scalar,
            "contributions": row_contributions
        }
    except Exception as e:
        logger.exception("Failed to calculate local SHAP explanation during inference serving.")
        return {"error": f"SHAP Calculation Error: {str(e)}"}

# --- ROUTES ---

@router.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
@limiter.limit("60/minute")
async def predict_serving(
    request: Request,
    payload: PredictionRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """Serve real-time predictions and optional local explanations for a trained model."""
    import time
    start_time = time.time()
    session_id = payload.session_id
    
    # 1. Fetch Dataset record to locate paths
    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session ID UUID format."
        )
    
    # Verify Session ownership
    result = await db.execute(select(Session).where(Session.id == session_uuid))
    sess_row = result.scalars().first()
    if not sess_row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found."
        )
    if sess_row.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this session's model serving."
        )

    result = await db.execute(select(Dataset).where(Dataset.session_id == session_uuid))
    dataset = result.scalars().first()
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset records not found for this session."
        )

    upload_dir = os.path.dirname(dataset.file_path)
    model_path = os.path.join(upload_dir, f"best_model_{session_id}.joblib")
    preprocessing_path = os.path.join(upload_dir, f"preprocessing_{session_id}.json")
    feature_file_path = os.path.join(upload_dir, f"feature_{session_id}.parquet")

    # 2. Check that the serialized files exist
    if not os.path.exists(model_path):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Trained model artifact not found. Please complete the model training stage first."
        )
    if not os.path.exists(preprocessing_path):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Preprocessing metadata artifact not found. Please complete the feature engineering stage first."
        )

    # 3. Load artifacts
    try:
        model = joblib.load(model_path)
        with open(preprocessing_path, "r") as f:
            preprocessing_meta = json.load(f)
    except Exception as e:
        logger.exception("Failed to load model or preprocessing artifacts.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error loading model artifacts: {str(e)}"
        )

    # 4. Check for missing features
    # Collect expected features that are NOT generated (i.e. OHE dummies or year/month components)
    final_features = preprocessing_meta.get("final_features", [])
    raw_keys = set(payload.features.keys())
    
    # Map back original columns to verify input payload
    original_cols = set(dataset.schema_definition.get("columns", {}).keys())
    target_col = dataset.schema_definition.get("understanding_report", {}).get("target_column")
    expected_inputs = {col for col in original_cols if col != target_col}
    
    missing_inputs = expected_inputs - raw_keys
    if missing_inputs:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Missing expected input features: {list(missing_inputs)}"
        )

    # 5. Preprocess Row
    try:
        X_input = preprocess_row(payload.features, preprocessing_meta)
    except Exception as e:
        logger.exception("Error occurred during preprocessing of the inference row.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Error preprocessing features: {str(e)}"
        )

    # 6. Run prediction
    try:
        raw_pred = model.predict(X_input)[0]
        # Convert numpy types to native Python types for JSON compatibility
        prediction = raw_pred.item() if hasattr(raw_pred, "item") else raw_pred
    except Exception as e:
        logger.exception("Model prediction failed.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model execution failed: {str(e)}"
        )

    # 7. Calculate SHAP Explanation if requested
    explanation = None
    if payload.explain:
        if not os.path.exists(feature_file_path):
            explanation = {"error": "Background dataset not found. Cannot calculate SHAP explanations."}
        else:
            try:
                df_bg = pd.read_parquet(feature_file_path)
                X_bg = df_bg.drop(columns=[target_col]) if target_col in df_bg.columns else df_bg
                explanation = get_shap_explanation(model, X_input, X_bg)
            except Exception as e:
                explanation = {"error": f"Failed to calculate explanation: {str(e)}"}

    latency_ms = (time.time() - start_time) * 1000.0

    try:
        log_entry = PredictionLog(
            session_id=session_uuid,
            features_input=payload.features,
            prediction_output={"prediction": prediction},
            explanation=explanation,
            latency_ms=latency_ms
        )
        db.add(log_entry)
        await db.commit()
        logger.info(f"Logged prediction to DB for Session: {session_id}. Latency: {latency_ms:.2f}ms")
    except Exception as db_err:
        logger.error(f"Failed to save prediction log to database: {db_err}")

    return PredictionResponse(
        session_id=session_id,
        prediction=prediction,
        explanation=explanation
    )

# --- ADDITIONAL SCHEMAS FOR BATCH PREDICTION & INFO ---

class BatchPredictionRequest(BaseModel):
    session_id: str = Field(..., description="The session ID associated with the trained model.")
    features: List[Dict[str, Any]] = Field(..., description="List of feature value mappings.")
    explain: bool = Field(False, description="Flag to request local explainability contributions (SHAP values) for each record.")

class BatchPredictionResponse(BaseModel):
    session_id: str
    task_id: Optional[str] = None
    predictions: Optional[List[Any]] = None
    explanations: Optional[List[Optional[Dict[str, Any]]]] = None

class ModelInfoResponse(BaseModel):
    session_id: str
    mlflow_run_id: str
    problem_type: str
    model_name: str
    metrics: Optional[Dict[str, Any]] = None
    parameters: Optional[Dict[str, Any]] = None
    features: List[str] = Field(default_factory=list)

# --- ADDITIONAL ROUTES ---

@router.post("/predict/batch", response_model=BatchPredictionResponse, status_code=status.HTTP_200_OK)
async def predict_serving_batch(
    payload: BatchPredictionRequest,
    async_mode: bool = False,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """Serve batch predictions synchronously for small payloads or asynchronously via Celery for large runs."""
    session_id = payload.session_id
    
    # 1. Fetch Session to verify ownership
    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session ID UUID format."
        )
        
    result = await db.execute(select(Session).where(Session.id == session_uuid))
    sess_row = result.scalars().first()
    if not sess_row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found."
        )
    if sess_row.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this session's model serving."
        )

    # 2. Check if async_mode is requested or batch size is large (> 100 rows)
    if async_mode or len(payload.features) > 100:
        # Trigger async Celery task
        from src.tasks.pipeline import run_batch_prediction_task
        task = run_batch_prediction_task.delay(session_id, payload.features, payload.explain)
        return BatchPredictionResponse(
            session_id=session_id,
            task_id=task.id
        )

    # 3. Synchronous execution for small batches
    result_dataset = await db.execute(select(Dataset).where(Dataset.session_id == session_uuid))
    dataset = result_dataset.scalars().first()
    if not dataset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset records not found for this session."
        )

    upload_dir = os.path.dirname(dataset.file_path)
    model_path = os.path.join(upload_dir, f"best_model_{session_id}.joblib")
    preprocessing_path = os.path.join(upload_dir, f"preprocessing_{session_id}.json")
    feature_file_path = os.path.join(upload_dir, f"feature_{session_id}.parquet")

    if not os.path.exists(model_path) or not os.path.exists(preprocessing_path):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Trained model or preprocessing artifacts not found."
        )

    try:
        model = joblib.load(model_path)
        with open(preprocessing_path, "r") as f:
            preprocessing_meta = json.load(f)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error loading model artifacts: {str(e)}"
        )

    # Validate schema for all rows
    original_cols = set(dataset.schema_definition.get("columns", {}).keys())
    target_col = dataset.schema_definition.get("understanding_report", {}).get("target_column")
    expected_inputs = {col for col in original_cols if col != target_col}

    for idx, row in enumerate(payload.features):
        missing = expected_inputs - set(row.keys())
        if missing:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Row {idx} is missing expected input features: {list(missing)}"
            )

    # Load background dataset if SHAP explanations requested
    X_bg = None
    if payload.explain and os.path.exists(feature_file_path):
        try:
            df_bg = pd.read_parquet(feature_file_path)
            X_bg = df_bg.drop(columns=[target_col]) if target_col in df_bg.columns else df_bg
        except Exception as e:
            logger.warning(f"Failed to load background dataset for SHAP: {e}")

    predictions = []
    explanations = []

    for row in payload.features:
        try:
            X_input = preprocess_row(row, preprocessing_meta)
            raw_pred = model.predict(X_input)[0]
            pred = raw_pred.item() if hasattr(raw_pred, "item") else raw_pred
            predictions.append(pred)

            if payload.explain and X_bg is not None:
                exp = get_shap_explanation(model, X_input, X_bg)
                explanations.append(exp)
            else:
                explanations.append(None)
        except Exception as e:
            logger.warning(f"Sync prediction failed for a row: {e}")
            predictions.append(None)
            explanations.append({"error": str(e)})

    return BatchPredictionResponse(
        session_id=session_id,
        predictions=predictions,
        explanations=explanations if payload.explain else None
    )

@router.post("/{session_id}/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
@limiter.limit("60/minute")
async def predict_serving_rest(
    session_id: str,
    request: Request,
    payload: PredictionRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """RESTful route to serve predictions using session ID in the path."""
    payload.session_id = session_id
    return await predict_serving(request, payload, current_user, db)

@router.post("/{session_id}/predict/batch", response_model=BatchPredictionResponse, status_code=status.HTTP_200_OK)
async def predict_serving_batch_rest(
    session_id: str,
    payload: BatchPredictionRequest,
    async_mode: bool = False,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """RESTful route to serve batch predictions using session ID in the path."""
    payload.session_id = session_id
    return await predict_serving_batch(payload, async_mode, current_user, db)

@router.get("/{session_id}/model-info", response_model=ModelInfoResponse, status_code=status.HTTP_200_OK)
async def get_model_info(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """Retrieve registered model information, metrics, hyperparameters, and features list."""
    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session ID UUID format."
        )

    # Verify Session ownership
    result = await db.execute(select(Session).where(Session.id == session_uuid))
    sess_row = result.scalars().first()
    if not sess_row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found."
        )
    if sess_row.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this session's model info."
        )

    # Fetch Experiment row
    result_exp = await db.execute(select(Experiment).where(Experiment.session_id == session_uuid))
    experiment = result_exp.scalars().first()
    if not experiment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No trained model metadata registered for this session."
        )

    # Fetch preprocessing features list
    result_dataset = await db.execute(select(Dataset).where(Dataset.session_id == session_uuid))
    dataset = result_dataset.scalars().first()
    features = []
    if dataset:
        upload_dir = os.path.dirname(dataset.file_path)
        preprocessing_path = os.path.join(upload_dir, f"preprocessing_{session_id}.json")
        if os.path.exists(preprocessing_path):
            try:
                with open(preprocessing_path, "r") as f:
                    preprocessing_meta = json.load(f)
                features = preprocessing_meta.get("final_features", [])
            except Exception:
                pass

    return ModelInfoResponse(
        session_id=session_id,
        mlflow_run_id=experiment.mlflow_run_id,
        problem_type=experiment.problem_type,
        model_name=experiment.model_name,
        metrics=experiment.metrics,
        parameters=experiment.parameters,
        features=features
    )

@router.get("/tasks/{task_id}", status_code=status.HTTP_200_OK)
async def get_serving_task_status(
    task_id: str,
    current_user: User = Depends(get_current_user)
):
    """Check background batch inference task status and retrieve predictions if completed."""
    from celery.result import AsyncResult
    from src.tasks.celery_app import celery_app

    res = AsyncResult(task_id, app=celery_app)
    if res.state == "SUCCESS":
        return {
            "task_id": task_id,
            "status": "SUCCESS",
            "result": res.result
        }
    elif res.state == "FAILURE":
        return {
            "task_id": task_id,
            "status": "FAILURE",
            "error": str(res.result)
        }
    else:
        return {
            "task_id": task_id,
            "status": res.state,
            "result": None
        }


@router.get("/{session_id}/drift", status_code=status.HTTP_200_OK)
async def check_data_drift(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """Run data drift detection using Evidently to compare production predictions against baseline training data."""
    from evidently.legacy.report import Report
    from evidently.legacy.metric_preset import DataDriftPreset

    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session ID UUID format."
        )

    # 1. Verify session ownership
    result = await db.execute(select(Session).where(Session.id == session_uuid))
    sess_row = result.scalars().first()
    if not sess_row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    if sess_row.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    # 2. Get baseline training data (reference dataset)
    result_dataset = await db.execute(select(Dataset).where(Dataset.session_id == session_uuid))
    dataset = result_dataset.scalars().first()
    if not dataset or not os.path.exists(dataset.file_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Baseline dataset file not found.")

    # Load baseline dataset
    try:
        ref_df = pd.read_parquet(dataset.file_path) if dataset.file_path.endswith(".parquet") else pd.read_csv(dataset.file_path, low_memory=False)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to read baseline dataset: {e}")

    # 3. Retrieve logged predictions (current dataset)
    result_logs = await db.execute(select(PredictionLog).where(PredictionLog.session_id == session_uuid))
    logs = result_logs.scalars().all()
    if len(logs) < 5:
        return {
            "status": "skipped",
            "message": f"Inference log contains only {len(logs)} records. At least 5 records are required to perform statistical drift analysis.",
            "drift_detected": False,
            "metrics": {}
        }

    # Reconstruct current dataset DataFrame from logs
    current_rows = [log.features_input for log in logs]
    curr_df = pd.DataFrame(current_rows)

    # 4. Separate target column if present
    target_col = dataset.schema_definition.get("understanding_report", {}).get("target_column")
    if target_col in ref_df.columns:
        ref_df = ref_df.drop(columns=[target_col])
    if target_col in curr_df.columns:
        curr_df = curr_df.drop(columns=[target_col])

    # Align columns
    common_cols = list(set(ref_df.columns) & set(curr_df.columns))
    if not common_cols:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No matching features found between training and inference data.")

    ref_df = ref_df[common_cols]
    curr_df = curr_df[common_cols]

    # 5. Run Evidently Data Drift Report
    try:
        data_drift_report = Report(metrics=[DataDriftPreset()])
        data_drift_report.run(reference_data=ref_df, current_data=curr_df)
        report_dict = data_drift_report.as_dict()
    except Exception as e:
        logger.exception("Evidently drift report execution failed.")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Drift analysis failed: {e}")

    # Parse key metrics from Evidently JSON dict
    metrics_summary = {}
    drift_detected = False
    number_of_drifted_features = 0
    drift_share = 0.0
    total_features = len(common_cols)

    try:
        metrics_list = report_dict.get("metrics", [])
        for metric in metrics_list:
            if metric.get("metric") == "DatasetDriftMetric":
                result_data = metric.get("result", {})
                # Evidently reports drift per column, not per "feature"
                number_of_drifted_features = result_data.get("number_of_drifted_columns", 0)
                drift_share = result_data.get(
                    "share_of_drifted_columns",
                    number_of_drifted_features / total_features if total_features > 0 else 0.0,
                )
                drift_detected = result_data.get("dataset_drift", False)
                break

        metrics_summary = {
            "drift_share": drift_share,
            "number_of_drifted_features": number_of_drifted_features,
            "total_features": total_features
        }
    except Exception as parse_err:
        logger.warning(f"Failed to parse Evidently report metrics: {parse_err}")

    # Alerting stub
    if drift_detected:
        logger.warning(
            f"[ALERT-DRIFT] Data drift detected for session: {session_id}! "
            f"Drifted features: {number_of_drifted_features} / {total_features}"
        )

    return {
        "status": "success",
        "drift_detected": drift_detected,
        "metrics": metrics_summary,
        "raw_report": report_dict
    }
