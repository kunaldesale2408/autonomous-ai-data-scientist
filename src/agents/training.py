import os
import uuid
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from xgboost import XGBClassifier, XGBRegressor
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sqlalchemy import update
from src.database import AsyncSessionLocal
from src.auth.models import Dataset, Session, Experiment
from src.agents.base import BaseAgent
from src.agents.state import PipelineState
from src.logger import logger
from src.config import settings

class ModelTrainingAgent(BaseAgent):
    """LangGraph agent that trains, tunes, evaluates, and registers models using MLflow and PostgreSQL."""

    # Training is deterministic and expensive: if it overruns its limit, retrying
    # would just repeat the same long job, so fail instead.
    retry_on_timeout = False

    def __init__(self, name: str = "ModelTrainingAgent", timeout: Optional[int] = None):
        super().__init__(name=name, timeout=timeout or settings.TRAINING_TIMEOUT)

    async def _retrieve_dataset_schema(self, session_id: str) -> dict:
        """Fetch schema and understanding report from PostgreSQL database."""
        async with AsyncSessionLocal() as db:
            from sqlalchemy.future import select
            session_uuid = uuid.UUID(session_id)
            result = await db.execute(
                select(Dataset).where(Dataset.session_id == session_uuid)
            )
            dataset = result.scalars().first()
            if not dataset or not dataset.schema_definition:
                raise ValueError(f"Dataset schema missing in DB for Session: {session_id}")
            return dataset.schema_definition

    async def _write_experiment_record(
        self, session_id: str, mlflow_run_id: str, problem_type: str, model_name: str, metrics: dict, parameters: dict
    ) -> None:
        """Write model experiment metadata to PostgreSQL experiments table."""
        async with AsyncSessionLocal() as db:
            async with db.begin():
                from sqlalchemy.future import select
                session_uuid = uuid.UUID(session_id)
                # Fetch user_id from session
                result = await db.execute(
                    select(Session).where(Session.id == session_uuid)
                )
                session_row = result.scalars().first()
                if not session_row:
                    raise ValueError(f"Session not found: {session_id}")
                
                experiment = Experiment(
                    session_id=session_uuid,
                    user_id=session_row.user_id,
                    mlflow_run_id=mlflow_run_id,
                    problem_type=problem_type,
                    model_name=model_name,
                    metrics=metrics,
                    parameters=parameters
                )
                db.add(experiment)
                
                # Update session status
                await db.execute(
                    update(Session)
                    .where(Session.id == session_uuid)
                    .values(status="completed")
                )
                logger.info(f"Registered Experiment in DB. Run ID: {mlflow_run_id}")

    def _evaluate_classifier(self, model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Compute classification evaluation metrics."""
        y_pred = model.predict(X_test)
        
        # Determine average type based on target cardinality
        is_binary = y_test.nunique() <= 2
        avg_mode = "binary" if is_binary else "weighted"
        
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, average=avg_mode, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, average=avg_mode, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, average=avg_mode, zero_division=0))
        }
        
        # Calculate ROC AUC gracefully
        try:
            if is_binary:
                if hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(X_test)[:, 1]
                    metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob))
                else:
                    metrics["roc_auc"] = float(roc_auc_score(y_test, y_pred))
        except Exception:
            metrics["roc_auc"] = 0.5
            
        return metrics

    def _evaluate_regressor(self, model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """Compute regression evaluation metrics."""
        y_pred = model.predict(X_test)
        mse = float(mean_squared_error(y_test, y_pred))
        return {
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "r2": float(r2_score(y_test, y_pred))
        }

    async def _execute(self, state: PipelineState) -> PipelineState:
        session_id = state.get("session_id")
        dataset_path = state.get("dataset_path")

        # 1. Load feature_df if not cached
        if state.get("feature_df") is None:
            logger.info(f"[{self.name}] Loading engineered features from: {dataset_path}")
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Engineered features file not found at: {dataset_path}")
            df = pd.read_parquet(dataset_path) if dataset_path.endswith(".parquet") else pd.read_csv(dataset_path, low_memory=False)
            state["feature_df"] = df
        else:
            df = state["feature_df"].copy()

        # 2. Retrieve target variable configuration from PostgreSQL schema
        schema = await self._retrieve_dataset_schema(session_id)
        target_col = schema.get("understanding_report", {}).get("target_column")
        problem_type = schema.get("understanding_report", {}).get("problem_type", "classification")

        if not target_col or target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' missing in feature dataset.")

        # Split features and labels
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # 80/20 train/test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 3. Configure local MLflow Tracking URI
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("autonomous-ai-data-scientist")

        best_model_obj = None
        best_run_id = None
        best_metrics = {}
        best_params = {}
        best_model_name = ""
        best_score = -float("inf")  # Optimization metric (F1 for Classification, R2 for Regression)

        # 4. Define candidate algorithms and grid parameters
        if problem_type == "classification":
            candidates = [
                {
                    "name": "LogisticRegression",
                    "class": LogisticRegression(max_iter=1000, random_state=42),
                    "grid": {"C": [0.1, 1.0, 10.0]}
                },
                {
                    "name": "RandomForestClassifier",
                    "class": RandomForestClassifier(random_state=42),
                    "grid": {"n_estimators": [50, 100], "max_depth": [5, 10]}
                },
                {
                    "name": "XGBClassifier",
                    "class": XGBClassifier(random_state=42, eval_metric="logloss"),
                    "grid": {"max_depth": [3, 6], "n_estimators": [50, 100]}
                }
            ]
        else:  # Regression
            candidates = [
                {
                    "name": "LinearRegression",
                    "class": LinearRegression(),
                    "grid": {}
                },
                {
                    "name": "RandomForestRegressor",
                    "class": RandomForestRegressor(random_state=42),
                    "grid": {"n_estimators": [50, 100], "max_depth": [5, 10]}
                },
                {
                    "name": "XGBRegressor",
                    "class": XGBRegressor(random_state=42),
                    "grid": {"max_depth": [3, 6], "n_estimators": [50, 100]}
                }
            ]

        # 5. Train, Optimize, and Log to MLflow
        for cand in candidates:
            model_name = cand["name"]
            logger.info(f"[{self.name}] Initiating tuning & training for: {model_name}")
            
            # Grid Search CV
            grid_search = GridSearchCV(
                estimator=cand["class"],
                param_grid=cand["grid"],
                cv=3,
                scoring="f1_weighted" if problem_type == "classification" else "r2",
                n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            best_tuned_model = grid_search.best_estimator_

            # Start MLflow run
            with mlflow.start_run(run_name=model_name) as run:
                run_id = run.info.run_id
                
                # Evaluate model on holdout test set
                if problem_type == "classification":
                    eval_metrics = self._evaluate_classifier(best_tuned_model, X_test, y_test)
                    score = eval_metrics["f1"]
                else:
                    eval_metrics = self._evaluate_regressor(best_tuned_model, X_test, y_test)
                    score = eval_metrics["r2"]

                # Log params, metrics, and models
                mlflow.log_params(grid_search.best_params_)
                mlflow.log_metrics(eval_metrics)
                
                # Log model artifacts based on class
                if "XGB" in model_name:
                    mlflow.xgboost.log_model(best_tuned_model, artifact_path="model")
                else:
                    mlflow.sklearn.log_model(best_tuned_model, artifact_path="model")

                logger.info(f"[{self.name}] Model {model_name} logged. Run ID: {run_id}. Holdout Score: {score:.4f}")

                # Keep track of the best candidate
                if score > best_score:
                    best_score = score
                    best_model_obj = best_tuned_model
                    best_run_id = run_id
                    best_metrics = eval_metrics
                    best_params = grid_search.best_params_
                    best_model_name = model_name

        # 6. Save best model object to disk (joblib)
        upload_dir = os.path.dirname(dataset_path)
        best_model_path = os.path.join(upload_dir, f"best_model_{session_id}.joblib")
        joblib.dump(best_model_obj, best_model_path)
        logger.info(f"[{self.name}] Best model '{best_model_name}' persisted to disk: {best_model_path}")

        # 7. Write Experiment details and update Session status to Postgres
        await self._write_experiment_record(
            session_id=session_id,
            mlflow_run_id=best_run_id,
            problem_type=problem_type,
            model_name=best_model_name,
            metrics=best_metrics,
            parameters=best_params
        )

        # 8. Update state values
        state["best_model"] = best_model_obj
        state["model_metrics"] = best_metrics
        state["mlflow_run_id"] = best_run_id

        return state
