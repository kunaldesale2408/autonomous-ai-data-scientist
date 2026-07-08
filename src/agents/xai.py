import os
import uuid
import pandas as pd
import numpy as np
import shap
from sqlalchemy import update, select
from src.database import AsyncSessionLocal
from src.auth.models import Dataset, Session, Experiment
from src.agents.base import BaseAgent
from src.agents.state import PipelineState
from src.logger import logger

class XAIAgent(BaseAgent):
    """LangGraph agent that computes local and global SHAP explainability reports and registers them to PostgreSQL."""

    def __init__(self, name: str = "XAIAgent", timeout: int = 180):
        super().__init__(name=name, timeout=timeout)

    def _get_explainer(self, model, X_sample: pd.DataFrame):
        """Robust SHAP explainer factory selecting the optimal engine and utilizing KMeans background fallbacks."""
        logger.info(f"[{self.name}] Instantiating SHAP explainer for model class: {model.__class__.__name__}")
        try:
            # 1. Try TreeExplainer (fastest for trees)
            return shap.TreeExplainer(model)
        except Exception:
            pass

        try:
            # 2. Try LinearExplainer
            return shap.LinearExplainer(model, X_sample)
        except Exception:
            pass

        try:
            # 3. Try Generic Explainer
            return shap.Explainer(model, X_sample)
        except Exception:
            pass

        # 4. Fallback to KernelExplainer using KMeans background reduction
        logger.warning(f"[{self.name}] Falling back to KernelExplainer with compressed background...")
        bg_sample = shap.kmeans(X_sample, min(5, len(X_sample))) if len(X_sample) > 5 else X_sample
        return shap.KernelExplainer(model.predict, bg_sample)

    async def _write_xai_report_to_db(self, mlflow_run_id: str, shap_report: dict) -> None:
        """Append SHAP explainability report to the Experiment.metrics JSON column in PostgreSQL."""
        async with AsyncSessionLocal() as db:
            async with db.begin():
                result = await db.execute(
                    select(Experiment).where(Experiment.mlflow_run_id == mlflow_run_id)
                )
                experiment = result.scalars().first()
                if experiment:
                    metrics = experiment.metrics or {}
                    metrics["shap_report"] = shap_report
                    
                    await db.execute(
                        update(Experiment)
                        .where(Experiment.id == experiment.id)
                        .values(metrics=metrics)
                    )
                    logger.info(f"SHAP report appended to database Experiment record: {mlflow_run_id}")

    async def _execute(self, state: PipelineState) -> PipelineState:
        session_id = state.get("session_id")
        dataset_path = state.get("dataset_path")
        model = state.get("best_model")
        mlflow_run_id = state.get("mlflow_run_id")

        if model is None:
            raise ValueError("No trained model found in PipelineState. Cannot run XAI explanations.")

        # 1. Load engineered features
        if state.get("feature_df") is None:
            logger.info(f"[{self.name}] Loading engineered features from: {dataset_path}")
            df = pd.read_parquet(dataset_path) if dataset_path.endswith(".parquet") else pd.read_csv(dataset_path, low_memory=False)
            state["feature_df"] = df
        else:
            df = state["feature_df"].copy()

        # 2. Retrieve target variable to separate features
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Dataset).where(Dataset.session_id == uuid.UUID(session_id))
            )
            dataset = result.scalars().first()
            schema = dataset.schema_definition

        target_col = schema.get("understanding_report", {}).get("target_column")
        if not target_col or target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' missing in feature dataset.")

        X = df.drop(columns=[target_col])

        # Select a sample of test set for SHAP evaluation (e.g. first 20 rows of holdout)
        from sklearn.model_selection import train_test_split
        _, X_test, _, _ = train_test_split(X, df[target_col], test_size=0.2, random_state=42)
        X_sample = X_test.head(20)

        # 3. Instantiate explainer and calculate SHAP values
        explainer = self._get_explainer(model, X_sample)
        
        logger.info(f"[{self.name}] Computing SHAP values for sample...")
        
        # Calculate raw SHAP values
        if isinstance(explainer, shap.KernelExplainer):
            shap_raw = explainer.shap_values(X_sample)
        else:
            shap_raw = explainer(X_sample)

        # Format and normalize SHAP output format differences
        # shap_values could be a shap.Explanation object or a numpy array (for classifiers, it could have shape [samples, features, classes])
        if hasattr(shap_raw, "values"):
            shap_values_array = shap_raw.values
            base_values = shap_raw.base_values
        else:
            shap_values_array = shap_raw
            base_values = getattr(explainer, "expected_value", 0.0)

        # Handle multiclass/binary class dimensions (SHAP lists values per class)
        if isinstance(shap_values_array, list):
            # For classification, default to explaining the positive class (class 1)
            shap_values_array = shap_values_array[1] if len(shap_values_array) > 1 else shap_values_array[0]
        elif len(shap_values_array.shape) == 3:  # (samples, features, classes)
            shap_values_array = shap_values_array[:, :, 1] if shap_values_array.shape[2] > 1 else shap_values_array[:, :, 0]

        # Extract base expected value for positive class if it's multiclass/multidimensional
        if isinstance(base_values, (list, np.ndarray)):
            base_values_arr = np.array(base_values)
            if len(base_values_arr.shape) == 2:  # (samples, classes)
                base_values = base_values_arr[:, 1] if base_values_arr.shape[1] > 1 else base_values_arr[:, 0]
            elif len(base_values_arr.shape) == 1:  # (classes,) or (samples,)
                if len(base_values_arr) == len(X_sample):
                    pass
                else:
                    base_values = base_values_arr[1] if len(base_values_arr) > 1 else base_values_arr[0]

        # 4. Generate Global Feature Importances (mean absolute SHAP)
        mean_abs_shap = np.mean(np.abs(shap_values_array), axis=0)
        global_importance = {}
        for idx, col in enumerate(X_sample.columns):
            global_importance[str(col)] = float(mean_abs_shap[idx])
        
        # Sort global importances
        global_importance = dict(sorted(global_importance.items(), key=lambda x: x[1], reverse=True))

        # 5. Generate Local Explanations (first 3 rows)
        local_explanations = []
        num_local = min(3, len(X_sample))
        for i in range(num_local):
            row_contributions = {}
            for idx, col in enumerate(X_sample.columns):
                row_contributions[str(col)] = float(shap_values_array[i, idx])
            
            # Predict value
            row_pred = float(model.predict(X_sample.iloc[[i]])[0])
            
            local_explanations.append({
                "row_index": i,
                "base_value": float(base_values) if isinstance(base_values, (float, int)) else float(base_values[i]) if hasattr(base_values, "__getitem__") else float(base_values),
                "prediction": row_pred,
                "feature_values": {str(col): float(val) if isinstance(val, (int, float, np.number)) else str(val) for col, val in X_sample.iloc[i].to_dict().items()},
                "contributions": row_contributions
            })

        # Assemble full XAI Report
        shap_report = {
            "global_importance": global_importance,
            "local_explanations": local_explanations
        }

        # 6. Save report in PipelineState and PostgreSQL
        state["shap_values"] = shap_raw
        if state.get("eda_report") is None:
            state["eda_report"] = {}
        state["eda_report"]["shap_report"] = shap_report

        if mlflow_run_id:
            await self._write_xai_report_to_db(mlflow_run_id, shap_report)

        return state
