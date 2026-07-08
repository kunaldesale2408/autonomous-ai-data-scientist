import os
import uuid
import pandas as pd
import numpy as np
from sqlalchemy import update
from src.database import AsyncSessionLocal
from src.auth.models import Dataset
from src.agents.base import BaseAgent
from src.agents.state import PipelineState
from src.logger import logger
from src.ingestion.inference import detect_csv_encoding

class FeatureEngineeringAgent(BaseAgent):
    """LangGraph agent that performs feature engineering and selection (scaling, encoding, skew transforms, datetime extraction, variance threshold)."""

    def __init__(self, name: str = "FeatureEngineeringAgent", timeout: int = 120):
        super().__init__(name=name, timeout=timeout)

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

    async def _execute(self, state: PipelineState) -> PipelineState:
        session_id = state.get("session_id")
        dataset_path = state.get("dataset_path")

        # 1. Load cleaned_df if not cached
        if state.get("cleaned_df") is None:
            logger.info(f"[{self.name}] Loading cleaned dataset from: {dataset_path}")
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Cleaned dataset file not found at: {dataset_path}")
            df = pd.read_parquet(dataset_path) if dataset_path.endswith(".parquet") else pd.read_csv(dataset_path, low_memory=False)
            state["cleaned_df"] = df
        else:
            df = state["cleaned_df"].copy()

        # 2. Retrieve metadata report
        schema = await self._retrieve_dataset_schema(session_id)
        target_col = schema.get("understanding_report", {}).get("target_column")
        columns_meta = schema.get("columns", {})

        # --- FEATURE ENGINEERING ---
        import json
        datetime_metadata = {}
        skewed_cols = []
        scaling_params = {}
        
        # A. Datetime Extraction
        datetime_cols = [col for col, meta in columns_meta.items() if meta.get("role") == "datetime" and col in df.columns]
        for col in datetime_cols:
            try:
                # Convert to datetime series
                dt_series = pd.to_datetime(df[col], errors="coerce")
                # Extract parts
                year_median = float(dt_series.dt.year.median() if not dt_series.dt.year.isna().all() else 2026.0)
                datetime_metadata[col] = {"year_median": year_median}
                
                df[f"{col}_year"] = dt_series.dt.year.fillna(year_median).astype(int)
                df[f"{col}_month"] = dt_series.dt.month.fillna(1).astype(int)
                df[f"{col}_day"] = dt_series.dt.day.fillna(1).astype(int)
                df[f"{col}_dayofweek"] = dt_series.dt.dayofweek.fillna(0).astype(int)
                df[f"{col}_hour"] = dt_series.dt.hour.fillna(0).astype(int)
                # Drop original column
                df = df.drop(columns=[col])
                logger.info(f"[{self.name}] Extracted datetime components from '{col}' and dropped original.")
            except Exception as e:
                logger.warning(f"[{self.name}] Failed to extract components from datetime column '{col}': {e}")

        # B. Mathematical Transformations: Log scaling for highly skewed columns (skew > 1.5)
        for col in df.columns:
            if col == target_col:
                continue
            
            # Check numerical columns
            if pd.api.types.is_numeric_dtype(df[col]):
                try:
                    skewVal = df[col].skew()
                    # If heavily positively skewed and non-negative
                    if pd.notna(skewVal) and skewVal > 1.5 and (df[col] >= 0).all():
                        df[col] = np.log1p(df[col])
                        skewed_cols.append(col)
                        logger.info(f"[{self.name}] Applied log1p transform to highly skewed column '{col}' (skew={skewVal:.2f})")
                except Exception as e:
                    logger.warning(f"[{self.name}] Failed to run skewness log transform on '{col}': {e}")

        # C. Categorical Encoding (One-Hot Encoding)
        # Find categorical columns remaining
        categorical_cols = [col for col in df.columns if col != target_col and not pd.api.types.is_numeric_dtype(df[col])]
        if categorical_cols:
            logger.info(f"[{self.name}] One-hot encoding categorical columns: {categorical_cols}")
            df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)

        # D. Scaling (StandardScaler normalization: (x - mean)/std)
        for col in df.columns:
            if col == target_col:
                continue
            
            if pd.api.types.is_numeric_dtype(df[col]):
                mean = float(df[col].mean())
                std = float(df[col].std())
                if pd.notna(std) and std > 0:
                    df[col] = (df[col] - mean) / std
                    scaling_params[col] = {"mean": mean, "std": std}
                    logger.debug(f"[{self.name}] Normalized numeric column '{col}' using standard scaler.")

        # --- FEATURE SELECTION ---
        
        # A. Low-Variance Filter (variance < 0.01)
        cols_to_drop = []
        for col in df.columns:
            if col == target_col:
                continue
            
            if pd.api.types.is_numeric_dtype(df[col]):
                var = df[col].var()
                if pd.notna(var) and var < 0.01:
                    cols_to_drop.append(col)
                    
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            logger.info(f"[{self.name}] Dropped low-variance features (< 0.01 var): {cols_to_drop}")

        # 3. Cache engineered features and preprocessing metadata to disk
        upload_dir = os.path.dirname(dataset_path)
        feature_file_path = os.path.join(upload_dir, f"feature_{session_id}.parquet")
        df.to_parquet(feature_file_path, index=False)
        logger.info(f"[{self.name}] Feature engineered dataset cached to disk: {feature_file_path}")

        # Persist preprocessing artifact
        preprocessing_meta = {
            "datetime_cols": datetime_metadata,
            "skewed_cols": skewed_cols,
            "categorical_cols": categorical_cols,
            "scaling_params": scaling_params,
            "dropped_cols": cols_to_drop,
            "final_features": [col for col in df.columns if col != target_col]
        }
        preprocessing_path = os.path.join(upload_dir, f"preprocessing_{session_id}.json")
        with open(preprocessing_path, "w") as f:
            json.dump(preprocessing_meta, f, indent=2)
        logger.info(f"[{self.name}] Preprocessing artifact persisted: {preprocessing_path}")

        # 4. Populate State
        state["feature_df"] = df
        state["dataset_path"] = feature_file_path  # Point downstream pipelines to the feature engineered parquet path

        return state
