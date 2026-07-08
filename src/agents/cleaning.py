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

class DataCleaningAgent(BaseAgent):
    """LangGraph agent that cleans and preprocesses datasets, applying guardrails and cleaning strategies."""

    def __init__(self, name: str = "DataCleaningAgent", timeout: int = 120):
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
        
        # 1. Load raw_df if not present
        if state.get("raw_df") is None:
            logger.info(f"[{self.name}] Loading raw dataset from: {dataset_path}")
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Dataset file not found at: {dataset_path}")
            
            ext = os.path.splitext(dataset_path)[1].lower()
            if ext == ".csv":
                encoding = detect_csv_encoding(dataset_path)
                df = pd.read_csv(dataset_path, encoding=encoding, low_memory=False)
            elif ext in [".xls", ".xlsx"]:
                df = pd.read_excel(dataset_path)
            elif ext == ".json":
                df = pd.read_json(dataset_path)
            elif ext == ".parquet":
                df = pd.read_parquet(dataset_path)
            else:
                raise ValueError(f"Unsupported extension: {ext}")
            state["raw_df"] = df
        else:
            df = state["raw_df"].copy()

        # 2. Retrieve metadata report
        schema = await self._retrieve_dataset_schema(session_id)
        understanding = schema.get("understanding_report", {})
        target_col = understanding.get("target_column")
        logger.info(f"[{self.name}] Target column identified: {target_col}")

        # --- GUARDRAILS ---
        initial_rows = len(df)
        
        # Guardrail A: Drop duplicate rows
        df = df.drop_duplicates()
        dropped_duplicates = initial_rows - len(df)
        if dropped_duplicates > 0:
            logger.info(f"[{self.name}] Dropped {dropped_duplicates} duplicate rows.")

        # Guardrail B: Drop rows where target column is null (if target is defined)
        if target_col and target_col in df.columns:
            target_nulls = df[target_col].isna().sum()
            if target_nulls > 0:
                df = df.dropna(subset=[target_col])
                logger.info(f"[{self.name}] Dropped {target_nulls} rows due to null target values in '{target_col}'.")

        # Guardrail C: Drop columns with > 80% null values
        cols_to_drop = []
        for col in df.columns:
            null_ratio = df[col].isna().sum() / len(df)
            if null_ratio > 0.80 and col != target_col:
                cols_to_drop.append(col)
        
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            logger.info(f"[{self.name}] Dropped columns with >80% nulls: {cols_to_drop}")

        # Guardrail D: Data Leakage checks (excluding target)
        if target_col and target_col in df.columns:
            leakage_cols = []
            for col in df.columns:
                if col == target_col:
                    continue
                
                # Check 1: Absolute correlation (only for numeric columns)
                if pd.api.types.is_numeric_dtype(df[col]) and pd.api.types.is_numeric_dtype(df[target_col]):
                    correlation = abs(df[col].corr(df[target_col]))
                    if correlation > 0.99:
                        leakage_cols.append(col)
                        logger.warning(f"[{self.name}] Data Leakage detected: '{col}' correlates {correlation:.4f} with target.")
                
                # Check 2: Identical uniqueness (e.g. copy of target)
                elif df[col].nunique() == df[target_col].nunique() and (df[col] == df[target_col]).all():
                    leakage_cols.append(col)
                    logger.warning(f"[{self.name}] Data Leakage detected: '{col}' is identical to target.")
            
            if leakage_cols:
                df = df.drop(columns=leakage_cols)
                logger.info(f"[{self.name}] Dropped leakage columns: {leakage_cols}")

        # --- DATA CLEANING & IMPUTATION ---
        columns_meta = schema.get("columns", {})
        
        for col in df.columns:
            if col == target_col:
                continue

            # Determine column metadata role
            col_meta = columns_meta.get(col, {})
            role = col_meta.get("role")
            
            if not role:
                # Fallback role inference
                if pd.api.types.is_numeric_dtype(df[col]):
                    role = "numerical"
                else:
                    role = "categorical"

            # Imputation and Outlier treatment
            if role == "numerical" and pd.api.types.is_numeric_dtype(df[col]):
                # Median imputation
                if df[col].isna().sum() > 0:
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    logger.debug(f"[{self.name}] Imputed missing values in '{col}' using median: {median_val}")
                
                # Outlier treatment (IQR clamping)
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                
                # Apply winsorization (clamp values to bounds)
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                
            elif role in ["categorical", "text"]:
                # Mode imputation
                if df[col].isna().sum() > 0:
                    mode_series = df[col].mode()
                    if not mode_series.empty:
                        mode_val = mode_series[0]
                    else:
                        mode_val = "missing"
                    df[col] = df[col].fillna(mode_val)
                    logger.debug(f"[{self.name}] Imputed missing values in '{col}' using mode: {mode_val}")

        # 3. Cache cleaned dataframe to disk
        upload_dir = os.path.dirname(dataset_path)
        cleaned_file_path = os.path.join(upload_dir, f"cleaned_{session_id}.parquet")
        df.to_parquet(cleaned_file_path, index=False)
        logger.info(f"[{self.name}] Cleaned dataset cached to disk: {cleaned_file_path}")

        # 4. Populate State
        state["cleaned_df"] = df
        state["dataset_path"] = cleaned_file_path  # Point downstream pipeline to the cleaned file path

        return state
