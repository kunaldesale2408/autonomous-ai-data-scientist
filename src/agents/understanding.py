import os
import json
import uuid
import pandas as pd
from typing import Dict, Any, List, Optional
from sqlalchemy import update
from src.config import settings
from src.database import AsyncSessionLocal
from src.auth.models import Dataset
from src.agents.base import BaseAgent
from src.agents.state import PipelineState
from src.logger import logger
from src.ingestion.inference import detect_csv_encoding

class DatasetUnderstandingAgent(BaseAgent):
    """LangGraph agent that performs semantic dataset understanding and profiling using LLMs."""
    
    def __init__(self, name: str = "DatasetUnderstandingAgent", timeout: Optional[int] = None):
        super().__init__(name=name, timeout=timeout)

    def _get_system_prompt(self) -> str:
        return """You are a Staff Data Scientist. Your task is to analyze a dataset's metadata profile and determine the machine learning problem type, suggest the target column, and write a summary.

You must respond with a raw JSON object only. Do NOT wrap the JSON in markdown code blocks like ```json ... ```.

The JSON schema must match exactly:
{
  "problem_type": "classification | regression | clustering | time_series",
  "target_column": "string (name of suggested target column, or null if clustering)",
  "summary": "string (narrative summary of dataset, its context, and what it represents)",
  "key_insights": ["string (at least 3 key insights about variables and relationships)"],
  "potential_issues": ["string (e.g. data leakage, extreme nulls, high cardinality, skewness)"]
}
"""

    def _build_user_prompt(self, df: pd.DataFrame, schema: dict) -> str:
        # Calculate skewness for numerical columns
        numerical_cols = []
        for col, meta in schema.get("columns", {}).items():
            if meta["role"] == "numerical" and col in df.columns:
                try:
                    skewVal = float(df[col].skew())
                    numerical_cols.append(f"- {col}: skewness={skewVal:.2f}, nulls={meta['null_count']}")
                except Exception:
                    pass

        # Summarize categorical columns
        categorical_cols = []
        for col, meta in schema.get("columns", {}).items():
            if meta["role"] == "categorical" and col in df.columns:
                categorical_cols.append(f"- {col}: unique_values={meta['unique_count']}, nulls={meta['null_count']}")

        # Datetime columns
        datetime_cols = [c for c, m in schema.get("columns", {}).items() if m["role"] == "datetime"]

        user_prompt = f"""Analyze this dataset profile:
- Total Rows: {schema.get('num_rows')}
- Total Columns: {schema.get('num_cols')}

Numerical Columns:
{chr(10).join(numerical_cols) if numerical_cols else "None"}

Categorical Columns:
{chr(10).join(categorical_cols) if categorical_cols else "None"}

Datetime Columns: {datetime_cols}

Sample Rows (First 3 rows of data):
{df.head(3).to_dict(orient="records")}

Tasks:
1. Detect ML Problem Type. If there is a clear label/target column (e.g. 'churn', 'price', 'label', 'target', 'class', 'sold'), determine if it's classification (discrete values) or regression (continuous values). If timestamps dominate with sequential records, classify as time_series. If no target is clear, default to clustering.
2. Identify target column candidates.
3. Call out high skewness (>1.5 or <-1.5), missing values, or potential issues.
4. Output your analysis in the requested JSON format.
"""
        return user_prompt

    async def _update_db_report(self, session_id: str, report_data: dict) -> None:
        """Update dataset metadata schema in PostgreSQL with understanding report."""
        async with AsyncSessionLocal() as db:
            async with db.begin():
                # Get existing schema_definition
                from sqlalchemy.future import select
                session_uuid = uuid.UUID(session_id)
                result = await db.execute(
                    select(Dataset).where(Dataset.session_id == session_uuid)
                )
                dataset = result.scalars().first()
                if dataset:
                    schema = dataset.schema_definition or {}
                    schema["understanding_report"] = report_data
                    
                    await db.execute(
                        update(Dataset)
                        .where(Dataset.id == dataset.id)
                        .values(schema_definition=schema)
                    )
                    logger.info(f"Understanding report written to database for Session: {session_id}")

    async def _execute(self, state: PipelineState) -> PipelineState:
        session_id = state.get("session_id")
        dataset_path = state.get("dataset_path")

        # 1. Load DataFrame if not cached in state
        if state.get("raw_df") is None:
            logger.info(f"[{self.name}] Loading dataset from: {dataset_path}")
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
            df = state["raw_df"]

        # 2. Retrieve schema metadata from PostgreSQL
        async with AsyncSessionLocal() as db:
            from sqlalchemy.future import select
            session_uuid = uuid.UUID(session_id)
            result = await db.execute(
                select(Dataset).where(Dataset.session_id == session_uuid)
            )
            dataset = result.scalars().first()
            if not dataset or not dataset.schema_definition:
                raise ValueError(f"Ingestion schema definition missing in DB for Session: {session_id}")
            schema = dataset.schema_definition

        # 3. Format prompts and query LLM
        system_prompt = self._get_system_prompt()
        user_prompt = self._build_user_prompt(df, schema)
        
        logger.info(f"[{self.name}] Dispatching profile details to LLM...")
        llm_response = await self.llm.generate_async(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.0
        )

        # 4. Parse LLM JSON Response
        try:
            content = llm_response.content.strip()
            # Clean possible markdown block wrapping if present
            if content.startswith("```"):
                lines = content.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].startswith("```"):
                    lines = lines[:-1]
                content = "\n".join(lines).strip()
                
            report_data = json.loads(content)
            logger.info(f"[{self.name}] LLM successfully inferred problem type: {report_data.get('problem_type')}")
        except Exception as e:
            logger.error(f"[{self.name}] Failed to parse LLM response as JSON. Content: {llm_response.content}. Error: {e}")
            raise ValueError(f"LLM response parsing failure: {e}") from e

        # 5. Populate State and Database
        state["problem_type"] = report_data.get("problem_type")
        state["eda_report"] = {"understanding": report_data}
        
        # Save understanding report in Postgres
        await self._update_db_report(session_id, report_data)

        return state
