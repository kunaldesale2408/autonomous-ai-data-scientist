import os
import json
import uuid
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from sqlalchemy import update
from src.database import AsyncSessionLocal
from src.auth.models import Dataset
from src.agents.base import BaseAgent
from src.agents.state import PipelineState
from src.logger import logger

class EDAAgent(BaseAgent):
    """LangGraph agent that performs exploratory data analysis (EDA), computes stats/correlations, and queries LLM for insights."""

    def __init__(self, name: str = "EDAAgent", timeout: Optional[int] = None):
        super().__init__(name=name, timeout=timeout)

    def _get_system_prompt(self) -> str:
        return """You are a Principal Data Scientist and Statistical Consultant. Your task is to analyze statistical summaries, distributions, and correlation matrices to generate EDA insights.

You must respond with a raw JSON object only. Do NOT wrap the JSON in markdown code blocks like ```json ... ```.

The JSON schema must match exactly:
{
  "key_findings": ["string (major findings from descriptive statistics and distributions)"],
  "correlation_analysis": "string (narrative analysis of how features relate to the target and each other)",
  "multicollinearity_warnings": ["string (warnings about pairs of features with high correlation > 0.8)"],
  "feature_engineering_recommendations": ["string (specific recommendations on columns to transform, combine, or drop)"]
}
"""

    def _build_user_prompt(self, df: pd.DataFrame, target_col: str, corr_matrix: dict) -> str:
        # Get descriptive statistics summary
        stats = df.describe(include="all").to_dict()
        # Clean numeric formatting for prompt readability
        stats_summary = {}
        for col, meta in stats.items():
            stats_summary[str(col)] = {
                k: (f"{v:.4f}" if isinstance(v, float) else str(v))
                for k, v in meta.items() if pd.notna(v)
            }

        # Format correlation with target
        target_corr = {}
        if target_col and target_col in df.columns and pd.api.types.is_numeric_dtype(df[target_col]):
            for col in df.columns:
                if col != target_col and pd.api.types.is_numeric_dtype(df[col]):
                    val = df[col].corr(df[target_col])
                    if pd.notna(val):
                        target_corr[str(col)] = f"{val:.4f}"

        # Find high correlation pairs (> 0.8)
        high_corr_pairs = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                c1, c2 = numeric_cols[i], numeric_cols[j]
                val = df[c1].corr(df[c2])
                if pd.notna(val) and abs(val) > 0.8:
                    high_corr_pairs.append(f"{c1} <-> {c2}: correlation={val:.4f}")

        user_prompt = f"""Conduct an EDA analysis on the following statistics:
Target Column: {target_col if target_col else "Not defined (Unsupervised)"}

Descriptive Statistics:
{json.dumps(stats_summary, indent=2)}

Correlation with Target Column:
{json.dumps(target_corr, indent=2) if target_corr else "None/Not Applicable"}

Highly Correlated Pairs (>0.8):
{json.dumps(high_corr_pairs, indent=2) if high_corr_pairs else "None"}

Please evaluate descriptive distributions, correlations, and multicollinearity, and output your report in the requested JSON format.
"""
        return user_prompt

    async def _update_db_report(self, session_id: str, eda_report: dict) -> None:
        """Update dataset metadata schema in PostgreSQL with exploratory report."""
        async with AsyncSessionLocal() as db:
            async with db.begin():
                from sqlalchemy.future import select
                session_uuid = uuid.UUID(session_id)
                result = await db.execute(
                    select(Dataset).where(Dataset.session_id == session_uuid)
                )
                dataset = result.scalars().first()
                if dataset:
                    schema = dataset.schema_definition or {}
                    schema["eda_report"] = eda_report
                    
                    await db.execute(
                        update(Dataset)
                        .where(Dataset.id == dataset.id)
                        .values(schema_definition=schema)
                    )
                    logger.info(f"EDA report written to database for Session: {session_id}")

    async def _execute(self, state: PipelineState) -> PipelineState:
        session_id = state.get("session_id")
        dataset_path = state.get("dataset_path")

        # 1. Load cleaned_df if not present
        if state.get("cleaned_df") is None:
            logger.info(f"[{self.name}] Loading cleaned dataset from: {dataset_path}")
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Cleaned dataset file not found at: {dataset_path}")
            
            # Since cleaning caches as parquet, default to reading parquet
            if dataset_path.endswith(".parquet"):
                df = pd.read_parquet(dataset_path)
            else:
                df = pd.read_csv(dataset_path, low_memory=False)
            state["cleaned_df"] = df
        else:
            df = state["cleaned_df"]

        # 2. Retrieve target column from PostgreSQL schema
        async with AsyncSessionLocal() as db:
            from sqlalchemy.future import select
            session_uuid = uuid.UUID(session_id)
            result = await db.execute(
                select(Dataset).where(Dataset.session_id == session_uuid)
            )
            dataset = result.scalars().first()
            if not dataset or not dataset.schema_definition:
                raise ValueError(f"Dataset schema metadata missing in DB for Session: {session_id}")
            schema = dataset.schema_definition

        target_col = schema.get("understanding_report", {}).get("target_column")

        # 3. Compute stats
        # A. Numerical Correlation Matrix
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = {}
        if not numeric_df.empty:
            corr_matrix = numeric_df.corr().replace({np.nan: None}).to_dict()

        # B. Bins for Histograms (Numerical columns)
        distributions = {}
        for col in numeric_df.columns:
            series = df[col].dropna()
            if len(series) > 0:
                counts, bin_edges = np.histogram(series, bins=10)
                distributions[str(col)] = {
                    "counts": counts.tolist(),
                    "bin_edges": bin_edges.tolist()
                }

        # C. Categorical Value Counts
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns
        value_counts = {}
        for col in categorical_cols:
            value_counts[str(col)] = df[col].value_counts(dropna=False).head(20).to_dict()

        # 4. Generate LLM Narrative Insights
        system_prompt = self._get_system_prompt()
        user_prompt = self._build_user_prompt(df, target_col, corr_matrix)
        
        logger.info(f"[{self.name}] Dispatching statistical profile to LLM for insights...")
        llm_response = await self.llm.generate_async(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.0
        )

        # Parse LLM JSON Response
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
                
            llm_insights = json.loads(content)
            logger.info(f"[{self.name}] LLM successfully analyzed dataset EDA profile.")
        except Exception as e:
            logger.error(f"[{self.name}] Failed to parse LLM response as JSON. Content: {llm_response.content}. Error: {e}")
            raise ValueError(f"LLM EDA response parsing failure: {e}") from e

        # Assemble full EDA report
        eda_report = {
            "statistics": {
                "correlation_matrix": corr_matrix,
                "distributions": distributions,
                "value_counts": value_counts
            },
            "insights": llm_insights
        }

        # 5. Populate State and PostgreSQL
        # Merge this EDA report into PipelineState
        if state.get("eda_report") is None:
            state["eda_report"] = {}
        state["eda_report"].update(eda_report)
        
        # Save to database
        await self._update_db_report(session_id, state["eda_report"])

        return state
