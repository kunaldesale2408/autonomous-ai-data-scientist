from typing import TypedDict, Optional, List, Any
import pandas as pd

class PipelineState(TypedDict):
    session_id: str
    dataset_path: str
    raw_df: Optional[pd.DataFrame]
    cleaned_df: Optional[pd.DataFrame]
    eda_report: Optional[dict]
    feature_df: Optional[pd.DataFrame]
    problem_type: Optional[str]       # classification | regression | clustering | time_series
    best_model: Optional[Any]
    model_metrics: Optional[dict]
    shap_values: Optional[Any]
    mlflow_run_id: Optional[str]
    deployment_url: Optional[str]
    errors: List[str]
    status: str                        # running | completed | failed
