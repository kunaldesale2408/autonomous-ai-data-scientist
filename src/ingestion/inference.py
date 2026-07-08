import os
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from src.logger import logger

def detect_csv_encoding(file_path: str) -> str:
    """Detect text encoding of a CSV file using standard fallback candidates."""
    encodings = ["utf-8", "latin-1", "cp1252", "utf-16"]
    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                f.readline()
            return encoding
        except (UnicodeDecodeError, LookupError):
            continue
    return "utf-8"  # Default fallback

def infer_column_type(series: pd.Series) -> str:
    """Infer semantic column type role (numerical, categorical, datetime, boolean, text)."""
    # 1. Check if datetime
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    
    # Try converting object to datetime if matching common string formats
    if series.dtype == "object":
        # Check if the series contains mostly date-like strings
        try:
            sample = series.dropna().head(100)
            if len(sample) > 0 and pd.to_datetime(sample, errors="coerce", format="mixed").notna().all():
                return "datetime"
        except Exception:
            pass

    # 2. Check if boolean
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if series.nunique(dropna=True) == 2:
        vals = set(series.dropna().unique())
        if vals.issubset({0, 1}) or vals.issubset({"true", "false", "True", "False", "T", "F"}):
            return "boolean"

    # 3. Check if numerical
    if pd.api.types.is_numeric_dtype(series):
        return "numerical"

    # 4. Check if categorical or text based on cardinality
    unique_count = series.nunique(dropna=True)
    total_count = len(series)
    if unique_count == 0:
        return "categorical"
        
    cardinality_ratio = unique_count / total_count
    if unique_count < 100 or cardinality_ratio < 0.05:
        return "categorical"
        
    return "text"

def infer_schema(file_path: str) -> Dict[str, Any]:
    """Read a dataset file and infer its complete structural metadata schema."""
    ext = os.path.splitext(file_path)[1].lower()
    logger.info(f"Inferring schema for file: {file_path} (Extension: {ext})")

    # Read data based on extension
    if ext == ".csv":
        encoding = detect_csv_encoding(file_path)
        # Load sample or full dataset for schema inference
        df = pd.read_csv(file_path, encoding=encoding, low_memory=False)
    elif ext in [".xls", ".xlsx"]:
        df = pd.read_excel(file_path)
    elif ext == ".json":
        df = pd.read_json(file_path)
    elif ext == ".parquet":
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    num_rows, num_cols = df.shape
    columns_meta = {}

    for col in df.columns:
        series = df[col]
        non_null_count = int(series.count())
        null_count = int(series.isna().sum())
        unique_count = int(series.nunique(dropna=True))
        
        # Determine semantic role
        role = infer_column_type(series)
        
        # Base stats
        columns_meta[str(col)] = {
            "dtype": str(series.dtype),
            "role": role,
            "non_null_count": non_null_count,
            "null_count": null_count,
            "unique_count": unique_count,
            "has_nulls": bool(null_count > 0)
        }

    return {
        "num_rows": int(num_rows),
        "num_cols": int(num_cols),
        "columns": columns_meta
    }
