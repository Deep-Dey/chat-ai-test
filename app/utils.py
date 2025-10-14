from __future__ import annotations

from typing import Any, Dict, Iterable, Optional
import re
import pandas as pd


def strip_code_fences(text: str) -> str:
    """Remove Markdown code fences from a model output.
    Handles ```sql ... ```, ```python ... ```, and bare ``` blocks.
    """
    if text is None:
        return ""
    return re.sub(r"^```[a-zA-Z]*\n?|```$", "", text, flags=re.MULTILINE).strip()


def summarize_dataframe(df: pd.DataFrame, max_rows: Optional[int] = 5) -> Dict[str, Any]:
    """Return a richer dataframe summary as specified by the user.
    Includes per-column stats and sample rows.
    """
    if df is None or getattr(df, "empty", True):
        return {
            'num_rows': 0,
            'num_columns': 0,
            'sample_rows': [],
            'columns': {},
        }
    return {
        'num_rows': len(df),
        'num_columns': len(df.columns),
        'sample_rows': df.head(max_rows).to_dict(orient='records'),
        'columns': {
            col: {
                'dtype': str(df[col].dtype),
                'nulls': int(df[col].isnull().sum()),
                'unique_values': int(df[col].nunique()),
                'sample_values': df[col].dropna().unique()[:5].tolist(),
                'mean': float(df[col].mean()) if pd.api.types.is_numeric_dtype(df[col]) else None,
            }
            for col in df.columns
        }
    }


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def build_history_payload(history: Iterable[Any]) -> list[dict]:
    """Format history list into the target structure.

    Expects items that have (as attributes or dict keys):
      - id
      - question/message
      - answer/raw_result
      - data_summary (optional)
      - data_link (optional)
    """
    formatted: list[dict] = []
    for item in history or []:
        msg = _safe_get(item, 'message', _safe_get(item, 'question'))
        ans = _safe_get(item, 'raw_result', _safe_get(item, 'answer'))
        data_link = _safe_get(item, 'data_link')
        data_summary = _safe_get(item, 'data_summary')
        payload = {
            'id': _safe_get(item, 'id'),
            'question': msg,
            'answer': ans,
            'data_summary': (
                {
                    'data_link': data_link,
                    **(data_summary if isinstance(data_summary, dict) else {}),
                }
                if data_summary and data_link
                else None
            ),
        }
        formatted.append(payload)
    return formatted


def build_datasource_payload(datasource_obj: Any) -> dict:
    """Create datasource dict per spec; supports objects or dicts."""
    return {
        'id': _safe_get(datasource_obj, 'id'),
        'name': _safe_get(datasource_obj, 'name'),
        'type': _safe_get(datasource_obj, 'type'),
        'config': _safe_get(datasource_obj, 'config'),
        'context': _safe_get(datasource_obj, 'context'),
    }
