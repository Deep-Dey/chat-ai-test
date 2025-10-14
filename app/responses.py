from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import pandas as pd

from .db import run_query_and_format
from .utils import strip_code_fences, summarize_dataframe


def _history_string(history: Iterable[dict]) -> str:
    if not history:
        return ""
    parts: list[str] = []
    for val in history:
        q = val.get('question') or val.get('message') or ''
        a = val.get('answer') or val.get('raw_result') or ''
        parts.append(f"Question: {q}\nAnswer: {a}\n")
    return ''.join(parts)


def sql_response(
    *,
    question: str,
    history: Iterable[dict],
    generate_query_chain: Any,
    engine: Any,
    schema_info: str,
    summary_chain: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a SQL response following the unified structure.

    Parameters
    - generate_query_chain: LangChain Runnable that takes {schema, question, history} and returns SQL (possibly fenced)
    - summary_chain: Optional Runnable that takes {text} and returns a one-line summary for the final 'summary' field
    """
    sql_text = generate_query_chain.invoke({
        'schema': schema_info,
        'question': question,
        'history': _history_string(history),
    })
    processed_sql = strip_code_fences(sql_text)

    # Execute
    df: pd.DataFrame = run_query_and_format(processed_sql, engine)
    data_summary = summarize_dataframe(df)

    # Optional high-level summary of the answer
    summary: Optional[str] = None
    if summary_chain is not None:
        try:
            summary = summary_chain.invoke({'text': f"Question: {question}\nSQL: {processed_sql}"})
        except Exception:
            summary = None

    return {
        'message': question,
        'decision': 'sql',
        'raw_result': sql_text,
        'processed_result': processed_sql,
        'summary': summary,
        'data_summary': data_summary,
    }


def python_response(
    *,
    question: str,
    history: Iterable[dict],
    generate_python_chain: Any,
) -> Dict[str, Any]:
    """Build a Python response.
    Per spec: ignore 'summary' and 'data_summary' for python.
    The chain is expected to consider available data from history if applicable.
    """
    # Provide available_data derived from history summaries if present
    available_data = {
        item.get('id'): item.get('data_summary')
        for item in history or []
        if isinstance(item, dict) and item.get('data_summary')
    }

    python_code = generate_python_chain.invoke({
        'question': question,
        'history': _history_string(history),
        'available_data': available_data,
    })
    processed_py = strip_code_fences(python_code)

    return {
        'message': question,
        'decision': 'python',
        'raw_result': python_code,
        'processed_result': processed_py,
        'summary': None,
        'data_summary': None,
    }


def sql_and_python_response(
    *,
    question: str,
    history: Iterable[dict],
    generate_query_chain: Any,
    generate_python_chain: Any,
    engine: Any,
    schema_info: str,
    summary_chain: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a combined SQL + Python response.

    Returns a single payload. For simplicity, `raw_result` and `processed_result` will
    concatenate SQL and Python parts separated by a delimiter. Includes SQL data_summary.
    """
    # First: SQL
    sql_text = generate_query_chain.invoke({
        'schema': schema_info,
        'question': question,
        'history': _history_string(history),
    })
    processed_sql = strip_code_fences(sql_text)
    df: pd.DataFrame = run_query_and_format(processed_sql, engine)
    data_summary = summarize_dataframe(df)

    # Second: Python (use available data derived from SQL result in history-like manner)
    temp_history = list(history or []) + [{
        'id': 'sql_result',
        'question': question,
        'answer': processed_sql,
        'data_summary': data_summary,
        'data_link': None,
    }]

    available_data = {
        item.get('id'): item.get('data_summary')
        for item in temp_history
        if isinstance(item, dict) and item.get('data_summary')
    }

    python_code = generate_python_chain.invoke({
        'question': question,
        'history': _history_string(temp_history),
        'available_data': available_data,
    })
    processed_py = strip_code_fences(python_code)

    # Optional top-level summary
    summary: Optional[str] = None
    if summary_chain is not None:
        try:
            summary = summary_chain.invoke({'text': f"Question: {question}\nSQL: {processed_sql}\nPY: {processed_py[:500]}"})
        except Exception:
            summary = None

    delimiter = "\n\n---\n\n"
    return {
        'message': question,
        'decision': 'both',
        'raw_result': f"[SQL]\n{sql_text}{delimiter}[PYTHON]\n{python_code}",
        'processed_result': f"[SQL]\n{processed_sql}{delimiter}[PYTHON]\n{processed_py}",
        'summary': summary,
        'data_summary': data_summary,
    }
