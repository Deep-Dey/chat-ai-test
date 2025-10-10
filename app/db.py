from __future__ import annotations

from typing import Sequence
import pandas as pd
from sqlalchemy import Engine, Row, CursorResult, text


def run_query_and_format(sql: str, db: Engine) -> pd.DataFrame:
    """Execute SQL via SQLAlchemy Engine and return a DataFrame.
    Matches the behavior in test.py but as a reusable helper.
    """
    with db.engine.connect() as conn:
        result: CursorResult[object] = conn.execute(text(sql))
        rows: Sequence[Row] = result.fetchall()
        columns = result.keys()
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)
