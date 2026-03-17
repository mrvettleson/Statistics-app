from __future__ import annotations

from typing import Any

import pandas as pd

SESSION_DATA: dict[str, dict[str, Any]] = {}


def get_session_bucket(session_id: str) -> dict[str, Any]:
    return SESSION_DATA.setdefault(session_id, {})


def set_dataframe(session_id: str, dataframe: pd.DataFrame) -> None:
    bucket = get_session_bucket(session_id)
    bucket["df"] = dataframe.reset_index(drop=True).copy()


def get_dataframe(session_id: str) -> pd.DataFrame | None:
    bucket = get_session_bucket(session_id)
    dataframe = bucket.get("df")
    if dataframe is None:
        return None
    return dataframe.copy()


def delete_row(session_id: str, row_index: int) -> pd.DataFrame | None:
    dataframe = get_dataframe(session_id)
    if dataframe is None:
        return None
    if row_index < 0 or row_index >= len(dataframe):
        raise IndexError("Row index out of range.")
    dataframe = dataframe.drop(index=row_index).reset_index(drop=True)
    set_dataframe(session_id, dataframe)
    return dataframe


def delete_column(session_id: str, column_name: str) -> pd.DataFrame | None:
    dataframe = get_dataframe(session_id)
    if dataframe is None:
        return None
    if column_name not in dataframe.columns:
        raise KeyError(f"Column '{column_name}' was not found.")
    dataframe = dataframe.drop(columns=[column_name]).reset_index(drop=True)
    set_dataframe(session_id, dataframe)
    return dataframe
