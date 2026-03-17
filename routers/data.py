from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from form_specs import get_data_sections
from session_store import delete_column, delete_row, get_dataframe, set_dataframe
from stats_utils import StatsError, dataframe_dtypes, dataframe_preview

BASE_DIR = Path(__file__).resolve().parent.parent
router = APIRouter(prefix="/data", tags=["data"])
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))



def render_data_view(request: Request, *, error: str | None = None, success: str | None = None) -> HTMLResponse:
    dataframe = get_dataframe(request.state.session_id)
    if dataframe is None:
        return templates.TemplateResponse(
            request,
            "data_view.html",
            {
                "request": request,
                "error": error or "Upload a CSV file first.",
                "success": success,
                "has_data": False,
                "sections": [],
            },
        )

    headers, records, total_rows = dataframe_preview(dataframe)
    return templates.TemplateResponse(
        request,
        "data_view.html",
        {
            "request": request,
            "error": error,
            "success": success,
            "has_data": True,
            "sections": get_data_sections(),
            "columns": list(dataframe.columns),
            "dtypes": dataframe_dtypes(dataframe),
            "table_headers": headers,
            "table_rows": records,
            "total_rows": total_rows,
            "truncated": total_rows > len(records),
        },
    )


@router.get("/view", response_class=HTMLResponse)
async def view_data(request: Request):
    return render_data_view(request)


@router.post("/upload", response_class=HTMLResponse)
async def upload_csv(request: Request, csv_file: UploadFile = File(...)):
    try:
        if not csv_file.filename.lower().endswith(".csv"):
            raise StatsError("Please upload a CSV file.")
        dataframe = pd.read_csv(csv_file.file)
        if dataframe.empty:
            raise StatsError("The uploaded CSV is empty.")
        set_dataframe(request.state.session_id, dataframe)
        return render_data_view(request, success=f"Loaded {len(dataframe)} rows and {len(dataframe.columns)} columns from {csv_file.filename}.")
    except Exception as exc:  # noqa: BLE001
        message = str(exc) if isinstance(exc, StatsError) else "Unable to read the uploaded CSV file."
        return render_data_view(request, error=message)


@router.post("/delete-row")
async def remove_row(request: Request, row_index: int = Form(...)):
    try:
        delete_row(request.state.session_id, row_index)
        return RedirectResponse(url=f"/data/view?sid={request.state.session_id}", status_code=303)
    except Exception as exc:  # noqa: BLE001
        return render_data_view(request, error=str(exc))


@router.post("/delete-column")
async def remove_column(request: Request, column_name: str = Form(...)):
    try:
        delete_column(request.state.session_id, column_name)
        return RedirectResponse(url=f"/data/view?sid={request.state.session_id}", status_code=303)
    except Exception as exc:  # noqa: BLE001
        return render_data_view(request, error=str(exc))
