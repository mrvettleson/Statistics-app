from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from form_specs import get_manual_sections
from routers import charts_router, data_router, descriptive_router, inference_router, probability_router
from session_store import get_dataframe

BASE_DIR = Path(__file__).resolve().parent

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app = FastAPI(title="College Statistics Helper")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

app.include_router(data_router)
app.include_router(charts_router)
app.include_router(descriptive_router)
app.include_router(probability_router)
app.include_router(inference_router)


@app.middleware("http")
async def attach_session_token(request: Request, call_next):
    session_id = (
        request.cookies.get("session_id")
        or request.query_params.get("sid")
        or str(uuid4())
    )
    request.state.session_id = session_id
    response = await call_next(request)
    response.set_cookie("session_id", session_id, httponly=True, samesite="lax")
    return response


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    dataframe = get_dataframe(request.state.session_id)
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "request": request,
            "manual_sections": get_manual_sections(),
            "has_data": dataframe is not None,
            "row_count": 0 if dataframe is None else len(dataframe),
            "column_count": 0 if dataframe is None else len(dataframe.columns),
        },
    )


@app.get("/health")
async def health_check():
    return {"status": "ok"}
