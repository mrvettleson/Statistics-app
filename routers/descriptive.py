from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from session_store import get_dataframe
from stats_utils import StatsError, descriptive_statistics, round_value, series_from_dataframe

BASE_DIR = Path(__file__).resolve().parent.parent
router = APIRouter(prefix="/descriptive", tags=["descriptive"])
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))



def render_results(request: Request, context: dict) -> HTMLResponse:
    return templates.TemplateResponse(request, "results.html", {"request": request, **context})


@router.post("/run", response_class=HTMLResponse)
async def run_descriptive(request: Request):
    form = await request.form()
    analysis = form.get("analysis", "")
    column = str(form.get("column", "") or "")
    dataframe = get_dataframe(request.state.session_id)

    if dataframe is None:
        return render_results(request, {"title": "No uploaded data", "error": "Upload a CSV file before running descriptive statistics."})

    try:
        series = series_from_dataframe(dataframe, column)
        if analysis == "descriptive_stats":
            summary = descriptive_statistics(series)
            return render_results(
                request,
                {
                    "title": "Descriptive statistics",
                    "summary_items": [("Column", column)] + summary["summary"],
                    "tables": [{"title": "Five-number summary", "headers": ["Measure", "Value"], "rows": summary["five_number"]}],
                    "plot_html": summary["box_plot"],
                    "formula": "Sample variance uses s² = Σ(x - x̄)² / (n - 1), and sample standard deviation is s = √s².",
                },
            )

        if analysis == "percentile_lookup":
            percentile = float(form.get("percentile", "0"))
            if not 0 <= percentile <= 100:
                raise StatsError("Percentile must be between 0 and 100.")
            value = series.quantile(percentile / 100)
            return render_results(
                request,
                {
                    "title": "Percentile lookup",
                    "summary_items": [("Column", column), ("Percentile", percentile), ("Value", value)],
                    "formula": f"The app computed the {round_value(percentile)}th percentile using pandas quantile(percentile / 100).",
                },
            )

        raise StatsError("Select a valid descriptive analysis.")
    except Exception as exc:  # noqa: BLE001
        message = str(exc) if isinstance(exc, StatsError) else "The descriptive statistics request could not be completed."
        return render_results(request, {"title": "Descriptive statistics error", "error": message})
