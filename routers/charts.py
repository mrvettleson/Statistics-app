from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from session_store import get_dataframe
from stats_utils import StatsError, clean_categorical, paired_numeric_data, plotly_div, round_value, series_from_dataframe

BASE_DIR = Path(__file__).resolve().parent.parent
router = APIRouter(prefix="/charts", tags=["charts"])
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))



def render_results(request: Request, context: dict) -> HTMLResponse:
    return templates.TemplateResponse(request, "results.html", {"request": request, **context})


@router.post("/run", response_class=HTMLResponse)
async def run_chart(request: Request):
    form = await request.form()
    analysis = form.get("analysis", "")
    column = str(form.get("column", "") or "")
    second_column = str(form.get("second_column", "") or "")
    dataframe = get_dataframe(request.state.session_id)

    if dataframe is None:
        return render_results(request, {"title": "No uploaded data", "error": "Upload a CSV file before running chart analyses."})

    try:
        if analysis == "frequency_table":
            counts = clean_categorical(dataframe[column]).value_counts(dropna=False)
            total = counts.sum()
            rows = [[name, int(count), round_value(count / total)] for name, count in counts.items()]
            return render_results(
                request,
                {
                    "title": "Frequency table",
                    "summary_items": [("Column", column), ("Distinct categories", len(counts)), ("Total observations", total)],
                    "tables": [{"title": "Counts and relative frequencies", "headers": ["Category", "Count", "Relative frequency"], "rows": rows}],
                    "plot_html": plotly_div(
                        go.Figure(
                            data=[go.Bar(x=list(counts.index), y=list(counts.values), marker_color="#244b95")],
                            layout=go.Layout(title=f"Frequency bar chart for {column}", template="plotly_white"),
                        )
                    ),
                },
            )

        if analysis == "histogram":
            bins = int(form.get("bins", 10))
            series = series_from_dataframe(dataframe, column)
            figure = go.Figure(data=[go.Histogram(x=series, nbinsx=bins, marker_color="#244b95")])
            figure.update_layout(title=f"Histogram of {column}", xaxis_title=column, yaxis_title="Frequency", template="plotly_white")
            return render_results(request, {"title": "Histogram", "summary_items": [("Column", column), ("Bins", bins)], "plot_html": plotly_div(figure)})

        if analysis == "bar_chart":
            counts = clean_categorical(dataframe[column]).value_counts(dropna=False)
            figure = go.Figure(data=[go.Bar(x=list(counts.index), y=list(counts.values), marker_color="#244b95")])
            figure.update_layout(title=f"Bar chart of {column}", xaxis_title=column, yaxis_title="Count", template="plotly_white")
            return render_results(request, {"title": "Bar chart", "summary_items": [("Column", column), ("Categories", len(counts))], "plot_html": plotly_div(figure)})

        if analysis == "pie_chart":
            counts = clean_categorical(dataframe[column]).value_counts(dropna=False)
            figure = go.Figure(data=[go.Pie(labels=list(counts.index), values=list(counts.values), hole=0.25)])
            figure.update_layout(title=f"Pie chart of {column}", template="plotly_white")
            return render_results(request, {"title": "Pie chart", "summary_items": [("Column", column), ("Categories", len(counts))], "plot_html": plotly_div(figure)})

        if analysis == "pareto_chart":
            counts = clean_categorical(dataframe[column]).value_counts(dropna=False).sort_values(ascending=False)
            cumulative = counts.cumsum() / counts.sum() * 100
            figure = go.Figure()
            figure.add_trace(go.Bar(x=list(counts.index), y=list(counts.values), name="Count", marker_color="#244b95"))
            figure.add_trace(go.Scatter(x=list(counts.index), y=list(cumulative), name="Cumulative %", yaxis="y2", line=dict(color="#ff7f0e", width=3)))
            figure.update_layout(
                title=f"Pareto chart of {column}",
                template="plotly_white",
                yaxis=dict(title="Count"),
                yaxis2=dict(title="Cumulative %", overlaying="y", side="right", range=[0, 110]),
            )
            rows = [[name, int(count), round_value(percent)] for name, count, percent in zip(counts.index, counts.values, cumulative, strict=False)]
            return render_results(
                request,
                {
                    "title": "Pareto chart",
                    "summary_items": [("Column", column), ("Categories", len(counts))],
                    "tables": [{"title": "Pareto summary", "headers": ["Category", "Count", "Cumulative %"], "rows": rows}],
                    "plot_html": plotly_div(figure),
                },
            )

        if analysis in {"stacked_bar_chart", "grouped_bar_chart"}:
            if not second_column:
                raise StatsError("Choose both categorical columns for this chart.")
            table = pd.crosstab(clean_categorical(dataframe[column]), clean_categorical(dataframe[second_column]))
            mode = "stack" if analysis == "stacked_bar_chart" else "group"
            figure = go.Figure()
            for series_name in table.columns:
                figure.add_trace(go.Bar(name=str(series_name), x=list(table.index), y=list(table[series_name])))
            figure.update_layout(
                title=("Stacked" if mode == "stack" else "Side-by-side") + f" bar chart: {column} by {second_column}",
                barmode=mode,
                xaxis_title=column,
                yaxis_title="Count",
                template="plotly_white",
            )
            return render_results(
                request,
                {
                    "title": "Categorical comparison chart",
                    "summary_items": [("Primary column", column), ("Secondary column", second_column)],
                    "tables": [{"title": "Cross-tabulation", "headers": [column] + [str(name) for name in table.columns], "rows": [[index] + [int(value) for value in row] for index, row in table.iterrows()]}],
                    "plot_html": plotly_div(figure),
                },
            )

        if analysis == "time_series_plot":
            if not second_column:
                raise StatsError("Choose both an x column and a y column.")
            paired = dataframe[[column, second_column]].dropna().sort_values(by=column)
            figure = go.Figure(data=[go.Scatter(x=paired[column], y=pd.to_numeric(paired[second_column], errors="coerce"), mode="lines+markers", line=dict(color="#244b95", width=3))])
            figure.update_layout(title=f"Time series: {second_column} by {column}", xaxis_title=column, yaxis_title=second_column, template="plotly_white")
            return render_results(request, {"title": "Time series plot", "summary_items": [("x column", column), ("y column", second_column), ("Points", len(paired))], "plot_html": plotly_div(figure)})

        if analysis == "scatterplot":
            x_series, y_series = paired_numeric_data(dataframe, column, second_column)
            figure = go.Figure(data=[go.Scatter(x=x_series, y=y_series, mode="markers", marker=dict(color="#244b95", size=9))])
            figure.update_layout(title=f"Scatterplot of {second_column} vs {column}", xaxis_title=column, yaxis_title=second_column, template="plotly_white")
            return render_results(request, {"title": "Scatterplot", "summary_items": [("x column", column), ("y column", second_column), ("Paired rows", len(x_series))], "plot_html": plotly_div(figure)})

        raise StatsError("Select a valid chart analysis.")
    except Exception as exc:  # noqa: BLE001
        message = str(exc) if isinstance(exc, StatsError) else "The chart could not be generated with the selected inputs."
        return render_results(request, {"title": "Chart error", "error": message})
