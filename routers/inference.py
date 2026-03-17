from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from scipy import stats

from session_store import get_dataframe
from stats_utils import (
    StatsError,
    Tail,
    critical_values,
    hypothesis_strings,
    one_proportion_interval,
    one_way_anova,
    p_value_from_statistic,
    paired_numeric_data,
    parse_contingency_table,
    parse_group_lines,
    parse_number_list,
    parse_probability_list,
    parse_two_way_table,
    regression_summary,
    reject_null,
    round_value,
    sample_size_for_mean,
    sample_size_for_proportion,
    scatter_with_line_plot,
    series_from_dataframe,
    t_interval_mean,
    two_way_anova,
    z_interval_mean,
)

BASE_DIR = Path(__file__).resolve().parent.parent
router = APIRouter(prefix="/inference", tags=["inference"])
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))



def render_results(request: Request, context: dict) -> HTMLResponse:
    return templates.TemplateResponse(request, "results.html", {"request": request, **context})



def get_float(form, key: str, *, required: bool = True, default: float | None = None) -> float:
    raw = str(form.get(key, "") or "").strip()
    if not raw:
        if required:
            raise StatsError(f"{key.replace('_', ' ').title()} is required.")
        if default is None:
            raise StatsError(f"{key.replace('_', ' ').title()} is required.")
        return default
    return float(raw)



def test_result_context(*, title: str, alpha: float, statistic: float, crit, p_value: float, tail: str, parameter: str, null_value: float, formula: str, extra: list[tuple[str, object]] | None = None) -> dict:
    h0, h1 = hypothesis_strings(parameter, null_value, tail)
    return {
        "title": title,
        "formula": formula,
        "hypothesis": {"h0": h0, "h1": h1},
        "summary_items": (extra or [])
        + [
            ("α", alpha),
            ("Test statistic", statistic),
            ("Critical value(s)", crit if not isinstance(crit, tuple) else f"{round_value(crit[0])}, {round_value(crit[1])}"),
            ("p-value", p_value),
            ("Decision by p-value", "Reject H₀" if p_value < alpha else "Fail to reject H₀"),
            ("Decision by critical value", "Reject H₀" if reject_null(statistic, crit, tail) else "Fail to reject H₀"),
        ],
        "interpretation": "Reject H₀" if p_value < alpha else "Fail to reject H₀",
    }


@router.post("/calculate", response_class=HTMLResponse)
async def calculate_inference(request: Request):
    form = await request.form()
    analysis = form.get("analysis", "")
    dataframe = get_dataframe(request.state.session_id)

    try:
        # ----- Chapter 7 -----
        if analysis == "ci_one_proportion":
            x = get_float(form, "x")
            n = get_float(form, "n")
            confidence_level = get_float(form, "confidence_level")
            result = one_proportion_interval(x, n, confidence_level)
            return render_results(request, {"title": "Confidence interval for one proportion", "summary_items": result["summary"], "interpretation": result["interpretation"], "formula": "p̂ = x / n and ME = z* √[p̂(1-p̂)/n]."})

        if analysis == "sample_size_proportion":
            confidence_level = get_float(form, "confidence_level")
            p = get_float(form, "p", required=False, default=0.5)
            margin = get_float(form, "margin")
            return render_results(request, {"title": "Sample size for proportion", "summary_items": sample_size_for_proportion(confidence_level, p, margin), "formula": "n = z*² p(1-p) / E²."})

        if analysis == "z_ci_one_mean":
            x_bar = get_float(form, "x_bar")
            sigma = get_float(form, "sigma")
            n = get_float(form, "n")
            confidence_level = get_float(form, "confidence_level")
            result = z_interval_mean(x_bar, sigma, n, confidence_level)
            return render_results(request, {"title": "Z-confidence interval for one mean", "summary_items": result["summary"], "interpretation": result["interpretation"], "formula": "x̄ ± z* σ / √n"})

        if analysis == "t_ci_one_mean_summary":
            x_bar = get_float(form, "x_bar")
            s = get_float(form, "s")
            n = get_float(form, "n")
            confidence_level = get_float(form, "confidence_level")
            result = t_interval_mean(x_bar, s, n, confidence_level)
            return render_results(request, {"title": "t-confidence interval for one mean", "summary_items": result["summary"], "interpretation": result["interpretation"], "formula": "x̄ ± t* s / √n"})

        if analysis == "t_ci_raw":
            if dataframe is None:
                raise StatsError("Upload a CSV file first.")
            column = str(form.get("column", "") or "")
            confidence_level = get_float(form, "confidence_level")
            series = series_from_dataframe(dataframe, column)
            result = t_interval_mean(series.mean(), series.std(ddof=1), len(series), confidence_level)
            return render_results(request, {"title": "t-confidence interval from raw data", "summary_items": [("Column", column)] + result["summary"], "interpretation": result["interpretation"], "formula": "The app computed x̄ and s from the selected column, then used x̄ ± t* s / √n."})

        if analysis == "t_critical_lookup":
            confidence_level = get_float(form, "confidence_level")
            df = get_float(form, "df")
            t_star = stats.t.ppf(1 - (1 - confidence_level) / 2, df)
            return render_results(request, {"title": "t-critical value", "summary_items": [("Confidence level", confidence_level), ("df", df), ("±t*", t_star)], "formula": "Two-sided t* = t_(1-α/2, df)."})

        if analysis == "t_probability":
            t_value = get_float(form, "t_value")
            df = get_float(form, "df")
            probability = 1 - stats.t.cdf(t_value, df)
            return render_results(request, {"title": "Probability from a t-score", "summary_items": [("t", t_value), ("df", df), ("P(T > t)", probability)], "formula": "P(T > t) = 1 - F_T(t)."})

        if analysis == "sample_size_mean":
            confidence_level = get_float(form, "confidence_level")
            sigma = get_float(form, "sigma")
            margin = get_float(form, "margin")
            return render_results(request, {"title": "Sample size for mean", "summary_items": sample_size_for_mean(confidence_level, sigma, margin), "formula": "n = (z* σ / E)²."})

        # ----- Chapter 8 -----
        if analysis == "z_test_one_mean":
            x_bar = get_float(form, "x_bar")
            sigma = get_float(form, "sigma")
            n = get_float(form, "n")
            alpha = get_float(form, "alpha")
            mu0 = get_float(form, "mu0")
            tail = str(form.get("tail", Tail.TWO))
            z_stat = (x_bar - mu0) / (sigma / math.sqrt(n))
            crit = critical_values("z", alpha, tail)
            p_value = p_value_from_statistic(z_stat, "z", tail)
            return render_results(request, test_result_context(title="Z-test for one mean", alpha=alpha, statistic=z_stat, crit=crit, p_value=p_value, tail=tail, parameter="μ", null_value=mu0, formula="z = (x̄ - μ₀) / (σ/√n)", extra=[("x̄", x_bar), ("σ", sigma), ("n", n)]))

        if analysis == "t_test_one_mean":
            x_bar = get_float(form, "x_bar")
            s = get_float(form, "s")
            n = get_float(form, "n")
            alpha = get_float(form, "alpha")
            mu0 = get_float(form, "mu0")
            tail = str(form.get("tail", Tail.TWO))
            t_stat = (x_bar - mu0) / (s / math.sqrt(n))
            crit = critical_values("t", alpha, tail, df=n - 1)
            p_value = p_value_from_statistic(t_stat, "t", tail, df=n - 1)
            return render_results(request, test_result_context(title="t-test for one mean", alpha=alpha, statistic=t_stat, crit=crit, p_value=p_value, tail=tail, parameter="μ", null_value=mu0, formula="t = (x̄ - μ₀) / (s/√n)", extra=[("x̄", x_bar), ("s", s), ("n", n), ("df", n - 1)]))

        if analysis == "proportion_test":
            x = get_float(form, "x")
            n = get_float(form, "n")
            alpha = get_float(form, "alpha")
            p0 = get_float(form, "p0")
            tail = str(form.get("tail", Tail.TWO))
            p_hat = x / n
            z_stat = (p_hat - p0) / math.sqrt((p0 * (1 - p0)) / n)
            crit = critical_values("z", alpha, tail)
            p_value = p_value_from_statistic(z_stat, "z", tail)
            return render_results(request, test_result_context(title="One-proportion Z-test", alpha=alpha, statistic=z_stat, crit=crit, p_value=p_value, tail=tail, parameter="p", null_value=p0, formula="z = (p̂ - p₀) / √[p₀(1-p₀)/n]", extra=[("x", x), ("n", n), ("p̂", p_hat)]))

        # ----- Chapter 9 -----
        if analysis == "paired_t_test":
            if dataframe is None:
                raise StatsError("Upload a CSV file first.")
            before_column = str(form.get("column", "") or "")
            after_column = str(form.get("second_column", "") or "")
            alpha = get_float(form, "alpha")
            tail = str(form.get("tail", Tail.TWO))
            before, after = paired_numeric_data(dataframe, before_column, after_column)
            differences = before - after
            d_bar = differences.mean()
            s_d = differences.std(ddof=1)
            n = len(differences)
            t_stat = d_bar / (s_d / math.sqrt(n))
            p_value = p_value_from_statistic(t_stat, "t", tail, df=n - 1)
            crit = critical_values("t", alpha, tail, df=n - 1)
            ci = t_interval_mean(d_bar, s_d, n, 1 - alpha)
            context = test_result_context(title="Paired t-test", alpha=alpha, statistic=t_stat, crit=crit, p_value=p_value, tail=tail, parameter="μ_d", null_value=0, formula="t = d̄ / (s_D/√n)", extra=[("Before column", before_column), ("After column", after_column), ("d̄", d_bar), ("s_D", s_d), ("n", n)])
            context["tables"] = [{"title": "Confidence interval for mean difference", "headers": ["Measure", "Value"], "rows": [[label, value] for label, value in ci["summary"]]}]
            return render_results(request, context)

        if analysis == "two_sample_z_test":
            xbar1 = get_float(form, "xbar1")
            xbar2 = get_float(form, "xbar2")
            sigma1 = get_float(form, "sigma1")
            sigma2 = get_float(form, "sigma2")
            n1 = get_float(form, "n1")
            n2 = get_float(form, "n2")
            alpha = get_float(form, "alpha")
            tail = str(form.get("tail", Tail.TWO))
            z_stat = ((xbar1 - xbar2) - 0) / math.sqrt((sigma1**2 / n1) + (sigma2**2 / n2))
            crit = critical_values("z", alpha, tail)
            p_value = p_value_from_statistic(z_stat, "z", tail)
            return render_results(request, test_result_context(title="Two-sample Z-test for means", alpha=alpha, statistic=z_stat, crit=crit, p_value=p_value, tail=tail, parameter="μ₁ - μ₂", null_value=0, formula="z = [(x̄₁ - x̄₂) - 0] / √[(σ₁²/n₁) + (σ₂²/n₂)]", extra=[("x̄₁", xbar1), ("x̄₂", xbar2), ("σ₁", sigma1), ("σ₂", sigma2), ("n₁", n1), ("n₂", n2)]))

        if analysis == "two_sample_z_interval":
            xbar1 = get_float(form, "xbar1")
            xbar2 = get_float(form, "xbar2")
            sigma1 = get_float(form, "sigma1")
            sigma2 = get_float(form, "sigma2")
            n1 = get_float(form, "n1")
            n2 = get_float(form, "n2")
            confidence_level = get_float(form, "confidence_level")
            z_star = stats.norm.ppf(1 - (1 - confidence_level) / 2)
            point = xbar1 - xbar2
            margin = z_star * math.sqrt((sigma1**2 / n1) + (sigma2**2 / n2))
            return render_results(request, {"title": "Two-sample Z-interval for means", "summary_items": [("Point estimate", point), ("Margin of error", margin), ("Lower bound", point - margin), ("Upper bound", point + margin)], "formula": "(x̄₁ - x̄₂) ± z* √[(σ₁²/n₁) + (σ₂²/n₂)]"})

        if analysis in {"welch_t_test", "welch_t_interval", "pooled_t_test"}:
            xbar1 = get_float(form, "xbar1")
            xbar2 = get_float(form, "xbar2")
            s1 = get_float(form, "s1")
            s2 = get_float(form, "s2")
            n1 = get_float(form, "n1")
            n2 = get_float(form, "n2")
            alpha = get_float(form, "alpha", required=False, default=0.05)
            tail = str(form.get("tail", Tail.TWO))
            confidence_level = get_float(form, "confidence_level", required=False, default=0.95)
            point = xbar1 - xbar2
            if analysis == "pooled_t_test":
                df = n1 + n2 - 2
                sp2 = (((n1 - 1) * s1**2) + ((n2 - 1) * s2**2)) / df
                se = math.sqrt(sp2 * ((1 / n1) + (1 / n2)))
                t_stat = point / se
                crit = critical_values("t", alpha, tail, df=df)
                p_value = p_value_from_statistic(t_stat, "t", tail, df=df)
                return render_results(request, test_result_context(title="Two-sample pooled t-test", alpha=alpha, statistic=t_stat, crit=crit, p_value=p_value, tail=tail, parameter="μ₁ - μ₂", null_value=0, formula="t = [(x̄₁ - x̄₂) - 0] / [s_p √(1/n₁ + 1/n₂)]", extra=[("s_p²", sp2), ("df", df)]))

            se = math.sqrt((s1**2 / n1) + (s2**2 / n2))
            df = ((s1**2 / n1) + (s2**2 / n2)) ** 2 / (((s1**2 / n1) ** 2 / (n1 - 1)) + ((s2**2 / n2) ** 2 / (n2 - 1)))
            if analysis == "welch_t_test":
                t_stat = point / se
                crit = critical_values("t", alpha, tail, df=df)
                p_value = p_value_from_statistic(t_stat, "t", tail, df=df)
                return render_results(request, test_result_context(title="Two-sample Welch t-test", alpha=alpha, statistic=t_stat, crit=crit, p_value=p_value, tail=tail, parameter="μ₁ - μ₂", null_value=0, formula="Welch's t uses unequal variances with Satterthwaite df.", extra=[("df", df), ("x̄₁ - x̄₂", point)]))

            t_star = stats.t.ppf(1 - (1 - confidence_level) / 2, df)
            margin = t_star * se
            return render_results(request, {"title": "Two-sample t-interval (unequal variances)", "summary_items": [("Point estimate", point), ("Margin of error", margin), ("Lower bound", point - margin), ("Upper bound", point + margin), ("df", df)], "formula": "(x̄₁ - x̄₂) ± t* √[(s₁²/n₁) + (s₂²/n₂)]"})

        if analysis in {"two_proportion_z_test", "two_proportion_z_interval"}:
            x1 = get_float(form, "x1")
            x2 = get_float(form, "x2")
            n1 = get_float(form, "n1")
            n2 = get_float(form, "n2")
            p1 = x1 / n1
            p2 = x2 / n2
            point = p1 - p2
            if analysis == "two_proportion_z_interval":
                confidence_level = get_float(form, "confidence_level")
                z_star = stats.norm.ppf(1 - (1 - confidence_level) / 2)
                margin = z_star * math.sqrt((p1 * (1 - p1) / n1) + (p2 * (1 - p2) / n2))
                return render_results(request, {"title": "Two-proportion Z-interval", "summary_items": [("Point estimate", point), ("Margin of error", margin), ("Lower bound", point - margin), ("Upper bound", point + margin)], "formula": "(p̂₁ - p̂₂) ± z* √[p̂₁(1-p̂₁)/n₁ + p̂₂(1-p̂₂)/n₂]"})
            alpha = get_float(form, "alpha")
            tail = str(form.get("tail", Tail.TWO))
            pooled = (x1 + x2) / (n1 + n2)
            z_stat = point / math.sqrt(pooled * (1 - pooled) * ((1 / n1) + (1 / n2)))
            crit = critical_values("z", alpha, tail)
            p_value = p_value_from_statistic(z_stat, "z", tail)
            return render_results(request, test_result_context(title="Two-proportion Z-test", alpha=alpha, statistic=z_stat, crit=crit, p_value=p_value, tail=tail, parameter="p₁ - p₂", null_value=0, formula="z = [(p̂₁ - p̂₂) - 0] / √[p̂(1-p̂)(1/n₁ + 1/n₂)]", extra=[("p̂₁", p1), ("p̂₂", p2), ("Pooled p̂", pooled)]))

        if analysis == "two_variance_f_test":
            s1 = get_float(form, "s1")
            s2 = get_float(form, "s2")
            n1 = get_float(form, "n1")
            n2 = get_float(form, "n2")
            alpha = get_float(form, "alpha")
            tail = str(form.get("tail", Tail.TWO))
            f_stat = (s1**2) / (s2**2)
            df1 = n1 - 1
            df2 = n2 - 1
            crit = critical_values("f", alpha, tail, dfn=df1, dfd=df2)
            p_value = p_value_from_statistic(f_stat, "f", tail, dfn=df1, dfd=df2)
            return render_results(request, test_result_context(title="Two-variance F-test", alpha=alpha, statistic=f_stat, crit=crit, p_value=p_value, tail=tail, parameter="σ₁² / σ₂²", null_value=1, formula="F = s₁² / s₂²", extra=[("df₁", df1), ("df₂", df2)]))

        # ----- Chapter 10 -----
        if analysis == "chi_square_critical":
            df = get_float(form, "df")
            alpha = get_float(form, "alpha")
            left, right = critical_values("chi2", alpha, Tail.TWO, df=df)
            return render_results(request, {"title": "Chi-square critical values", "summary_items": [("df", df), ("α", alpha), ("Left critical value", left), ("Right critical value", right)], "formula": "Left = χ²_(α, df), right = χ²_(1-α, df)."})

        if analysis == "goodness_of_fit":
            observed = parse_number_list(str(form.get("observed", "")))
            expected_percentages = parse_probability_list(str(form.get("expected_percentages", "")))
            if len(observed) != len(expected_percentages):
                raise StatsError("Observed counts and expected percentages must have the same length.")
            total = sum(observed)
            expected = [total * p for p in expected_percentages]
            contributions = [((obs - exp) ** 2) / exp for obs, exp in zip(observed, expected, strict=False)]
            statistic = sum(contributions)
            df = len(observed) - 1
            alpha = get_float(form, "alpha")
            crit = stats.chi2.ppf(1 - alpha, df)
            p_value = 1 - stats.chi2.cdf(statistic, df)
            rows = [[index + 1, round_value(obs), round_value(exp), round_value(cont)] for index, (obs, exp, cont) in enumerate(zip(observed, expected, contributions, strict=False))]
            return render_results(request, {"title": "Chi-square goodness of fit test", "hypothesis": {"h0": "H₀: The observed distribution matches the expected distribution.", "h1": "H₁: The observed distribution does not match the expected distribution."}, "summary_items": [("χ² statistic", statistic), ("df", df), ("Critical value", crit), ("p-value", p_value), ("Decision", "Reject H₀" if p_value < alpha else "Fail to reject H₀")], "tables": [{"title": "Category details", "headers": ["Category", "Observed", "Expected", "(O-E)²/E"], "rows": rows}], "formula": "χ² = Σ[(O-E)² / E]"})

        if analysis == "independence_test":
            table = parse_contingency_table(str(form.get("contingency_table", "")))
            alpha = get_float(form, "alpha")
            statistic, p_value, df, expected = stats.chi2_contingency(table, correction=False)
            crit = stats.chi2.ppf(1 - alpha, df)
            observed_rows = [[f"Row {r + 1}"] + [round_value(value) for value in row] for r, row in enumerate(table.tolist())]
            expected_rows = [[f"Row {r + 1}"] + [round_value(value) for value in row] for r, row in enumerate(expected.tolist())]
            headers = ["Row"] + [f"Col {index + 1}" for index in range(table.shape[1])]
            return render_results(request, {"title": "Chi-square test for independence", "hypothesis": {"h0": "H₀: The row and column variables are independent.", "h1": "H₁: The row and column variables are associated."}, "summary_items": [("χ² statistic", statistic), ("df", df), ("Critical value", crit), ("p-value", p_value), ("Decision", "Reject H₀" if p_value < alpha else "Fail to reject H₀")], "tables": [{"title": "Observed counts", "headers": headers, "rows": observed_rows}, {"title": "Expected counts", "headers": headers, "rows": expected_rows}], "formula": "The app computed expected counts with (row total × column total) / grand total."})

        # ----- Chapter 11 -----
        if analysis == "one_way_anova":
            alpha = get_float(form, "alpha")
            groups = parse_group_lines(str(form.get("group_lines", "")))
            result = one_way_anova(groups, alpha)
            return render_results(request, {"title": "One-way ANOVA", "summary_items": result["summary"] + [("Conclusion", result["conclusion"])], "tables": [{"title": "ANOVA table", "headers": ["Source", "SS", "df", "MS", "F", "p-value"], "rows": result["anova_table"]}, {"title": "Bonferroni post-hoc comparisons", "headers": ["Comparison", "t-statistic", "p-value", "Adjusted α", "Result"], "rows": result["post_hoc"]}], "formula": "F = MS_between / MS_within"})

        if analysis == "one_way_anova_data":
            if dataframe is None:
                raise StatsError("Upload a CSV file first.")
            alpha = get_float(form, "alpha")
            selected_columns = [column for column in form.getlist("columns") if column]
            if len(selected_columns) < 2:
                raise StatsError("Select at least two columns.")
            groups = {column: series_from_dataframe(dataframe, column).tolist() for column in selected_columns}
            result = one_way_anova(groups, alpha)
            return render_results(request, {"title": "One-way ANOVA from uploaded columns", "summary_items": result["summary"] + [("Conclusion", result["conclusion"])], "tables": [{"title": "ANOVA table", "headers": ["Source", "SS", "df", "MS", "F", "p-value"], "rows": result["anova_table"]}, {"title": "Bonferroni post-hoc comparisons", "headers": ["Comparison", "t-statistic", "p-value", "Adjusted α", "Result"], "rows": result["post_hoc"]}], "formula": "Each selected numeric column is treated as one ANOVA group."})

        if analysis == "two_way_anova":
            alpha = get_float(form, "alpha")
            table = two_way_anova(parse_two_way_table(str(form.get("two_way_table", ""))), alpha)
            return render_results(request, {"title": "Two-way ANOVA", "tables": [{"title": "Two-way ANOVA table", "headers": ["Source", "SS", "df", "MS", "F", "Critical value", "p-value"], "rows": table["table"]}], "formula": "The app assumes a balanced design with the same number of replicates in every cell."})

        # ----- Chapter 12 -----
        if analysis in {"regression_manual", "regression_data"}:
            alpha = get_float(form, "alpha", required=False, default=0.05)
            if analysis == "regression_manual":
                x_values = parse_number_list(str(form.get("x_values", "")))
                y_values = parse_number_list(str(form.get("y_values", "")))
                if len(x_values) != len(y_values):
                    raise StatsError("x values and y values must have the same length.")
                x = pd.Series(x_values, dtype=float)
                y = pd.Series(y_values, dtype=float)
                x_label, y_label = "x", "y"
            else:
                if dataframe is None:
                    raise StatsError("Upload a CSV file first.")
                x_label = str(form.get("column", "") or "")
                y_label = str(form.get("second_column", "") or "")
                x, y = paired_numeric_data(dataframe, x_label, y_label)
            result = regression_summary(x, y, alpha)
            slope = next(value for label, value in result["summary"] if label == "Slope b₁")
            intercept = next(value for label, value in result["summary"] if label == "Intercept b₀")
            slope_value = float(slope)
            intercept_value = float(intercept)
            plot_html = scatter_with_line_plot(x, y, slope_value, intercept_value, "Scatterplot with regression line", x_label, y_label)
            return render_results(request, {"title": "Regression and correlation analysis", "hypothesis": result["hypothesis"], "summary_items": result["summary"], "tables": [{"title": "Regression ANOVA table", "headers": ["Source", "SS", "df", "MS", "F", "Critical value", "p-value"], "rows": result["anova_table"]}], "plot_html": plot_html, "formula": "ŷ = b₀ + b₁x and t = b₁ / SE(b₁)."})

        raise StatsError("Select a valid inference calculator.")
    except Exception as exc:  # noqa: BLE001
        message = str(exc) if isinstance(exc, StatsError) else "The inference calculation could not be completed."
        return render_results(request, {"title": "Inference calculator error", "error": message})
