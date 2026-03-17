from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import plot
from scipy import stats

ROUND_DIGITS = 4


class StatsError(ValueError):
    """Raised when a calculator input is invalid."""


class Tail(str):
    LEFT = "left"
    RIGHT = "right"
    TWO = "two"


# ---------- Formatting and parsing ----------


def round_value(value: Any, digits: int = ROUND_DIGITS) -> Any:
    if value is None:
        return "—"
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return "—"
        return round(float(value), digits)
    return value



def format_pairs(items: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    return [(label, round_value(value)) for label, value in items]



def parse_number_list(raw: str, *, allow_blank: bool = False) -> list[float]:
    if allow_blank and not raw.strip():
        return []
    tokens = [token.strip() for token in raw.replace("\n", ",").replace(";", ",").split(",")]
    values = [token for token in tokens if token]
    if not values:
        raise StatsError("Enter at least one numeric value.")
    try:
        return [float(value) for value in values]
    except ValueError as exc:
        raise StatsError("Use comma-separated numeric values only.") from exc



def parse_probability_list(raw: str) -> list[float]:
    values = parse_number_list(raw)
    if any(value < 0 for value in values):
        raise StatsError("Probabilities cannot be negative.")
    total = sum(values)
    if total > 1.000001 and total <= 100.000001:
        values = [value / 100 for value in values]
        total = sum(values)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise StatsError("Probabilities must sum to 1.0 or 100%.")
    return values



def parse_int(raw: str, label: str) -> int:
    try:
        value = int(float(raw))
    except ValueError as exc:
        raise StatsError(f"{label} must be an integer.") from exc
    return value



def ensure_probability(value: float, label: str = "Probability") -> float:
    if not 0 <= value <= 1:
        raise StatsError(f"{label} must be between 0 and 1.")
    return value



def ensure_positive(value: float, label: str) -> float:
    if value <= 0:
        raise StatsError(f"{label} must be greater than 0.")
    return value



def ensure_nonnegative(value: float, label: str) -> float:
    if value < 0:
        raise StatsError(f"{label} cannot be negative.")
    return value



def series_from_dataframe(dataframe: pd.DataFrame, column: str) -> pd.Series:
    if column not in dataframe.columns:
        raise StatsError(f"Column '{column}' was not found.")
    series = pd.to_numeric(dataframe[column], errors="coerce").dropna()
    if series.empty:
        raise StatsError(f"Column '{column}' does not contain usable numeric data.")
    return series.astype(float)



def paired_numeric_data(dataframe: pd.DataFrame, x_column: str, y_column: str) -> tuple[pd.Series, pd.Series]:
    missing = [column for column in [x_column, y_column] if column not in dataframe.columns]
    if missing:
        raise StatsError(f"Missing column(s): {', '.join(missing)}")
    paired = dataframe[[x_column, y_column]].apply(pd.to_numeric, errors="coerce").dropna()
    if paired.empty:
        raise StatsError("No paired numeric values were found after removing blanks.")
    return paired[x_column].astype(float), paired[y_column].astype(float)



def dataframe_preview(dataframe: pd.DataFrame, limit: int = 200) -> tuple[list[str], list[dict[str, Any]], int]:
    preview = dataframe.head(limit).copy()
    preview.insert(0, "_row", preview.index)
    return list(preview.columns), preview.to_dict(orient="records"), len(dataframe)



def dataframe_dtypes(dataframe: pd.DataFrame) -> list[tuple[str, str]]:
    return [(column, str(dtype)) for column, dtype in dataframe.dtypes.items()]



def plotly_div(figure: go.Figure) -> str:
    figure.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    return plot(figure, include_plotlyjs="cdn", output_type="div")



def clean_categorical(series: pd.Series) -> pd.Series:
    series = series.fillna("(Missing)").astype(str)
    return series.replace("", "(Blank)")


# ---------- Hypothesis test helpers ----------


def critical_values(distribution: str, alpha: float, tail: str, *, df: float | None = None, dfn: float | None = None, dfd: float | None = None) -> Any:
    if distribution == "z":
        if tail == Tail.LEFT:
            return stats.norm.ppf(alpha)
        if tail == Tail.RIGHT:
            return stats.norm.ppf(1 - alpha)
        return (-stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(1 - alpha / 2))
    if distribution == "t":
        if df is None:
            raise StatsError("Degrees of freedom are required for the t distribution.")
        if tail == Tail.LEFT:
            return stats.t.ppf(alpha, df)
        if tail == Tail.RIGHT:
            return stats.t.ppf(1 - alpha, df)
        return (-stats.t.ppf(1 - alpha / 2, df), stats.t.ppf(1 - alpha / 2, df))
    if distribution == "chi2":
        if df is None:
            raise StatsError("Degrees of freedom are required for the chi-square distribution.")
        return (stats.chi2.ppf(alpha, df), stats.chi2.ppf(1 - alpha, df))
    if distribution == "f":
        if dfn is None or dfd is None:
            raise StatsError("Both numerator and denominator degrees of freedom are required for the F distribution.")
        if tail == Tail.LEFT:
            return stats.f.ppf(alpha, dfn, dfd)
        if tail == Tail.RIGHT:
            return stats.f.ppf(1 - alpha, dfn, dfd)
        return (stats.f.ppf(alpha / 2, dfn, dfd), stats.f.ppf(1 - alpha / 2, dfn, dfd))
    raise StatsError("Unsupported distribution.")



def p_value_from_statistic(statistic: float, distribution: str, tail: str, *, df: float | None = None, dfn: float | None = None, dfd: float | None = None) -> float:
    if distribution == "z":
        if tail == Tail.LEFT:
            return stats.norm.cdf(statistic)
        if tail == Tail.RIGHT:
            return 1 - stats.norm.cdf(statistic)
        return 2 * (1 - stats.norm.cdf(abs(statistic)))
    if distribution == "t":
        if df is None:
            raise StatsError("Degrees of freedom are required for the t distribution.")
        if tail == Tail.LEFT:
            return stats.t.cdf(statistic, df)
        if tail == Tail.RIGHT:
            return 1 - stats.t.cdf(statistic, df)
        return 2 * (1 - stats.t.cdf(abs(statistic), df))
    if distribution == "chi2":
        if df is None:
            raise StatsError("Degrees of freedom are required for the chi-square distribution.")
        return 1 - stats.chi2.cdf(statistic, df)
    if distribution == "f":
        if dfn is None or dfd is None:
            raise StatsError("Both numerator and denominator degrees of freedom are required for the F distribution.")
        cdf_value = stats.f.cdf(statistic, dfn, dfd)
        if tail == Tail.LEFT:
            return cdf_value
        if tail == Tail.RIGHT:
            return 1 - cdf_value
        return 2 * min(cdf_value, 1 - cdf_value)
    raise StatsError("Unsupported distribution.")



def reject_null(statistic: float, crit: Any, tail: str) -> bool:
    if tail == Tail.LEFT:
        return statistic <= crit
    if tail == Tail.RIGHT:
        return statistic >= crit
    return statistic <= crit[0] or statistic >= crit[1]



def hypothesis_strings(parameter: str, null_value: float, tail: str) -> tuple[str, str]:
    if tail == Tail.LEFT:
        return (f"H₀: {parameter} ≥ {null_value}", f"H₁: {parameter} < {null_value}")
    if tail == Tail.RIGHT:
        return (f"H₀: {parameter} ≤ {null_value}", f"H₁: {parameter} > {null_value}")
    return (f"H₀: {parameter} = {null_value}", f"H₁: {parameter} ≠ {null_value}")


# ---------- Chart helpers ----------


def normal_curve_plot(mean: float, sigma: float, region: tuple[float | None, float | None], title: str) -> str:
    sigma = ensure_positive(sigma, "Standard deviation")
    x = np.linspace(mean - 4 * sigma, mean + 4 * sigma, 500)
    y = stats.norm.pdf(x, loc=mean, scale=sigma)
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Normal curve", line=dict(color="#244b95", width=3)))

    left, right = region
    if left is None:
        mask = x <= right
    elif right is None:
        mask = x >= left
    else:
        mask = (x >= left) & (x <= right)

    figure.add_trace(
        go.Scatter(
            x=x[mask],
            y=y[mask],
            mode="lines",
            fill="tozeroy",
            name="Shaded region",
            line=dict(color="#4f8cff", width=0),
            fillcolor="rgba(79, 140, 255, 0.35)",
        )
    )
    figure.update_layout(title=title, xaxis_title="x", yaxis_title="Density", template="plotly_white")
    return plotly_div(figure)



def exponential_curve_plot(lambda_value: float, x_value: float, title: str) -> str:
    lambda_value = ensure_positive(lambda_value, "λ")
    x_max = max(x_value * 1.5, 5 / lambda_value, 1)
    x = np.linspace(0, x_max, 500)
    y = lambda_value * np.exp(-lambda_value * x)
    mask = x <= max(x_value, 0)

    figure = go.Figure()
    figure.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Exponential curve", line=dict(color="#244b95", width=3)))
    figure.add_trace(
        go.Scatter(
            x=x[mask],
            y=y[mask],
            mode="lines",
            fill="tozeroy",
            name="Shaded region",
            line=dict(color="#4f8cff", width=0),
            fillcolor="rgba(79, 140, 255, 0.35)",
        )
    )
    figure.update_layout(title=title, xaxis_title="x", yaxis_title="Density", template="plotly_white")
    return plotly_div(figure)


def scatter_with_line_plot(x: pd.Series, y: pd.Series, slope: float, intercept: float, title: str, x_label: str, y_label: str) -> str:
    sorted_x = np.sort(x.to_numpy())
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Observed", marker=dict(color="#244b95", size=9)))
    figure.add_trace(
        go.Scatter(
            x=sorted_x,
            y=intercept + slope * sorted_x,
            mode="lines",
            name="Regression line",
            line=dict(color="#ff7f0e", width=3),
        )
    )
    figure.update_layout(title=title, xaxis_title=x_label, yaxis_title=y_label, template="plotly_white")
    return plotly_div(figure)


# ---------- Statistical engines ----------


def descriptive_statistics(series: pd.Series) -> dict[str, Any]:
    mode_values = series.mode().tolist()
    mode_text = ", ".join(str(round_value(value)) for value in mode_values[:5]) if mode_values else "No unique mode"
    q1, q3 = series.quantile([0.25, 0.75]).tolist()
    return {
        "summary": format_pairs(
            [
                ("Count", len(series)),
                ("Mean", series.mean()),
                ("Median", series.median()),
                ("Mode", mode_text),
                ("Maximum", series.max()),
                ("Minimum", series.min()),
                ("Range", series.max() - series.min()),
                ("Sample variance", series.var(ddof=1)),
                ("Sample standard deviation", series.std(ddof=1)),
                ("Q1", q1),
                ("Q3", q3),
            ]
        ),
        "five_number": [
            ["Minimum", round_value(series.min())],
            ["Q1", round_value(q1)],
            ["Median", round_value(series.median())],
            ["Q3", round_value(q3)],
            ["Maximum", round_value(series.max())],
        ],
        "box_plot": plotly_div(
            go.Figure(
                data=[go.Box(y=series, name="Distribution", boxmean=True, marker_color="#244b95")],
                layout=go.Layout(title="Box plot", template="plotly_white"),
            )
        ),
    }



def discrete_distribution_summary(x_values: list[float], probabilities: list[float]) -> list[tuple[str, Any]]:
    x = np.array(x_values, dtype=float)
    p = np.array(probabilities, dtype=float)
    mean_value = np.sum(x * p)
    variance = np.sum(((x - mean_value) ** 2) * p)
    return format_pairs(
        [
            ("Mean", mean_value),
            ("Variance", variance),
            ("Standard deviation", math.sqrt(variance)),
        ]
    )



def one_proportion_interval(x: float, n: float, confidence_level: float) -> dict[str, Any]:
    n = ensure_positive(n, "Sample size")
    p_hat = x / n
    alpha = 1 - confidence_level
    z_star = stats.norm.ppf(1 - alpha / 2)
    margin = z_star * math.sqrt((p_hat * (1 - p_hat)) / n)
    low = p_hat - margin
    high = p_hat + margin
    return {
        "summary": format_pairs(
            [
                ("Point estimate", p_hat),
                ("Margin of error", margin),
                ("Lower bound", low),
                ("Upper bound", high),
            ]
        ),
        "interpretation": f"We are {round_value(confidence_level * 100)}% confident that the true population proportion lies between {round_value(low)} and {round_value(high)}.",
    }



def z_interval_mean(x_bar: float, sigma: float, n: float, confidence_level: float) -> dict[str, Any]:
    sigma = ensure_positive(sigma, "Population standard deviation")
    n = ensure_positive(n, "Sample size")
    alpha = 1 - confidence_level
    z_star = stats.norm.ppf(1 - alpha / 2)
    margin = z_star * sigma / math.sqrt(n)
    return {
        "summary": format_pairs(
            [
                ("Point estimate", x_bar),
                ("Margin of error", margin),
                ("Lower bound", x_bar - margin),
                ("Upper bound", x_bar + margin),
            ]
        ),
        "interpretation": f"We are {round_value(confidence_level * 100)}% confident that the population mean lies between {round_value(x_bar - margin)} and {round_value(x_bar + margin)}.",
    }



def t_interval_mean(x_bar: float, s: float, n: float, confidence_level: float) -> dict[str, Any]:
    s = ensure_positive(s, "Sample standard deviation")
    n = ensure_positive(n, "Sample size")
    df = n - 1
    t_star = stats.t.ppf(1 - (1 - confidence_level) / 2, df)
    margin = t_star * s / math.sqrt(n)
    return {
        "summary": format_pairs(
            [
                ("Point estimate", x_bar),
                ("Margin of error", margin),
                ("Lower bound", x_bar - margin),
                ("Upper bound", x_bar + margin),
                ("Degrees of freedom", df),
            ]
        ),
        "interpretation": f"We are {round_value(confidence_level * 100)}% confident that the population mean lies between {round_value(x_bar - margin)} and {round_value(x_bar + margin)}.",
    }



def sample_size_for_proportion(confidence_level: float, p: float, margin: float) -> list[tuple[str, Any]]:
    ensure_probability(p, "Estimated proportion")
    margin = ensure_positive(margin, "Margin of error")
    z_star = stats.norm.ppf(1 - (1 - confidence_level) / 2)
    n = (z_star**2 * p * (1 - p)) / (margin**2)
    return format_pairs([("Required sample size", math.ceil(n)), ("Unrounded n", n)])



def sample_size_for_mean(confidence_level: float, sigma: float, margin: float) -> list[tuple[str, Any]]:
    sigma = ensure_positive(sigma, "Population standard deviation")
    margin = ensure_positive(margin, "Margin of error")
    z_star = stats.norm.ppf(1 - (1 - confidence_level) / 2)
    n = (z_star * sigma / margin) ** 2
    return format_pairs([("Required sample size", math.ceil(n)), ("Unrounded n", n)])



def one_way_anova(groups: dict[str, list[float]], alpha: float) -> dict[str, Any]:
    if len(groups) < 2:
        raise StatsError("At least two groups are required for one-way ANOVA.")
    clean_groups = {name: np.array(values, dtype=float) for name, values in groups.items() if len(values) > 0}
    if len(clean_groups) < 2:
        raise StatsError("At least two non-empty groups are required.")
    f_stat, p_value = stats.f_oneway(*clean_groups.values())
    all_values = np.concatenate(list(clean_groups.values()))
    grand_mean = all_values.mean()
    ss_between = sum(len(values) * (values.mean() - grand_mean) ** 2 for values in clean_groups.values())
    ss_within = sum(((values - values.mean()) ** 2).sum() for values in clean_groups.values())
    ss_total = ((all_values - grand_mean) ** 2).sum()
    k = len(clean_groups)
    n = len(all_values)
    df_between = k - 1
    df_within = n - k
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    critical = stats.f.ppf(1 - alpha, df_between, df_within)

    comparisons = []
    comparison_count = math.comb(k, 2)
    adjusted_alpha = alpha / comparison_count if comparison_count else alpha
    for left_name, right_name in combinations(clean_groups.keys(), 2):
        t_stat, pair_p = stats.ttest_ind(clean_groups[left_name], clean_groups[right_name], equal_var=False)
        comparisons.append(
            [
                f"{left_name} vs {right_name}",
                round_value(t_stat),
                round_value(pair_p),
                round_value(adjusted_alpha),
                "Significant" if pair_p < adjusted_alpha else "Not significant",
            ]
        )

    return {
        "summary": format_pairs(
            [
                ("F-statistic", f_stat),
                ("Critical value", critical),
                ("p-value", p_value),
                ("Groups", k),
                ("Total observations", n),
            ]
        ),
        "anova_table": [
            ["Between groups", round_value(ss_between), df_between, round_value(ms_between), round_value(f_stat), round_value(p_value)],
            ["Within groups", round_value(ss_within), df_within, round_value(ms_within), "—", "—"],
            ["Total", round_value(ss_total), n - 1, "—", "—", "—"],
        ],
        "post_hoc": comparisons,
        "conclusion": "Reject H₀" if p_value < alpha else "Fail to reject H₀",
    }



def parse_group_lines(raw: str) -> dict[str, list[float]]:
    groups: dict[str, list[float]] = {}
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    for index, line in enumerate(lines, start=1):
        groups[f"Group {index}"] = parse_number_list(line)
    return groups



def parse_two_way_table(raw: str) -> list[list[list[float]]]:
    rows = []
    for line in [line.strip() for line in raw.splitlines() if line.strip()]:
        cells = []
        for cell in [part.strip() for part in line.split(",")]:
            tokens = [token.strip() for token in cell.replace("/", "|").replace(";", "|").split("|") if token.strip()]
            if not tokens:
                raise StatsError("Each two-way ANOVA cell needs at least one numeric value.")
            cells.append([float(token) for token in tokens])
        rows.append(cells)
    if not rows or len(rows) < 2 or len(rows[0]) < 2:
        raise StatsError("Enter at least a 2 × 2 table.")
    column_count = len(rows[0])
    replicate_count = len(rows[0][0])
    for row in rows:
        if len(row) != column_count:
            raise StatsError("All rows in the two-way ANOVA table must have the same number of columns.")
        for cell in row:
            if len(cell) != replicate_count:
                raise StatsError("Use the same number of replicates in every two-way ANOVA cell.")
    return rows



def two_way_anova(table: list[list[list[float]]], alpha: float) -> dict[str, Any]:
    array = np.array(table, dtype=float)
    a, b, n = array.shape
    grand_mean = array.mean()
    row_means = array.mean(axis=(1, 2))
    col_means = array.mean(axis=(0, 2))
    cell_means = array.mean(axis=2)

    ss_a = b * n * np.sum((row_means - grand_mean) ** 2)
    ss_b = a * n * np.sum((col_means - grand_mean) ** 2)
    ss_ab = n * np.sum((cell_means - row_means[:, None] - col_means[None, :] + grand_mean) ** 2)
    ss_e = np.sum((array - cell_means[:, :, None]) ** 2)
    ss_t = np.sum((array - grand_mean) ** 2)

    df_a = a - 1
    df_b = b - 1
    df_ab = (a - 1) * (b - 1)
    df_e = a * b * (n - 1)

    ms_a = ss_a / df_a
    ms_b = ss_b / df_b
    ms_ab = ss_ab / df_ab
    ms_e = ss_e / df_e

    f_a = ms_a / ms_e
    f_b = ms_b / ms_e
    f_ab = ms_ab / ms_e

    return {
        "table": [
            ["Factor A", round_value(ss_a), df_a, round_value(ms_a), round_value(f_a), round_value(stats.f.ppf(1 - alpha, df_a, df_e)), round_value(1 - stats.f.cdf(f_a, df_a, df_e))],
            ["Factor B", round_value(ss_b), df_b, round_value(ms_b), round_value(f_b), round_value(stats.f.ppf(1 - alpha, df_b, df_e)), round_value(1 - stats.f.cdf(f_b, df_b, df_e))],
            ["Interaction", round_value(ss_ab), df_ab, round_value(ms_ab), round_value(f_ab), round_value(stats.f.ppf(1 - alpha, df_ab, df_e)), round_value(1 - stats.f.cdf(f_ab, df_ab, df_e))],
            ["Error", round_value(ss_e), df_e, round_value(ms_e), "—", "—", "—"],
            ["Total", round_value(ss_t), a * b * n - 1, "—", "—", "—", "—"],
        ]
    }



def regression_summary(x: pd.Series, y: pd.Series, alpha: float) -> dict[str, Any]:
    regression = stats.linregress(x, y)
    n = len(x)
    y_hat = regression.intercept + regression.slope * x
    y_mean = y.mean()
    ss_reg = np.sum((y_hat - y_mean) ** 2)
    ss_err = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y_mean) ** 2)
    ms_reg = ss_reg
    ms_err = ss_err / (n - 2)
    f_stat = ms_reg / ms_err
    f_critical = stats.f.ppf(1 - alpha, 1, n - 2)
    t_stat = regression.slope / regression.stderr
    t_critical = stats.t.ppf(1 - alpha / 2, n - 2)
    return {
        "summary": format_pairs(
            [
                ("Correlation coefficient r", regression.rvalue),
                ("Coefficient of determination r²", regression.rvalue**2),
                ("Slope b₁", regression.slope),
                ("Intercept b₀", regression.intercept),
                ("Slope t-statistic", t_stat),
                ("Slope p-value", regression.pvalue),
                ("Slope critical value", t_critical),
            ]
        ),
        "anova_table": [
            ["Regression", round_value(ss_reg), 1, round_value(ms_reg), round_value(f_stat), round_value(f_critical), round_value(1 - stats.f.cdf(f_stat, 1, n - 2))],
            ["Error", round_value(ss_err), n - 2, round_value(ms_err), "—", "—", "—"],
            ["Total", round_value(ss_tot), n - 1, "—", "—", "—", "—"],
        ],
        "hypothesis": {
            "h0": "H₀: ρ = 0",
            "h1": "H₁: ρ ≠ 0",
        },
    }



def parse_contingency_table(raw: str) -> np.ndarray:
    rows = []
    for line in [line.strip() for line in raw.splitlines() if line.strip()]:
        rows.append(parse_number_list(line))
    if not rows or len(rows) < 2 or len(rows[0]) < 2:
        raise StatsError("Enter a contingency table with at least two rows and two columns.")
    column_count = len(rows[0])
    if any(len(row) != column_count for row in rows):
        raise StatsError("All rows in the contingency table must have the same number of values.")
    return np.array(rows, dtype=float)
