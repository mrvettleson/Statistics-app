from __future__ import annotations

import math
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from scipy import stats

from stats_utils import (
    StatsError,
    discrete_distribution_summary,
    exponential_curve_plot,
    ensure_positive,
    ensure_probability,
    normal_curve_plot,
    parse_int,
    parse_number_list,
    parse_probability_list,
    round_value,
)

BASE_DIR = Path(__file__).resolve().parent.parent
router = APIRouter(prefix="/probability", tags=["probability"])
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


@router.post("/calculate", response_class=HTMLResponse)
async def calculate_probability(request: Request):
    form = await request.form()
    analysis = form.get("analysis", "")

    try:
        if analysis == "factorial":
            n = parse_int(str(form.get("n", "")), "n")
            if n < 0:
                raise StatsError("n must be 0 or greater.")
            result = math.factorial(n)
            return render_results(request, {"title": "Factorial", "summary_items": [("n", n), ("n!", result)], "formula": "n! = n × (n - 1) × ... × 1"})

        if analysis == "permutations":
            n = parse_int(str(form.get("n", "")), "n")
            r = parse_int(str(form.get("r", "")), "r")
            if not 0 <= r <= n:
                raise StatsError("Require 0 ≤ r ≤ n.")
            result = math.perm(n, r)
            return render_results(request, {"title": "Permutations", "summary_items": [("n", n), ("r", r), ("P(n,r)", result)], "formula": "P(n,r) = n! / (n-r)!"})

        if analysis == "combinations":
            n = parse_int(str(form.get("n", "")), "n")
            r = parse_int(str(form.get("r", "")), "r")
            if not 0 <= r <= n:
                raise StatsError("Require 0 ≤ r ≤ n.")
            result = math.comb(n, r)
            return render_results(request, {"title": "Combinations", "summary_items": [("n", n), ("r", r), ("C(n,r)", result)], "formula": "C(n,r) = n! / [r!(n-r)!]"})

        if analysis == "discrete_distribution":
            x_values = parse_number_list(str(form.get("x_values", "")))
            probabilities = parse_probability_list(str(form.get("p_values", "")))
            if len(x_values) != len(probabilities):
                raise StatsError("x values and P(x) values must have the same length.")
            rows = [[round_value(x), round_value(p)] for x, p in zip(x_values, probabilities, strict=False)]
            return render_results(
                request,
                {
                    "title": "Discrete probability distribution",
                    "summary_items": discrete_distribution_summary(x_values, probabilities),
                    "tables": [{"title": "Distribution", "headers": ["x", "P(x)"], "rows": rows}],
                    "formula": "Mean μ = Σ[x·P(x)], variance σ² = Σ[(x - μ)²·P(x)].",
                },
            )

        if analysis == "geometric":
            p = ensure_probability(get_float(form, "p"))
            x = parse_int(str(form.get("x", "")), "x")
            if x <= 0:
                raise StatsError("For the geometric distribution, x must be at least 1.")
            probability = stats.geom.pmf(x, p)
            return render_results(request, {"title": "Geometric distribution", "summary_items": [("p", p), ("x", x), ("P(X=x)", probability)], "formula": "P(X = x) = (1 - p)^(x - 1) p"})

        if analysis in {"binomial_pmf", "binomial_cdf"}:
            n = parse_int(str(form.get("n", "")), "n")
            x = parse_int(str(form.get("x", "")), "x")
            p = ensure_probability(get_float(form, "p"))
            value = stats.binom.pmf(x, n, p) if analysis == "binomial_pmf" else stats.binom.cdf(x, n, p)
            return render_results(request, {"title": "Binomial distribution", "summary_items": [("n", n), ("x", x), ("p", p), (("P(X=x)" if analysis == "binomial_pmf" else "P(X≤x)"), value)], "formula": "Binomial probabilities are computed with scipy.stats.binom."})

        if analysis in {"hypergeometric_pmf", "hypergeometric_cdf"}:
            a = parse_int(str(form.get("a", "")), "a")
            x = parse_int(str(form.get("x", "")), "x")
            N = parse_int(str(form.get("N", "")), "N")
            n = parse_int(str(form.get("n", "")), "n")
            value = stats.hypergeom.pmf(x, N, a, n) if analysis == "hypergeometric_pmf" else stats.hypergeom.cdf(x, N, a, n)
            label = "P(X=x)" if analysis == "hypergeometric_pmf" else "P(X≤x)"
            return render_results(request, {"title": "Hypergeometric distribution", "summary_items": [("a", a), ("N", N), ("n", n), ("x", x), (label, value)], "formula": "Hypergeometric probabilities use population size N, success states a, sample size n, and observed successes x."})

        if analysis in {"poisson_pmf", "poisson_cdf"}:
            mu = ensure_positive(get_float(form, "mu"), "μ")
            x = parse_int(str(form.get("x", "")), "x")
            value = stats.poisson.pmf(x, mu) if analysis == "poisson_pmf" else stats.poisson.cdf(x, mu)
            label = "P(X=x)" if analysis == "poisson_pmf" else "P(X≤x)"
            return render_results(request, {"title": "Poisson distribution", "summary_items": [("μ", mu), ("x", x), (label, value)], "formula": "Poisson probabilities are computed from the mean rate μ."})

        if analysis == "exponential":
            x = get_float(form, "x")
            lambda_value = ensure_positive(get_float(form, "lambda_value"), "λ")
            probability = stats.expon.cdf(x, scale=1 / lambda_value)
            plot_html = exponential_curve_plot(lambda_value, x, "Exponential distribution")
            return render_results(request, {"title": "Exponential distribution", "summary_items": [("λ", lambda_value), ("x", x), ("P(X < x)", probability)], "formula": "For X ~ Exponential(λ), P(X < x) = 1 - e^{-λx}.", "plot_html": plot_html})

        if analysis.startswith("standard_normal"):
            if analysis == "standard_normal_left":
                z = get_float(form, "x")
                probability = stats.norm.cdf(z)
                plot_html = normal_curve_plot(0, 1, (None, z), "Standard normal left tail")
                label = "P(Z ≤ z)"
                extra = [("z", z)]
            elif analysis == "standard_normal_right":
                z = get_float(form, "x")
                probability = 1 - stats.norm.cdf(z)
                plot_html = normal_curve_plot(0, 1, (z, None), "Standard normal right tail")
                label = "P(Z ≥ z)"
                extra = [("z", z)]
            else:
                z1 = get_float(form, "x1")
                z2 = get_float(form, "x2")
                if z2 < z1:
                    z1, z2 = z2, z1
                probability = stats.norm.cdf(z2) - stats.norm.cdf(z1)
                plot_html = normal_curve_plot(0, 1, (z1, z2), "Standard normal between two z-scores")
                label = "P(z1 < Z < z2)"
                extra = [("z1", z1), ("z2", z2)]
            return render_results(request, {"title": "Standard normal distribution", "summary_items": extra + [(label, probability)], "plot_html": plot_html, "formula": "Standard normal probabilities use μ = 0 and σ = 1."})

        if analysis.startswith("normal_") and not analysis.startswith("normal_inverse"):
            mu = get_float(form, "mu")
            sigma = ensure_positive(get_float(form, "sigma"), "σ")
            if analysis == "normal_left":
                x = get_float(form, "x")
                probability = stats.norm.cdf(x, loc=mu, scale=sigma)
                plot_html = normal_curve_plot(mu, sigma, (None, x), "Normal left tail")
                label = "P(X ≤ x)"
                extra = [("x", x)]
            elif analysis == "normal_right":
                x = get_float(form, "x")
                probability = 1 - stats.norm.cdf(x, loc=mu, scale=sigma)
                plot_html = normal_curve_plot(mu, sigma, (x, None), "Normal right tail")
                label = "P(X ≥ x)"
                extra = [("x", x)]
            else:
                x1 = get_float(form, "x1")
                x2 = get_float(form, "x2")
                if x2 < x1:
                    x1, x2 = x2, x1
                probability = stats.norm.cdf(x2, loc=mu, scale=sigma) - stats.norm.cdf(x1, loc=mu, scale=sigma)
                plot_html = normal_curve_plot(mu, sigma, (x1, x2), "Normal between two values")
                label = "P(x1 < X < x2)"
                extra = [("x1", x1), ("x2", x2)]
            return render_results(request, {"title": "Normal distribution", "summary_items": [("μ", mu), ("σ", sigma)] + extra + [(label, probability)], "plot_html": plot_html, "formula": "Normal probabilities use the normal CDF with the chosen mean and standard deviation."})

        if analysis.startswith("normal_inverse"):
            mu = get_float(form, "mu")
            sigma = ensure_positive(get_float(form, "sigma"), "σ")
            area = ensure_probability(get_float(form, "area"), "Area")
            if analysis == "normal_inverse_left":
                x = stats.norm.ppf(area, loc=mu, scale=sigma)
                plot_html = normal_curve_plot(mu, sigma, (None, x), "Normal inverse left tail")
                summary = [("μ", mu), ("σ", sigma), ("Area", area), ("x", x)]
            elif analysis == "normal_inverse_right":
                x = stats.norm.ppf(1 - area, loc=mu, scale=sigma)
                plot_html = normal_curve_plot(mu, sigma, (x, None), "Normal inverse right tail")
                summary = [("μ", mu), ("σ", sigma), ("Area", area), ("x", x)]
            else:
                tail_area = (1 - area) / 2
                x1 = stats.norm.ppf(tail_area, loc=mu, scale=sigma)
                x2 = stats.norm.ppf(1 - tail_area, loc=mu, scale=sigma)
                plot_html = normal_curve_plot(mu, sigma, (x1, x2), "Symmetric central area")
                summary = [("μ", mu), ("σ", sigma), ("Area", area), ("x1", x1), ("x2", x2)]
            return render_results(request, {"title": "Normal inverse lookup", "summary_items": summary, "plot_html": plot_html, "formula": "Inverse normal calculations use the percent-point function (PPF)."})

        raise StatsError("Select a valid probability calculator.")
    except Exception as exc:  # noqa: BLE001
        message = str(exc) if isinstance(exc, StatsError) else "The probability calculation could not be completed."
        return render_results(request, {"title": "Probability calculator error", "error": message})
