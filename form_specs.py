from __future__ import annotations


def get_manual_sections() -> list[dict]:
    return [
        {
            "id": "probability",
            "title": "Probability calculators",
            "description": "Chapters 4, 5, and 6 calculators use manual entry only.",
            "cards": [
                {
                    "title": "Factorial / Permutations / Combinations",
                    "description": "Enter n and optionally r.",
                    "action": "/probability/calculate",
                    "analysis_options": [
                        ("factorial", "Factorial"),
                        ("permutations", "Permutations"),
                        ("combinations", "Combinations"),
                    ],
                    "fields": [
                        {"name": "n", "label": "n", "type": "number", "step": "1", "required": True},
                        {"name": "r", "label": "r", "type": "number", "step": "1"},
                    ],
                },
                {
                    "title": "Discrete distribution tools",
                    "description": "Supports custom distributions, geometric, binomial, hypergeometric, and Poisson.",
                    "action": "/probability/calculate",
                    "analysis_options": [
                        ("discrete_distribution", "Discrete probability distribution"),
                        ("geometric", "Geometric P(X=x)"),
                        ("binomial_pmf", "Binomial pdf"),
                        ("binomial_cdf", "Binomial cdf"),
                        ("hypergeometric_pmf", "Hypergeometric pdf"),
                        ("hypergeometric_cdf", "Hypergeometric cdf"),
                        ("poisson_pmf", "Poisson pdf"),
                        ("poisson_cdf", "Poisson cdf"),
                    ],
                    "fields": [
                        {"name": "x_values", "label": "x values", "type": "text", "placeholder": "1,2,3"},
                        {"name": "p_values", "label": "P(x) values", "type": "text", "placeholder": "0.2,0.3,0.5"},
                        {"name": "x", "label": "x", "type": "number", "step": "any"},
                        {"name": "n", "label": "n", "type": "number", "step": "1"},
                        {"name": "p", "label": "p", "type": "number", "step": "any"},
                        {"name": "a", "label": "a (success states in population)", "type": "number", "step": "1"},
                        {"name": "N", "label": "N (population size)", "type": "number", "step": "1"},
                        {"name": "mu", "label": "μ / mean", "type": "number", "step": "any"},
                    ],
                },
                {
                    "title": "Continuous distributions",
                    "description": "Exponential and normal distribution probability tools with shaded bell curves.",
                    "action": "/probability/calculate",
                    "analysis_options": [
                        ("exponential", "Exponential P(X < x)"),
                        ("standard_normal_left", "Standard normal left tail"),
                        ("standard_normal_right", "Standard normal right tail"),
                        ("standard_normal_between", "Standard normal between"),
                        ("normal_left", "Normal left tail"),
                        ("normal_right", "Normal right tail"),
                        ("normal_between", "Normal between"),
                        ("normal_inverse_left", "Find x from left area"),
                        ("normal_inverse_right", "Find x from right area"),
                        ("normal_inverse_symmetric", "Find symmetric x1 and x2"),
                    ],
                    "fields": [
                        {"name": "x", "label": "x", "type": "number", "step": "any"},
                        {"name": "x1", "label": "x1 or z1", "type": "number", "step": "any"},
                        {"name": "x2", "label": "x2 or z2", "type": "number", "step": "any"},
                        {"name": "lambda_value", "label": "λ", "type": "number", "step": "any"},
                        {"name": "mu", "label": "μ", "type": "number", "step": "any", "value": "0"},
                        {"name": "sigma", "label": "σ", "type": "number", "step": "any", "value": "1"},
                        {"name": "area", "label": "Area", "type": "number", "step": "any"},
                    ],
                },
            ],
        },
        {
            "id": "inference-manual",
            "title": "Confidence intervals and hypothesis tests",
            "description": "Manual-entry tools for Chapters 7 through 12.",
            "cards": [
                {
                    "title": "Chapter 7 confidence intervals",
                    "description": "One proportion, one mean, t critical values, t probabilities, and sample size formulas.",
                    "action": "/inference/calculate",
                    "analysis_options": [
                        ("ci_one_proportion", "CI for one proportion"),
                        ("sample_size_proportion", "Sample size for proportion"),
                        ("z_ci_one_mean", "Z-interval for one mean"),
                        ("t_ci_one_mean_summary", "t-interval for one mean (summary)"),
                        ("t_critical_lookup", "t critical value lookup"),
                        ("t_probability", "Probability from a t-score"),
                        ("sample_size_mean", "Sample size for mean"),
                    ],
                    "fields": [
                        {"name": "x", "label": "x / successes", "type": "number", "step": "any"},
                        {"name": "n", "label": "n", "type": "number", "step": "any"},
                        {"name": "confidence_level", "label": "Confidence level", "type": "number", "step": "any", "placeholder": "0.95"},
                        {"name": "p", "label": "p estimate", "type": "number", "step": "any", "placeholder": "0.5"},
                        {"name": "margin", "label": "Margin of error", "type": "number", "step": "any"},
                        {"name": "x_bar", "label": "x̄", "type": "number", "step": "any"},
                        {"name": "sigma", "label": "σ", "type": "number", "step": "any"},
                        {"name": "s", "label": "s", "type": "number", "step": "any"},
                        {"name": "df", "label": "df", "type": "number", "step": "1"},
                        {"name": "alpha", "label": "α", "type": "number", "step": "any", "placeholder": "0.05"},
                        {"name": "t_value", "label": "t-value", "type": "number", "step": "any"},
                    ],
                },
                {
                    "title": "Chapter 8 one-population tests",
                    "description": "Z-test, t-test, and one-proportion Z-test.",
                    "action": "/inference/calculate",
                    "analysis_options": [
                        ("z_test_one_mean", "Z-test for one mean"),
                        ("t_test_one_mean", "t-test for one mean"),
                        ("proportion_test", "One-proportion Z-test"),
                    ],
                    "fields": [
                        {"name": "x_bar", "label": "x̄", "type": "number", "step": "any"},
                        {"name": "sigma", "label": "σ", "type": "number", "step": "any"},
                        {"name": "s", "label": "s", "type": "number", "step": "any"},
                        {"name": "n", "label": "n", "type": "number", "step": "any"},
                        {"name": "alpha", "label": "α", "type": "number", "step": "any", "value": "0.05"},
                        {"name": "mu0", "label": "μ₀", "type": "number", "step": "any"},
                        {"name": "x", "label": "x / successes", "type": "number", "step": "any"},
                        {"name": "p0", "label": "p₀", "type": "number", "step": "any"},
                        {"name": "tail", "label": "Tail direction", "type": "select", "options": [("left", "Less than (<)"), ("right", "Greater than (>)"), ("two", "Not equal to (≠)")], "value": "two"},
                    ],
                },
                {
                    "title": "Chapter 9 two-population tests and intervals",
                    "description": "Manual-entry tests for means, proportions, and variances.",
                    "action": "/inference/calculate",
                    "analysis_options": [
                        ("two_sample_z_test", "Two-sample Z-test for means"),
                        ("two_sample_z_interval", "Two-sample Z-interval for means"),
                        ("welch_t_test", "Two-sample t-test (unequal variances)"),
                        ("welch_t_interval", "Two-sample t-interval (unequal variances)"),
                        ("pooled_t_test", "Two-sample t-test (equal variances)"),
                        ("two_proportion_z_test", "Two-proportion Z-test"),
                        ("two_proportion_z_interval", "Two-proportion Z-interval"),
                        ("two_variance_f_test", "Two-variance F-test"),
                    ],
                    "fields": [
                        {"name": "xbar1", "label": "x̄₁", "type": "number", "step": "any"},
                        {"name": "xbar2", "label": "x̄₂", "type": "number", "step": "any"},
                        {"name": "sigma1", "label": "σ₁", "type": "number", "step": "any"},
                        {"name": "sigma2", "label": "σ₂", "type": "number", "step": "any"},
                        {"name": "s1", "label": "s₁", "type": "number", "step": "any"},
                        {"name": "s2", "label": "s₂", "type": "number", "step": "any"},
                        {"name": "n1", "label": "n₁", "type": "number", "step": "any"},
                        {"name": "n2", "label": "n₂", "type": "number", "step": "any"},
                        {"name": "x1", "label": "x₁ / successes 1", "type": "number", "step": "any"},
                        {"name": "x2", "label": "x₂ / successes 2", "type": "number", "step": "any"},
                        {"name": "alpha", "label": "α", "type": "number", "step": "any", "value": "0.05"},
                        {"name": "confidence_level", "label": "Confidence level", "type": "number", "step": "any", "placeholder": "0.95"},
                        {"name": "tail", "label": "Tail direction", "type": "select", "options": [("left", "Less than (<)"), ("right", "Greater than (>)"), ("two", "Not equal to (≠)")], "value": "two"},
                    ],
                },
                {
                    "title": "Chapter 10 chi-square tools",
                    "description": "Critical values, goodness of fit, and test for independence.",
                    "action": "/inference/calculate",
                    "analysis_options": [
                        ("chi_square_critical", "Chi-square critical values"),
                        ("goodness_of_fit", "Goodness of fit test"),
                        ("independence_test", "Test for independence"),
                    ],
                    "fields": [
                        {"name": "df", "label": "df", "type": "number", "step": "1"},
                        {"name": "alpha", "label": "α", "type": "number", "step": "any", "value": "0.05"},
                        {"name": "observed", "label": "Observed counts", "type": "text", "placeholder": "12,18,20"},
                        {"name": "expected_percentages", "label": "Expected percentages", "type": "text", "placeholder": "30,30,40"},
                        {"name": "contingency_table", "label": "Contingency table", "type": "textarea", "placeholder": "10,15,20\n12,18,17"},
                    ],
                },
                {
                    "title": "Chapter 11 ANOVA",
                    "description": "One-way and two-way ANOVA using manual entry.",
                    "action": "/inference/calculate",
                    "analysis_options": [
                        ("one_way_anova", "One-way ANOVA"),
                        ("two_way_anova", "Two-way ANOVA"),
                    ],
                    "fields": [
                        {"name": "alpha", "label": "α", "type": "number", "step": "any", "value": "0.05"},
                        {"name": "group_lines", "label": "One-way groups", "type": "textarea", "placeholder": "12,14,13\n20,19,18\n15,16,14"},
                        {"name": "two_way_table", "label": "Two-way table", "type": "textarea", "placeholder": "10|11,14|15\n12|13,16|17"},
                    ],
                },
                {
                    "title": "Chapter 12 regression",
                    "description": "Manual-entry regression and correlation analysis.",
                    "action": "/inference/calculate",
                    "analysis_options": [("regression_manual", "Regression from manual x and y values")],
                    "fields": [
                        {"name": "x_values", "label": "x values", "type": "text", "placeholder": "1,2,3,4"},
                        {"name": "y_values", "label": "y values", "type": "text", "placeholder": "2,5,7,9"},
                        {"name": "alpha", "label": "α", "type": "number", "step": "any", "value": "0.05"},
                    ],
                },
            ],
        },
    ]



def get_data_sections() -> list[dict]:
    return [
        {
            "id": "charts",
            "title": "Chapter 2 charts and graphs",
            "description": "Choose one or two columns from the uploaded CSV and generate an interactive Plotly chart.",
            "cards": [
                {
                    "title": "Chart builder",
                    "description": "Histogram, bar, pie, Pareto, stacked/grouped bar, time series, and scatterplot.",
                    "action": "/charts/run",
                    "analysis_options": [
                        ("frequency_table", "Frequency table"),
                        ("histogram", "Histogram"),
                        ("bar_chart", "Bar chart"),
                        ("pie_chart", "Pie chart"),
                        ("pareto_chart", "Pareto chart"),
                        ("stacked_bar_chart", "Stacked bar chart"),
                        ("grouped_bar_chart", "Side-by-side bar chart"),
                        ("time_series_plot", "Time series plot"),
                        ("scatterplot", "Scatterplot"),
                    ],
                    "fields": [
                        {"name": "column", "label": "Primary column", "type": "select-column", "required": False},
                        {"name": "second_column", "label": "Second column", "type": "select-column", "required": False},
                        {"name": "bins", "label": "Histogram bins", "type": "number", "step": "1", "value": "10"},
                    ],
                }
            ],
        },
        {
            "id": "descriptive",
            "title": "Chapter 3 descriptive statistics",
            "description": "Run descriptive summaries on any numeric column in the uploaded data.",
            "cards": [
                {
                    "title": "Descriptive tools",
                    "description": "Basic stats, five-number summary, box plot, and percentile lookup.",
                    "action": "/descriptive/run",
                    "analysis_options": [
                        ("descriptive_stats", "Descriptive statistics"),
                        ("percentile_lookup", "Percentile lookup"),
                    ],
                    "fields": [
                        {"name": "column", "label": "Numeric column", "type": "select-column", "required": True},
                        {"name": "percentile", "label": "Percentile", "type": "number", "step": "any", "placeholder": "10"},
                    ],
                }
            ],
        },
        {
            "id": "data-inference",
            "title": "Data-based inference tools",
            "description": "These options use the cleaned uploaded dataset directly.",
            "cards": [
                {
                    "title": "t-interval from raw data",
                    "description": "Select a numeric column and a confidence level.",
                    "action": "/inference/calculate",
                    "analysis_options": [("t_ci_raw", "t-confidence interval from raw data")],
                    "fields": [
                        {"name": "column", "label": "Numeric column", "type": "select-column", "required": True},
                        {"name": "confidence_level", "label": "Confidence level", "type": "number", "step": "any", "placeholder": "0.95"},
                    ],
                },
                {
                    "title": "Paired t-test",
                    "description": "Select before and after columns from the uploaded CSV.",
                    "action": "/inference/calculate",
                    "analysis_options": [("paired_t_test", "Paired t-test")],
                    "fields": [
                        {"name": "column", "label": "Before column", "type": "select-column", "required": True},
                        {"name": "second_column", "label": "After column", "type": "select-column", "required": True},
                        {"name": "alpha", "label": "α", "type": "number", "step": "any", "value": "0.05"},
                        {"name": "tail", "label": "Tail direction", "type": "select", "options": [("left", "Less than (<)"), ("right", "Greater than (>)"), ("two", "Not equal to (≠)")], "value": "two"},
                    ],
                },
                {
                    "title": "One-way ANOVA from columns",
                    "description": "Select two or more numeric columns to treat as groups.",
                    "action": "/inference/calculate",
                    "analysis_options": [("one_way_anova_data", "One-way ANOVA from uploaded columns")],
                    "fields": [
                        {"name": "columns", "label": "Group columns", "type": "select-multiple-column", "required": True},
                        {"name": "alpha", "label": "α", "type": "number", "step": "any", "value": "0.05"},
                    ],
                },
                {
                    "title": "Regression from uploaded data",
                    "description": "Select x and y columns for correlation and regression output.",
                    "action": "/inference/calculate",
                    "analysis_options": [("regression_data", "Regression from uploaded columns")],
                    "fields": [
                        {"name": "column", "label": "x column", "type": "select-column", "required": True},
                        {"name": "second_column", "label": "y column", "type": "select-column", "required": True},
                        {"name": "alpha", "label": "α", "type": "number", "step": "any", "value": "0.05"},
                    ],
                },
            ],
        },
    ]
