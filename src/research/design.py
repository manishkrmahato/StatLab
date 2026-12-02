"""Data-generating processes and paired comparisons for the four research questions."""

from collections.abc import Callable
from functools import partial

import numpy as np
from scipy.special import expit, ndtr

from src.research.causal import estimate_ate
from src.research.estimators import (
    adjusted,
    binary,
    bootstrap_difference,
    normal_power,
    symmetric_estimate,
    welch,
)
from src.research.monitoring import cumulative_normal_p_values, reject_family, stop_at


def continuous_noise(rng, distribution, n):
    """Generate centered, unit-variance noise."""
    if distribution == "normal":
        return rng.normal(size=n)
    if distribution == "skewed":
        return rng.exponential(size=n) - 1
    if distribution == "heavy_tailed":
        return rng.standard_t(3, size=n) / np.sqrt(3)
    raise ValueError(f"Unknown outcome distribution {distribution}")


def _arm_sizes(condition):
    n = condition["n"]
    n_treatment = round(n * condition.get("allocation", 0.5))
    if not 2 <= n_treatment <= n - 2:
        raise ValueError("Require at least two observations per arm")
    return n - n_treatment, n_treatment


def reliability(condition, rng, bootstrap_rng, alpha, bootstrap_batch):
    n0, n1 = _arm_sizes(condition)
    effect, distribution = condition["effect"], condition["distribution"]
    if distribution == "binary":
        baseline = condition["baseline"]
        c = rng.binomial(n0, baseline)
        t = rng.binomial(n1, baseline + effect)
        return {
            method: partial(binary, c, n0, t, n1, test=method, alpha=alpha)
            for method in condition["methods"]
        }
    sigma = condition.get("treatment_sd", 1.0)
    c = continuous_noise(rng, distribution, n0)
    t = effect + sigma * continuous_noise(rng, distribution, n1)
    methods = {"welch": partial(welch, c, t, alpha)}
    if "known_normal_z" in condition["methods"]:
        se = np.sqrt(1 / n0 + sigma**2 / n1)
        methods["known_normal_z"] = partial(symmetric_estimate, t.mean() - c.mean(), se, alpha)
    if "percentile_bootstrap" in condition["methods"]:
        methods["percentile_bootstrap"] = partial(
            bootstrap_difference,
            c,
            t,
            bootstrap_rng,
            draws=condition["bootstrap_draws"],
            batch=bootstrap_batch,
            alpha=alpha,
        )
    return methods


def variance(condition, rng, alpha):
    n0, n1 = _arm_sizes(condition)
    x0, x1 = rng.normal(size=n0), rng.normal(size=n1)
    rho, distribution = condition["rho"], condition["distribution"]
    residual_sd = np.sqrt(1 - rho**2)
    y0 = rho * x0 + residual_sd * continuous_noise(rng, distribution, n0)
    y1 = condition["effect"] + rho * x1 + residual_sd * continuous_noise(rng, distribution, n1)
    # Center both departures analytically so that the population ATE stays unchanged.
    y1 += condition.get("slope_shift", 0) * x1
    y0 += condition.get("curvature", 0) * (x0**2 - 1)
    y1 += condition.get("curvature", 0) * (x1**2 - 1)
    return {
        "welch": partial(welch, y0, y1, alpha),
        "cuped": partial(adjusted, y0, y1, x0, x1, alpha=alpha),
        "interacted_ols": partial(adjusted, y0, y1, x0, x1, interacted=True, alpha=alpha),
    }


def sequential(condition, rng, alpha):
    looks = condition["looks_per_arm"]
    c = rng.normal(size=looks[-1])
    t = rng.normal(loc=condition["effect"], size=looks[-1])
    p_values = cumulative_normal_p_values(c, t, looks)
    results = {}
    for method in condition["methods"]:
        stop, rejection = stop_at(p_values, method, alpha)
        results[method] = {
            "reject": float(rejection),
            "stopping_n": 2 * looks[stop],
            **{f"stop_look_{i + 1}": float(i == stop) for i in range(len(looks))},
        }
    return results


def multiple(condition, rng, alpha):
    m, alternatives, rho = condition["m"], condition["alternatives"], condition["rho"]
    is_alternative = np.arange(m) < alternatives
    z = np.sqrt(rho) * rng.normal() + np.sqrt(1 - rho) * rng.normal(size=m)
    z += condition["effect"] * is_alternative
    p_values = ndtr(-z)
    results = {}
    for method in condition["methods"]:
        rejected = reject_family(p_values, method, alpha)
        discoveries = int(rejected.sum())
        false = int((rejected & ~is_alternative).sum())
        metrics = {
            "fwer": float(false > 0),
            "fdp": false / max(discoveries, 1),
            "discoveries": discoveries,
        }
        if alternatives:
            metrics["power"] = (discoveries - false) / alternatives
        results[method] = metrics
    return results


def causal_data(condition, rng):
    n = condition["n"]
    x = rng.uniform(-np.sqrt(3), np.sqrt(3), size=n)
    q = x**2 - 1
    strength = condition["confounding"]
    propensity = expit(strength * (0.8 * x + 0.9 * q))
    a = rng.binomial(1, propensity)
    y = 1 + x + q + a * (condition["effect"] + 0.5 * x) + rng.normal(size=n)
    return y, a, x, propensity


def causal(condition, rng, alpha):
    y, a, x, e = causal_data(condition, rng)
    return estimate_ate(
        y,
        a,
        x,
        propensity_quadratic=condition["propensity_quadratic"],
        outcome_quadratic=condition["outcome_quadratic"],
        known_propensity=e if condition["confounding"] == 0 else None,
        alpha=alpha,
    )


def comparison(condition, rng, bootstrap_rng, alpha, bootstrap_batch):
    """Return paired results plus estimator-specific numerical errors."""
    module = condition["module"]
    if module == "sequential":
        return sequential(condition, rng, alpha), {}
    if module == "multiple":
        return multiple(condition, rng, alpha), {}
    diagnostics = {}
    if module == "reliability":
        estimators = reliability(condition, rng, bootstrap_rng, alpha, bootstrap_batch)
    elif module == "variance":
        estimators = variance(condition, rng, alpha)
    elif module == "causal":
        try:
            estimators, diagnostics = causal(condition, rng, alpha)
        except (ArithmeticError, np.linalg.LinAlgError) as error:
            return {}, dict.fromkeys(condition["methods"], str(error))
    else:
        raise ValueError(f"Unknown module {module}")

    truth = condition["effect"]
    results, failures = {}, {}
    for method in condition["methods"]:
        try:
            estimator = estimators[method]
            estimate = estimator() if isinstance(estimator, Callable) else estimator
            metrics = {
                "estimate": estimate.effect,
                "coverage": float(estimate.lower <= truth <= estimate.upper),
                "width": estimate.upper - estimate.lower,
            }
            if estimate.p_value is not None:
                metrics["reject"] = float(estimate.p_value <= alpha)
            if method in {"ipw", "aipw"}:
                metrics.update(diagnostics)
            if not np.isfinite(list(metrics.values())).all():
                raise ArithmeticError("Non-finite reported statistic")
            results[method] = metrics
        except (ArithmeticError, np.linalg.LinAlgError) as error:
            failures[method] = str(error)
    return results, failures


def analytical_targets(condition, alpha):
    if condition["module"] == "sequential":
        return {
            "fixed_rejection": normal_power(
                condition["effect"],
                np.sqrt(2 / condition["looks_per_arm"][-1]),
                alpha,
            ),
            "maximum_n": 2 * condition["looks_per_arm"][-1],
        }
    if condition["module"] == "variance" and not (
        condition.get("curvature") or condition.get("slope_shift")
    ):
        return {"ideal_variance_reduction": condition["rho"] ** 2}
    if condition["module"] == "reliability" and "known_normal_z" in condition["methods"]:
        n0, n1 = _arm_sizes(condition)
        return {
            "known_normal_z_rejection": normal_power(
                condition["effect"],
                np.sqrt(1 / n0 + condition.get("treatment_sd", 1) ** 2 / n1),
                alpha,
            ),
        }
    if condition["module"] == "multiple" and condition["rho"] == 0:
        return {"unadjusted_fwer": 1 - (1 - alpha) ** (condition["m"] - condition["alternatives"])}
    return {}
