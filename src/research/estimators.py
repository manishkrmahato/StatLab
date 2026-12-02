"""Treatment-minus-control estimators for independent randomized arms."""

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import ndtr
from statsmodels.stats.proportion import confint_proportions_2indep

from src.hypothesis_testing import fishers_exact_test, two_proportion_z_test


@dataclass(frozen=True)
class Estimate:
    effect: float
    lower: float
    upper: float
    p_value: float | None = None


def _sample(values, minimum=2):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < minimum or not np.isfinite(values).all():
        raise ValueError(f"Expected a finite one-dimensional sample of size >= {minimum}")
    return values


def _alpha(alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")


def symmetric_estimate(effect, se, alpha=0.05, df=np.inf):
    if not np.isfinite([effect, se]).all() or se <= 0 or not df > 0:
        raise ArithmeticError("Interval requires positive finite uncertainty")
    quantile = stats.norm.isf(alpha / 2) if df == np.inf else stats.t.isf(alpha / 2, df)
    tail = ndtr(-abs(effect / se)) if df == np.inf else stats.t.sf(abs(effect / se), df)
    radius = quantile * se
    return Estimate(float(effect), float(effect - radius), float(effect + radius), float(2 * tail))


def welch(control, treatment, alpha=0.05):
    """Difference in sample means with Welch-Satterthwaite inference."""
    _alpha(alpha)
    control, treatment = _sample(control), _sample(treatment)
    vc = control.var(ddof=1) / len(control)
    vt = treatment.var(ddof=1) / len(treatment)
    if vc + vt == 0:
        raise ArithmeticError("Both sample variances are zero")
    df = (vc + vt) ** 2 / (vc**2 / (len(control) - 1) + vt**2 / (len(treatment) - 1))
    return symmetric_estimate(treatment.mean() - control.mean(), np.sqrt(vc + vt), alpha, df)


def binary(control_successes, n_control, treatment_successes, n_treatment, *, test, alpha=0.05):
    """Risk difference with Newcombe's Wilson hybrid CI and the chosen null test."""
    _alpha(alpha)
    for successes, size in ((control_successes, n_control), (treatment_successes, n_treatment)):
        if not all(isinstance(v, (int, np.integer)) for v in (successes, size)):
            raise ValueError("Counts and denominators must be integers")
        if not size > 0 or not 0 <= successes <= size:
            raise ValueError("Success count must be between zero and the positive arm size")
    if test not in {"pooled_z", "fisher"}:
        raise ValueError(f"Unknown binary test {test}")
    lower, upper = confint_proportions_2indep(
        treatment_successes,
        n_treatment,
        control_successes,
        n_control,
        compare="diff",
        method="newcomb",
        alpha=alpha,
    )
    test_function = two_proportion_z_test if test == "pooled_z" else fishers_exact_test
    p_value = test_function(control_successes, n_control, treatment_successes, n_treatment).p_value
    difference = treatment_successes / n_treatment - control_successes / n_control
    return Estimate(difference, float(lower), float(upper), p_value)


def bootstrap_difference(control, treatment, rng, *, draws=399, batch=32, alpha=0.05):
    """Percentile interval from resampling each arm separately."""
    _alpha(alpha)
    control, treatment = _sample(control), _sample(treatment)
    if any(
        not isinstance(value, int) or value < minimum for value, minimum in ((draws, 2), (batch, 1))
    ):
        raise ValueError("Bootstrap draws must be >= 2 and batch must be positive")
    if control.var() == treatment.var() == 0:
        raise ArithmeticError("Both arms are constant")
    # Separate streams make the result invariant to the memory batch size.
    control_rng, treatment_rng = rng.spawn(2)
    differences = np.empty(draws)
    for start in range(0, draws, batch):
        count = min(batch, draws - start)
        c = control[control_rng.integers(len(control), size=(count, len(control)))]
        t = treatment[treatment_rng.integers(len(treatment), size=(count, len(treatment)))]
        differences[start : start + count] = t.mean(axis=1) - c.mean(axis=1)
    lower, upper = np.quantile(differences, [alpha / 2, 1 - alpha / 2])
    return Estimate(float(treatment.mean() - control.mean()), float(lower), float(upper))


def normal_power(effect, se, alpha=0.05):
    """Exact two-sided Z-test power when the difference has known normal SE."""
    _alpha(alpha)
    if not np.isfinite([effect, se]).all() or se <= 0:
        raise ValueError("Effect and positive standard error must be finite")
    critical = stats.norm.isf(alpha / 2)
    shift = abs(effect) / se
    return float(ndtr(shift - critical) + ndtr(-shift - critical))


def normal_mde(se, power=0.8, alpha=0.05):
    """Invert known-variance two-sided normal power for the positive effect."""
    _alpha(alpha)
    if not alpha < power < 1 or not np.isfinite(se) or se <= 0:
        raise ValueError("Require alpha < target power < 1 and a finite positive SE")
    upper = stats.norm.isf(alpha / 2) + abs(stats.norm.ppf(power)) + 1
    return float(se * brentq(lambda shift: normal_power(shift, 1, alpha) - power, 0, upper))


def cuped_coefficient(control, treatment, x_control, x_treatment):
    """Estimate a common slope using within-arm centered covariate and outcome."""
    control, treatment, x_control, x_treatment = _adjustment_samples(
        control,
        treatment,
        x_control,
        x_treatment,
    )
    xc, xt = x_control - x_control.mean(), x_treatment - x_treatment.mean()
    denominator = xc @ xc + xt @ xt
    if denominator == 0:
        raise ArithmeticError("No within-arm covariate variation")
    return float((xc @ control + xt @ treatment) / denominator)


def _adjustment_samples(control, treatment, x_control, x_treatment):
    control, treatment, x_control, x_treatment = map(
        _sample,
        (control, treatment, x_control, x_treatment),
    )
    if len(control) != len(x_control) or len(treatment) != len(x_treatment):
        raise ValueError("Outcomes and baseline covariates must align within each arm")
    return control, treatment, x_control, x_treatment


def adjusted(control, treatment, x_control, x_treatment, *, interacted=False, alpha=0.05):
    """CUPED with common slope or interacted OLS, both with HC2 uncertainty."""
    _alpha(alpha)
    control, treatment, x_control, x_treatment = _adjustment_samples(
        control,
        treatment,
        x_control,
        x_treatment,
    )
    outcome = np.concatenate((control, treatment))
    x = np.concatenate((x_control, x_treatment))
    centered = x - x.mean()
    assignment = np.r_[np.zeros(len(control)), np.ones(len(treatment))]
    columns = [np.ones(len(x)), assignment, centered]
    if interacted:
        columns.append(assignment * centered)
    design = np.column_stack(columns)
    if min(len(control), len(treatment)) < 3 or np.linalg.matrix_rank(design) < len(columns):
        raise ArithmeticError("Insufficient observations or covariate variation for OLS")
    q, r = np.linalg.qr(design)
    coefficient = np.linalg.solve(r, q.T @ outcome)
    leverage = (q**2).sum(axis=1)
    if np.any(leverage >= 1 - 1e-12):
        raise ArithmeticError("Unit leverage prevents HC2 inference")
    residual = outcome - design @ coefficient
    contrast = q @ np.linalg.solve(r.T, np.eye(len(columns))[1])
    variance = np.sum(contrast**2 * residual**2 / (1 - leverage))
    if interacted:
        # Superpopulation ATE also varies with the sampled mean of X.
        variance += coefficient[3] ** 2 * x.var(ddof=1) / len(x)
    else:
        theta = coefficient[2]  # Same slope as the within-arm CUPED formula.
        effect = treatment.mean() - control.mean() - theta * (x_treatment.mean() - x_control.mean())
        return symmetric_estimate(effect, np.sqrt(variance), alpha)
    return symmetric_estimate(coefficient[1], np.sqrt(variance), alpha)
