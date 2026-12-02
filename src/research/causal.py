"""Low-dimensional ATE estimators with stacked estimating-equation uncertainty."""

import numpy as np
from scipy.optimize import root
from scipy.special import expit

from src.research.estimators import _alpha, _sample, symmetric_estimate, welch


def causal_scores(outcome, treatment, propensity, mean_control, mean_treatment):
    """Observation-level Horvitz-Thompson IPW and augmented IPW scores."""
    y, a, e, m0, m1 = map(_sample, (outcome, treatment, propensity, mean_control, mean_treatment))
    if len({len(v) for v in (y, a, e, m0, m1)}) != 1:
        raise ValueError("All causal score inputs must align")
    if not np.isin(a, [0, 1]).all() or np.any((e <= 0) | (e >= 1)):
        raise ValueError("Require binary treatment and propensities strictly between 0 and 1")
    ipw = a * y / e - (1 - a) * y / (1 - e)
    aipw = m1 - m0 + a * (y - m1) / e - (1 - a) * (y - m0) / (1 - e)
    return ipw, aipw


def _design(covariate, quadratic):
    columns = [np.ones(len(covariate)), covariate]
    if quadratic:
        columns.append(covariate**2 - 1)
    return np.column_stack(columns)


def _propensity(design, assignment):
    """Fit the unpenalized logistic score and return observation influence rows."""

    def score(beta):
        return design.T @ (expit(design @ beta) - assignment)

    def information(beta):
        probability = expit(design @ beta)
        return design.T @ ((probability * (1 - probability))[:, None] * design)

    beta = root(score, np.zeros(design.shape[1]), jac=information).x
    propensity = expit(design @ beta)
    if not np.isfinite(propensity).all() or np.any(
        (propensity <= 1e-12) | (propensity >= 1 - 1e-12)
    ):
        raise ArithmeticError("Fitted propensity reached a numerical boundary")
    observed_information = information(beta)
    # MINPACK can report no progress even when the starting value solves the score.
    # A small Newton step checks convergence on the coefficient scale.
    if np.linalg.norm(np.linalg.solve(observed_information, score(beta)), np.inf) > 1e-7:
        raise ArithmeticError("Logistic score did not converge")
    influence = np.linalg.solve(
        observed_information / len(design),
        (design * (assignment - propensity)[:, None]).T,
    ).T
    return propensity, influence


def _outcome_model(design, outcome, mask):
    arm_design = design[mask]
    beta, _, rank, _ = np.linalg.lstsq(arm_design, outcome[mask], rcond=None)
    if rank < design.shape[1] or len(arm_design) <= rank:
        raise ArithmeticError("Insufficient arm observations for the outcome model")
    mean = design @ beta
    scores = design * (mask * (outcome - mean))[:, None]
    influence = np.linalg.solve(arm_design.T @ arm_design / len(design), scores.T).T
    return mean, influence


def _estimate(score, nuisance_correction, alpha):
    influence = score - score.mean() + nuisance_correction
    return symmetric_estimate(score.mean(), influence.std(ddof=1) / np.sqrt(len(score)), alpha)


def _ess(weights):
    return float(weights.sum() ** 2 / (weights @ weights))


def estimate_ate(
    outcome,
    treatment,
    covariate,
    *,
    propensity_quadratic=True,
    outcome_quadratic=True,
    known_propensity=None,
    alpha=0.05,
):
    """Compare crude, standardized OLS, HT-IPW and AIPW estimates of the population ATE."""
    _alpha(alpha)
    y, a, x = map(_sample, (outcome, treatment, covariate))
    if len({len(y), len(a), len(x)}) != 1 or not np.isin(a, [0, 1]).all():
        raise ValueError("Require aligned data and binary treatment")
    treated = a.astype(bool)
    estimates = {"naive": welch(y[~treated], y[treated], alpha)}
    outcome_design = _design(x, outcome_quadratic)
    m0, if0 = _outcome_model(outcome_design, y, ~treated)
    m1, if1 = _outcome_model(outcome_design, y, treated)
    design_mean = outcome_design.mean(axis=0)
    estimates["outcome_regression"] = _estimate(m1 - m0, (if1 - if0) @ design_mean, alpha)

    if known_propensity is None:
        propensity_design = _design(x, propensity_quadratic)
        e, if_e = _propensity(propensity_design, a)
    else:
        e = _sample(known_propensity)
        if_e = None
    ipw, aipw = causal_scores(y, a, e, m0, m1)
    w1, w0 = a / e, (1 - a) / (1 - e)
    aipw_outcome = if1 @ ((1 - w1) @ outcome_design / len(y)) - if0 @ (
        (1 - w0) @ outcome_design / len(y)
    )

    def propensity_correction(y1, y0):
        if if_e is None:
            return 0
        gradient = -(w1 * (1 - e) * y1 + w0 * e * y0) @ propensity_design / len(y)
        return if_e @ gradient

    estimates["ipw"] = _estimate(ipw, propensity_correction(y, y), alpha)
    estimates["aipw"] = _estimate(
        aipw,
        aipw_outcome + propensity_correction(y - m1, y - m0),
        alpha,
    )
    weights = w1 + w0
    diagnostics = {
        "ess_control": _ess(w0),
        "ess_treatment": _ess(w1),
        "max_weight": float(weights.max()),
        "min_overlap": float(np.minimum(e, 1 - e).min()),
    }
    return estimates, diagnostics
