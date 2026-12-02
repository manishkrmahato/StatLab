"""Inference for scheduled looks and families of simultaneous tests."""

import numpy as np
from scipy.special import ndtr
from statsmodels.stats.multitest import multipletests

from src.research.estimators import _alpha, _sample


def cumulative_normal_p_values(control, treatment, looks, *, sigma=1.0):
    """Exact marginal two-sided p-values for balanced Gaussian arms with known SD."""
    control, treatment = _sample(control, 1), _sample(treatment, 1)
    looks = np.asarray(looks)
    if (
        len(control) != len(treatment)
        or looks.ndim != 1
        or not len(looks)
        or looks.dtype.kind not in "iu"
        or looks[0] < 1
        or looks[-1] != len(control)
        or np.any(np.diff(looks) <= 0)
        or not np.isfinite(sigma)
        or sigma <= 0
    ):
        raise ValueError(
            "Require balanced arms, positive SD and increasing integer looks to horizon"
        )
    cumulative_difference = np.cumsum(treatment - control)[looks - 1]
    return 2 * ndtr(-abs(cumulative_difference) / (sigma * np.sqrt(2 * looks)))


def _p_values(values):
    values = _sample(values, 1)
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must be between zero and one")
    return values


def stop_at(p_values, method, alpha=0.05):
    """Return the zero-based stopping look and whether the test rejects there."""
    _alpha(alpha)
    p_values = _p_values(p_values)
    if method == "fixed":
        return len(p_values) - 1, bool(p_values[-1] <= alpha)
    if method not in {"naive", "bonferroni_looks"}:
        raise ValueError(f"Unknown monitoring method {method}")
    threshold = alpha if method == "naive" else alpha / len(p_values)
    crossings = np.flatnonzero(p_values <= threshold)
    return (int(crossings[0]), True) if len(crossings) else (len(p_values) - 1, False)


def reject_family(p_values, method, alpha=0.05):
    _alpha(alpha)
    p_values = _p_values(p_values)
    if method == "unadjusted":
        return p_values <= alpha
    if method not in {"bonferroni", "fdr_bh"}:
        raise ValueError(f"Unknown family testing method {method}")
    return multipletests(p_values, alpha=alpha, method=method, returnsorted=False)[0]
