"""Independent full-stack numerical bread for the causal covariance."""

import numpy as np
import pytest
import statsmodels.api as sm
from scipy.optimize._numdiff import approx_derivative
from scipy.special import expit
from scipy.stats import false_discovery_control, norm

from src.research.causal import estimate_ate
from src.research.design import causal_data
from src.research.monitoring import reject_family


@pytest.mark.parametrize(
    ("propensity_correct", "outcome_correct"),
    [
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ],
)
def test_full_stacked_sandwich_matches_causal_estimates(propensity_correct, outcome_correct):
    y, a, x, _ = causal_data(
        {"n": 480, "confounding": 1, "effect": 0.5}, np.random.default_rng(419)
    )
    treated = a == 1
    covariates = np.column_stack([np.ones_like(x), x, x**2 - 1])
    xp = covariates[:, : 3 if propensity_correct else 2]
    xy = covariates[:, : 3 if outcome_correct else 2]
    bp = sm.Logit(a, xp).fit(disp=False).params
    b0 = sm.OLS(y[~treated], xy[~treated]).fit().params
    b1 = sm.OLS(y[treated], xy[treated]).fit().params

    def moments(theta):
        effects = theta[-3:]
        p, c, t = np.split(theta[:-3], [len(bp), len(bp) + len(b0)])
        e = expit(xp @ p)
        m0, m1 = xy @ c, xy @ t
        scores = np.column_stack(
            [
                m1 - m0,
                a * y / e - (1 - a) * y / (1 - e),
                m1 - m0 + a * (y - m1) / e - (1 - a) * (y - m0) / (1 - e),
            ]
        )
        return np.column_stack(
            [
                xp * (a - e)[:, None],
                xy * ((1 - a) * (y - m0))[:, None],
                xy * (a * (y - m1))[:, None],
                scores - effects,
            ]
        )

    theta = np.r_[bp, b0, b1, np.zeros(3)]
    theta[-3:] = moments(theta)[:, -3:].mean(axis=0)
    jacobian = approx_derivative(lambda value: moments(value).mean(axis=0), theta)
    inverse = np.linalg.inv(jacobian)
    covariance = inverse @ np.cov(moments(theta), rowvar=False) @ inverse.T / len(y)
    estimates, _ = estimate_ate(
        y,
        a,
        x,
        propensity_quadratic=propensity_correct,
        outcome_quadratic=outcome_correct,
    )
    for index, method in enumerate(("outcome_regression", "ipw", "aipw"), -3):
        estimate = estimates[method]
        standard_error = (estimate.upper - estimate.lower) / (2 * norm.isf(0.025))
        assert estimate.effect == pytest.approx(theta[index], abs=1e-9)
        assert standard_error == pytest.approx(np.sqrt(covariance[index, index]), rel=1e-7)


def test_multiplicity_matches_independent_scipy_reference():
    p = np.array([0.04, 0.001, 0.52, 0.04, 0.007, 0.2, 0.00001, 1.0])
    np.testing.assert_array_equal(reject_family(p, "fdr_bh"), false_discovery_control(p) <= 0.05)
    np.testing.assert_array_equal(reject_family(p, "bonferroni"), np.minimum(len(p) * p, 1) <= 0.05)
