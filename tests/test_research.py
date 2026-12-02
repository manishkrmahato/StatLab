import itertools
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from src.research.causal import causal_scores, estimate_ate
from src.research.design import causal_data, comparison, continuous_noise
from src.research.estimators import (
    adjusted,
    binary,
    bootstrap_difference,
    cuped_coefficient,
    normal_mde,
    normal_power,
    welch,
)
from src.research.monitoring import cumulative_normal_p_values, reject_family, stop_at
from src.research.run import paired_reduction, run, streams, summarize


def test_welch_matches_scipy():
    c, t = [2, 3, 6, 1, 2], [3, 8, 1, 9, 2, 3]
    reference = stats.ttest_ind(t, c, equal_var=False)
    interval = reference.confidence_interval()
    actual = welch(c, t)
    assert actual.effect == pytest.approx(np.mean(t) - np.mean(c))
    assert actual.p_value == pytest.approx(reference.pvalue)
    assert (actual.lower, actual.upper) == pytest.approx(interval)


def test_newcombe_interval_and_pooled_z_match_reference():
    result = binary(19, 100, 40, 150, test="pooled_z")
    _, p = proportions_ztest([40, 19], [150, 100])
    ci = confint_proportions_2indep(40, 150, 19, 100, method="newcomb")
    assert result.p_value == pytest.approx(p)
    assert (result.lower, result.upper) == pytest.approx(ci)
    empty = binary(0, 10, 0, 20, test="fisher")
    assert empty.lower < 0 < empty.upper
    assert empty.p_value == 1


def test_sparse_fisher_type_one_by_exact_binomial_enumeration():
    n0, n1, baseline = 6, 9, 0.1
    mass = 0
    for c, t in itertools.product(range(n0 + 1), range(n1 + 1)):
        observed = binary(c, n0, t, n1, test="fisher")
        reference = stats.fisher_exact([[t, n1 - t], [c, n0 - c]])
        assert observed.p_value == pytest.approx(reference.pvalue)
        if observed.p_value <= 0.05:
            mass += stats.binom.pmf(c, n0, baseline) * stats.binom.pmf(t, n1, baseline)
    assert 0 < mass <= 0.05


@pytest.mark.parametrize("effect", [0, -0.3, 0.3])
def test_normal_power_matches_normal_distribution(effect):
    se, alpha = 0.1, 0.05
    low, high = stats.norm.ppf([alpha / 2, 1 - alpha / 2], scale=se)
    reference = stats.norm(loc=effect, scale=se)
    assert normal_power(effect, se, alpha) == pytest.approx(reference.cdf(low) + reference.sf(high))
    assert normal_power(normal_mde(se), se) == pytest.approx(0.8)


def test_bootstrap_arm_shift_and_batch_invariance():
    c, t = [0, 1, 2, 3, 4], [1, 2, 3, 4, 5, 6, 7]
    baseline = bootstrap_difference(c, t, np.random.default_rng(19), draws=37, batch=5)
    shifted = bootstrap_difference(c, np.array(t) + 2, np.random.default_rng(19), draws=37, batch=8)
    assert shifted.effect == pytest.approx(baseline.effect + 2)
    assert shifted.lower == pytest.approx(baseline.lower + 2)
    assert shifted.upper == pytest.approx(baseline.upper + 2)
    assert shifted.p_value is None


def test_cuped_slope_and_hc2_regression():
    x0, x1 = np.array([-2, -1, 0, 1, 2]), np.array([0, 1, 2, 3, 4])
    residual = np.array([1, -2, 2, -2, 1])
    y0, y1 = 3 + 2 * x0 + residual, 4 + 2 * x1 + residual
    theta = cuped_coefficient(y0, y1, x0, x1)
    assert theta == pytest.approx(2)
    assert np.mean(y1 - theta * x1) - np.mean(y0 - theta * x0) == pytest.approx(1)
    x = np.r_[x0, x1].astype(float)
    x -= x.mean()
    a = np.repeat([0, 1], 5)
    for interacted in (False, True):
        design = np.column_stack([np.ones(len(a)), a, x, *([a * x] if interacted else [])])
        fit = sm.OLS(np.r_[y0, y1], design).fit(cov_type="HC2")
        result = adjusted(y0, y1, x0, x1, interacted=interacted)
        assert result.effect == pytest.approx(1)
        assert (result.lower, result.upper) == pytest.approx(fit.conf_int()[1])
    zero_slope = cuped_coefficient(residual, residual + 1, x0, x1)
    assert zero_slope == pytest.approx(0)


def test_rho_squared_with_orthogonal_population_support():
    x = np.array([-1, -1, 1, 1])
    noise = np.array([-1, 1, -1, 1])
    for rho in [0, 0.3, 0.5, 0.7, 0.9]:
        y = rho * x + np.sqrt(1 - rho**2) * noise
        coefficient = cuped_coefficient(y, y + 1, x, x)
        assert coefficient == pytest.approx(rho)
        assert 1 - np.var(y - coefficient * x) / np.var(y) == pytest.approx(rho**2)


def test_interacted_regression_adds_population_covariate_variance():
    x0, x1 = np.arange(10.0), np.arange(10.0) + 2
    y0, y1 = 2 * x0 + np.sin(x0), 5 + 4 * x1 + np.cos(x1)
    a, x = np.repeat([0, 1], 10), np.r_[x0, x1]
    xc = x - x.mean()
    design = np.column_stack([np.ones(len(x)), a, xc, a * xc])
    fit = sm.OLS(np.r_[y0, y1], design).fit(cov_type="HC2")
    result = adjusted(y0, y1, x0, x1, interacted=True)
    se = np.sqrt(fit.bse[1] ** 2 + fit.params[3] ** 2 * x.var(ddof=1) / len(x))
    assert result.effect == pytest.approx(fit.params[1])
    assert (result.upper - result.lower) / 2 == pytest.approx(stats.norm.isf(0.025) * se)


def test_cumulative_looks_and_first_crossing():
    c, t, looks = [0, 1, 2, 3], [4, 3, 5, -10], [1, 3, 4]
    p = cumulative_normal_p_values(c, t, looks)
    for i, n in enumerate(looks):
        z = (np.mean(t[:n]) - np.mean(c[:n])) / np.sqrt(2 / n)
        assert p[i] == pytest.approx(2 * stats.norm.sf(abs(z)))
    assert stop_at([0.03, 0.01, 0.9], "naive") == (0, True)
    assert stop_at([0.03, 0.01, 0.9], "bonferroni_looks") == (1, True)
    assert stop_at([0.03, 0.01, 0.9], "fixed") == (2, False)
    assert stop_at([0.051, 0.051], "bonferroni_looks") == (1, False)
    assert stop_at([0.025, 0.8], "bonferroni_looks") == (0, True)


def test_bonferroni_and_bh_hand_calculated_step_up():
    p_values = [0.034, 0.001, 0.8, 0.021]
    assert reject_family(p_values, "unadjusted").tolist() == [True, True, False, True]
    assert reject_family(p_values, "bonferroni").tolist() == [False, True, False, False]
    assert reject_family(p_values, "fdr_bh").tolist() == [True, True, False, True]
    # BH takes all ranks through the last passing rank, including an earlier failure.
    assert reject_family([0.02, 0.03, 0.04], "fdr_bh").tolist() == [True] * 3


def test_ipw_aipw_analytical_scores():
    y, a, e = [5, 1, 4, 2], [1, 0, 1, 0], [0.25, 0.5, 0.5, 0.75]
    m0, m1 = [2, 2, 2, 2], [4, 4, 4, 4]
    ipw, aipw = causal_scores(y, a, e, m0, m1)
    assert ipw.tolist() == [20, -2, 8, -8]
    assert aipw.tolist() == [6, 4, 2, 2]


def test_double_robustness_under_exact_conditional_expectation():
    x = np.linspace(-np.sqrt(3), np.sqrt(3), 1001)
    m0, m1 = 1 + x + (x**2 - 1), 1.5 + 1.5 * x + (x**2 - 1)
    e_true = expit(0.8 * x + 0.9 * (x**2 - 1))
    e_wrong = expit(0.5 * x)
    for e, predicted0, predicted1, correct in [
        (e_true, 1 + x, 1.5 + 1.5 * x, True),
        (e_wrong, m0, m1, True),
        (e_wrong, 1 + x, 1.5 + 1.5 * x, False),
    ]:
        _, score0 = causal_scores(m0, np.zeros(len(x)), e, predicted0, predicted1)
        _, score1 = causal_scores(m1, np.ones(len(x)), e, predicted0, predicted1)
        error = (e_true * score1 + (1 - e_true) * score0).mean() - 0.5
        assert abs(error) < 1e-12 if correct else abs(error) > 0.1


def test_causal_recovers_known_effect_with_exact_balancing():
    x0 = np.tile(np.linspace(-1, 1, 11), 2)
    residual = np.repeat([-1, 1], 11)
    y0 = 2 + x0 + x0**2 + residual
    y1 = y0 + 0.5 + 0.5 * x0
    y, a, x = np.r_[y0, y1], np.repeat([0, 1], len(x0)), np.tile(x0, 2)
    results, diagnostics = estimate_ate(y, a, x)
    for result in results.values():
        assert result.effect == pytest.approx(0.5)
        assert result.lower < 0.5 < result.upper
    assert diagnostics["ess_treatment"] == pytest.approx(len(x0))
    assert diagnostics["max_weight"] == pytest.approx(2)


def test_limited_overlap_has_finite_estimates_and_lower_effective_n():
    rng = np.random.default_rng(442)
    y, a, x, e = causal_data({"n": 2400, "confounding": 2.5, "effect": 0.5}, rng)
    assert np.minimum(e, 1 - e).min() < 0.01
    results, diagnostics = estimate_ate(y, a, x)
    for result in results.values():
        assert np.isfinite([result.effect, result.lower, result.upper]).all()
    assert diagnostics["max_weight"] > 10
    assert diagnostics["ess_control"] < np.count_nonzero(a == 0)
    assert diagnostics["ess_treatment"] < np.count_nonzero(a == 1)


def test_mc_aggregation_and_paired_variance():
    rows = [{"estimate": x, "reject": reject} for x, reject in [(0, 1), (2, 0), (4, 0), (6, 0)]]
    result = summarize(rows, truth=3)
    assert result["bias"]["value"] == 0
    assert result["rmse"]["value"] == pytest.approx(np.sqrt(5))
    assert result["reject"]["value"] == 0.25
    assert result["reject"]["mcse"] == pytest.approx(0.25)
    assert summarize([{"reject": 0}] * 4, 0)["reject"]["mc_interval_95"][1] > 0
    half = [{"estimate": row["estimate"] / 2} for row in rows]
    assert paired_reduction(rows, half)["value"] == pytest.approx(0.75)
    assert paired_reduction(rows, half)["mcse"] == pytest.approx(0)


def test_stream_reproducibility_and_stage_independence():
    a, b = streams(3, 1, 2, 7)
    same, _ = streams(3, 1, 2, 7)
    values = a.normal(size=5)
    np.testing.assert_array_equal(values, same.normal(size=5))
    for key in [(3, 2, 2, 7), (3, 1, 3, 7), (3, 1, 2, 8)]:
        other, _ = streams(*key)
        assert not np.array_equal(values, other.normal(size=5))
    assert not np.array_equal(values, b.normal(size=5))


def test_smoke_matrix_and_metrics():
    run_output = run(Path("studies/matrix.toml"), "smoke")
    assert run_output["analysis"]["paired_methods"]
    seen = set()
    for summary in run_output["conditions"]:
        condition = summary["condition"]
        module = condition["module"]
        seen.add(module)
        declared = set(run_output["analysis"]["metrics"][module])
        assert set(summary["methods"]) == set(condition["methods"])
        for result in summary["methods"].values():
            assert result["completed"] + sum(result["failures"].values()) == summary["replications"]
            assert result["completed"] > 0
            for metric in result["metrics"]:
                name = "stop_look_<look>" if metric.startswith("stop_look_") else metric
                assert name in declared
    assert seen == {"reliability", "variance", "sequential", "multiple", "causal"}


def test_estimator_failures_are_recorded_for_singular_replicates():
    class ConstantRng:
        def normal(self, size):
            return np.ones(size)

    condition = {
        "module": "variance",
        "n": 10,
        "rho": 0.5,
        "effect": 0,
        "distribution": "normal",
        "methods": ["welch", "cuped", "interacted_ols"],
    }
    results, failures = comparison(condition, ConstantRng(), None, 0.05, 32)
    assert not results
    assert set(failures) == set(condition["methods"])


def test_invalid_inputs():
    with pytest.raises(ValueError):
        welch([1, np.nan], [1, 3])
    with pytest.raises(ValueError):
        binary(2.5, 5, 1, 5, test="fisher")
    with pytest.raises(ValueError):
        cumulative_normal_p_values([0, 0], [0, 0], [2, 1])
    with pytest.raises(ValueError):
        reject_family([-0.1], "fdr_bh")
    with pytest.raises(ValueError):
        causal_scores([1, 2], [0, 1], [0, 0.5], [2, 2], [3, 3])
    with pytest.raises(ArithmeticError):
        cuped_coefficient([1, 2], [2, 3], [1, 1], [2, 2])
    with pytest.raises(ValueError):
        continuous_noise(np.random.default_rng(1), "unknown", 2)
