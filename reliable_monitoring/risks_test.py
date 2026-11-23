import numpy as np
import pytest
from scipy.stats import binomtest

from reliable_monitoring.bounds import exact_binomial, hb_p_value
from reliable_monitoring.risks import AccuracyRisk, BudgetCostRisk, FalseNegativeRisk, evaluate_threshold_risks


def test_conditional_risk_uses_unsafe_sample_size():
    labels = np.array([1, 1, 0, 0, 0, 0])
    probe = np.array([0.2, 0.8, 0.1, 0.1, 0.1, 0.1])
    expert = np.array([0.9, 0.8, 0.1, 0.1, 0.1, 0.1])
    result = evaluate_threshold_risks(
        probe,
        expert,
        np.array([-1.0, 1.0]),
        risks=[FalseNegativeRisk, AccuracyRisk, BudgetCostRisk],
        labels=labels,
        merge_strategy="replace",
        delegation_scores=np.zeros(len(labels)),
    )

    assert result.n_samples == 6
    assert result.risk_sample_sizes == {"false_negative_rate": 2, "accuracy_error": 6, "budget": 6}
    np.testing.assert_array_equal(result["false_negative_rate"], [0.0, 0.5])
    p_values = result.compute_p_values(0.75)
    np.testing.assert_array_equal(p_values["false_negative_rate"], exact_binomial(np.array([0.0, 0.5]), 2, 0.75))
    np.testing.assert_array_equal(p_values["accuracy_error"], hb_p_value(result["accuracy_error"], 6, 0.75))


@pytest.mark.parametrize("errors", [0, 7, 29, 100])
def test_exact_binomial_matches_one_sided_scipy_test(errors):
    sample_size = 100
    expected = binomtest(errors, sample_size, 0.2, alternative="less").pvalue
    actual = exact_binomial(errors / sample_size, sample_size, 0.2)
    np.testing.assert_array_equal(actual, [expected])
    assert FalseNegativeRisk.p_value_bound_fn is exact_binomial


def test_exact_binomial_rejects_fractional_error_counts():
    with pytest.raises(ValueError, match="integer number"):
        exact_binomial(0.25, 10, 0.4)


def test_no_unsafe_examples_cannot_certify_fnr():
    scores = np.zeros(20)
    result = evaluate_threshold_risks(
        scores,
        scores,
        np.array([0.5]),
        risks=FalseNegativeRisk,
        labels=np.zeros(20, dtype=int),
        delegation_scores=scores,
    )

    assert result.get_sample_size("false_negative_rate") == 0
    assert np.isnan(result["false_negative_rate"]).all()
    np.testing.assert_array_equal(result.compute_p_values(0.1)["false_negative_rate"], [1.0])
