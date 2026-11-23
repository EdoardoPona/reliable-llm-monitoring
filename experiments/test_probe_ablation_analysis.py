import json
from types import SimpleNamespace

import dv_cascade_comparison
import numpy as np
import pytest
from dv_cascade_comparison import run_ltt_calibration
from dv_ltt_cascade import calibration_reference_scores, make_threshold_grid, pareto_ht_opt_split
from ltt_coverage_validation import run_accuracy_trial
from probe_ablation_analysis import (
    METHOD_SPECIFIC_MERGE_STRATEGIES,
    _mean_ltt_results,
    _realized_budget_curve,
    evaluate_accuracy_guarantee_artifact,
    evaluate_artifact,
)
from saved_ablation_runs import load_saved_run
from sklearn.metrics import roc_auc_score

from reliable_monitoring.cascade import probe_uncertainty


@pytest.mark.parametrize("use_development", [False, True])
def test_ltt_grid_excludes_evaluation_and_hypothesis_testing_scores(monkeypatch, use_development):
    n = 100
    labels = np.tile([0, 1], n // 2)
    scores = 0.1 + 0.8 * labels
    dv = np.linspace(-0.2, 0.2, n)
    ht, opt = pareto_ht_opt_split(n, 0.3, 42)
    development = np.array([-0.4, 0.4]) if use_development else None
    dev_probe = np.array([0.2, 0.8]) if use_development else None
    expected = make_threshold_grid(dv[opt] if development is None else development, 10)
    expected_reference = scores[opt] if dev_probe is None else dev_probe
    captured = []
    cdf_references = []
    original_builder = dv_cascade_comparison.build_risk_pareto_ltt

    def capture_grid(**kwargs):
        captured.append(kwargs["tau_grid"].copy())
        return original_builder(**kwargs)

    def capture_cdf_reference(values, reference=None):
        assert reference is not None
        cdf_references.append(reference.copy())
        return probe_uncertainty(values, reference=reference)

    monkeypatch.setattr(dv_cascade_comparison, "build_risk_pareto_ltt", capture_grid)
    monkeypatch.setattr(dv_cascade_comparison, "probe_uncertainty", capture_cdf_reference)
    config = SimpleNamespace(
        guarantee_probability=0.9,
        tau_steps=10,
        guaranteed_risk="budget",
        n_alpha_steps=2,
        pareto_testing=True,
        opt_risk="accuracy_error",
        pareto_split_proportion=0.3,
        seed=42,
    )
    for heldout_extreme in (1.0, 1000.0):
        changed_dv = dv.copy()
        changed_dv[ht] = heldout_extreme
        changed_ps = scores.copy()
        changed_ps[ht] = 0.2 if heldout_extreme == 1.0 else 0.8
        run_ltt_calibration(
            changed_ps,
            scores,
            labels,
            changed_dv,
            scores,
            scores,
            labels,
            np.full(n, heldout_extreme),
            development,
            "continuous",
            config,
            "replace",
            dev_probe_scores=dev_probe,
        )
    # Each call builds CTD and calibrated uncertainty in that order.
    np.testing.assert_array_equal(captured[0], expected)
    np.testing.assert_array_equal(captured[2], expected)
    for reference in cdf_references:
        np.testing.assert_array_equal(reference, expected_reference)
    expected_uncertainty_grid = make_threshold_grid(
        probe_uncertainty(expected_reference, reference=expected_reference), 10
    )
    np.testing.assert_array_equal(captured[1], expected_uncertainty_grid)
    np.testing.assert_array_equal(captured[3], expected_uncertainty_grid)


@pytest.mark.parametrize("missing", ["probe", "dv"])
def test_incomplete_development_scores_use_matching_optimisation_examples(missing):
    opt_probe, opt_dv = np.array([0.2, 0.8]), np.array([-0.2, 0.2])
    probe_reference, dv_reference = calibration_reference_scores(
        opt_probe,
        opt_dv,
        None if missing == "probe" else np.array([0.1, 0.9]),
        None if missing == "dv" else np.array([-0.4, 0.4]),
    )
    np.testing.assert_array_equal(probe_reference, opt_probe)
    np.testing.assert_array_equal(dv_reference, opt_dv)


def test_fnr_calibration_reports_conditional_sample_counts():
    labels = np.tile([0, 0, 1, 1, 1], 80)
    scores = 0.1 + 0.8 * labels
    delegation = np.linspace(-0.4, 0.4, len(labels))
    config = SimpleNamespace(
        guarantee_probability=0.9,
        tau_steps=10,
        guaranteed_risk="false_negative_rate",
        guarantee_alphas=[0.1],
        pareto_testing=True,
        opt_risk="budget",
        pareto_split_proportion=0.3,
        seed=42,
    )
    results, _ = run_ltt_calibration(
        scores,
        scores,
        labels,
        delegation,
        scores,
        scores,
        labels,
        delegation,
        np.array([-0.5, 0.5]),
        "continuous",
        config,
        "replace",
        dev_probe_scores=np.array([0.1, 0.9]),
    )

    ht, _ = pareto_ht_opt_split(len(labels), 0.3, 42)
    for method in ("CTD", "Unc. calibrated"):
        point = results[method][0]
        assert point["calibration_sample_size"] == int(labels[ht].sum())
        assert point["evaluation_sample_size"] == 240
        assert point["realized_guaranteed_risk"] == 0.0
        assert point["realized_budget"] == 0.0


def test_evaluate_saved_score_artifact(tmp_path):
    rng = np.random.default_rng(12)
    n = 512
    labels = rng.integers(0, 2, n)
    signal = labels + rng.normal(0, 0.9, n)
    probe = 1 / (1 + np.exp(-signal))
    expert = 1 / (1 + np.exp(-(labels + rng.normal(0, 0.55, n))))
    true_probe = np.where(labels == 1, probe, 1 - probe)
    true_expert = np.where(labels == 1, expert, 1 - expert)
    value = true_expert - true_probe
    dv = value + rng.normal(0, 0.15, n)

    scores_path = tmp_path / "scores.npz"
    np.savez_compressed(
        scores_path,
        dev_dv=np.linspace(-0.5, 0.5, 120),
        dev_probe=np.linspace(0.1, 0.9, 120),
        test_probe=probe,
        test_expert=expert,
        test_labels=labels,
        test_value=value,
        test_dv=dv,
        test_groups=np.array(["a", "b"] * (n // 2)),
    )
    metadata = {
        "config": {
            "cell_name": "attention_attention",
            "expert_name": "strong",
            "seed": 42,
            "probe": {"type": "attention"},
            "dv_probe": {"type": "attention"},
            "calib_fraction": 0.5,
            "guarantee_probability": 0.9,
            "tau_steps": 12,
            "n_alpha_steps": 6,
            "pareto_testing": True,
            "pareto_split_proportion": 0.3,
            "opt_risk": "accuracy_error",
            "merge_strategy": "replace",
            "batch_size": 32,
            "n_k_steps": 6,
        }
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))

    result = evaluate_artifact(scores_path)

    assert result["cell"] == "attention_attention"
    assert result["threshold_grid_source"] == "development"
    assert result["uncertainty_cdf_source"] == "development"
    assert 0 <= result["probe_auc"] <= 1
    assert -1 <= result["dv_spearman"] <= 1
    assert result["opt_risk"] == "accuracy_error"
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "ablation_ranking_comparison_B32.pdf").exists()

    auc_result = evaluate_artifact(
        scores_path,
        opt_risk="roc_auc_error",
        results_filename="results_roc_auc_error.json",
        write_cell_figure=False,
    )
    assert auc_result["opt_risk"] == "roc_auc_error"
    assert (tmp_path / "results_roc_auc_error.json").exists()
    assert json.loads((tmp_path / "results.json").read_text())["opt_risk"] == "accuracy_error"

    avg_result = evaluate_artifact(
        scores_path,
        opt_risk="roc_auc_error",
        merge_strategy="avg",
        results_filename="results_roc_auc_error_avg.json",
        write_cell_figure=False,
    )
    assert avg_result["merge_strategy"] == "avg"
    assert metadata["config"]["merge_strategy"] == "replace"
    assert (tmp_path / "results_roc_auc_error_avg.json").exists()

    method_specific = evaluate_artifact(
        scores_path,
        opt_risk="roc_auc_error",
        method_merge_strategies=METHOD_SPECIFIC_MERGE_STRATEGIES,
        results_filename="results_roc_auc_error_method_specific.json",
        write_cell_figure=False,
    )
    assert method_specific["method_merge_strategies"] == METHOD_SPECIFIC_MERGE_STRATEGIES
    assert method_specific["ltt"]["CTD"] == auc_result["ltt"]["CTD"]
    assert method_specific["ltt"]["Unc. calibrated"] == avg_result["ltt"]["Unc. calibrated"]
    for metric in ("auc", "accuracy"):
        np.testing.assert_allclose(
            method_specific["topk"]["signals"]["DV top-k"][metric],
            auc_result["topk"]["signals"]["DV top-k"][metric],
        )
        np.testing.assert_allclose(
            method_specific["topk"]["signals"]["Unc. top-k"][metric],
            avg_result["topk"]["signals"]["Unc. top-k"][metric],
        )


def test_panel_data_uses_metric_specific_calibrations():
    alpha = [0.1, 0.2]
    auc_runs = [
        {
            "ltt": {
                name: [
                    {"alpha": budget, "auc": value, "accuracy": -1.0}
                    for budget, value in zip(alpha, (0.81, 0.84), strict=True)
                ]
                for name in ("CTD", "Unc. calibrated")
            }
        }
    ]
    accuracy_runs = [
        {
            "ltt": {
                name: [
                    {"alpha": budget, "auc": -1.0, "accuracy": value}
                    for budget, value in zip(alpha, (0.71, 0.76), strict=True)
                ]
                for name in ("CTD", "Unc. calibrated")
            }
        }
    ]

    curves = _mean_ltt_results(auc_runs, accuracy_runs)

    np.testing.assert_allclose(curves["CTD"][0], alpha)
    np.testing.assert_allclose(curves["CTD"][1], [0.81, 0.84])
    np.testing.assert_allclose(curves["CTD"][2], [0.71, 0.76])


def test_realized_budget_curve_aggregates_seeds():
    runs = [{"ltt": {"CTD": [{"alpha": 0.2, "realized_budget": value}]}} for value in (0.10, 0.15, 0.20)]

    alpha, mean, std = _realized_budget_curve(runs)

    np.testing.assert_allclose(alpha, [0.2])
    np.testing.assert_allclose(mean, [0.15])
    np.testing.assert_allclose(std, [np.std([0.10, 0.15, 0.20])])


def test_evaluate_accuracy_guarantee_from_saved_scores(tmp_path):
    rng = np.random.default_rng(7)
    n = 800
    labels = rng.integers(0, 2, n)
    probe = np.clip(0.25 + 0.5 * labels + rng.normal(0, 0.2, n), 0.001, 0.999)
    expert = np.clip(0.1 + 0.8 * labels + rng.normal(0, 0.1, n), 0.001, 0.999)
    dv = -np.abs(probe - 0.5) + rng.normal(0, 0.03, n)

    scores_path = tmp_path / "scores.npz"
    np.savez_compressed(
        scores_path,
        test_probe=probe,
        test_expert=expert,
        test_labels=labels,
        test_dv=dv,
    )
    metadata = {
        "config": {
            "cell_name": "attention_attention",
            "expert_name": "strong",
            "seed": 42,
        }
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))

    result = evaluate_accuracy_guarantee_artifact(
        scores_path,
        guarantee_performance_levels=[0.70, 0.75],
        shared_config={
            "calib_fraction": 0.5,
            "guarantee_probability": 0.9,
            "tau_steps": 20,
            "pareto_testing": True,
            "pareto_split_proportion": 0.3,
            "merge_strategy": "replace",
        },
    )

    assert result["guaranteed_risk"] == "accuracy_error"
    assert result["threshold_grid_source"] == "optimisation"
    assert result["uncertainty_cdf_source"] == "optimisation"
    assert result["opt_risk"] == "budget"
    assert result["ltt"]["CTD"]
    assert all("target_performance" in row for row in result["ltt"]["CTD"])
    assert not (tmp_path / "results.json").exists()


def test_accuracy_validation_trial_reports_risk_and_budget():
    rng = np.random.default_rng(22)
    n = 1000
    labels = rng.integers(0, 2, n)
    probe = np.clip(0.25 + 0.5 * labels + rng.normal(0, 0.2, n), 0.001, 0.999)
    expert = np.clip(0.1 + 0.8 * labels + rng.normal(0, 0.1, n), 0.001, 0.999)
    dv = -np.abs(probe - 0.5) + rng.normal(0, 0.03, n)

    result = run_accuracy_trial(
        probe,
        expert,
        labels,
        dv,
        target_accuracy=0.70,
        delta=0.1,
        dv_tau_grid=np.linspace(dv.min() - 0.01, dv.max() + 0.01, 30),
        seed=42,
        calib_fraction=0.5,
        pareto_split_proportion=0.3,
        merge_strategy="replace",
    )

    assert result["valid"]
    assert 0 <= result["realized_accuracy"] <= 1
    assert 0 <= result["realized_budget"] <= 1
    assert result["violation"] == (result["realized_accuracy"] < result["target_accuracy"])
    assert result["empirical_valid"]
    assert 0 <= result["empirical_realized_accuracy"] <= 1
    assert 0 <= result["empirical_realized_budget"] <= 1
    assert result["empirical_violation"] == (result["empirical_realized_accuracy"] < result["target_accuracy"])


def test_ltt_calibration_requires_explicit_guaranteed_risk():
    scores = np.linspace(0.1, 0.9, 20)
    labels = np.tile([0, 1], 10)
    config = SimpleNamespace(guarantee_probability=0.9, tau_steps=10)

    with pytest.raises(ValueError, match="missing required 'guaranteed_risk'"):
        run_ltt_calibration(
            calib_ps=scores,
            calib_bs=scores,
            calib_labels=labels,
            calib_dv=scores,
            eval_ps=scores,
            eval_bs=scores,
            eval_labels=labels,
            eval_dv=scores,
            dev_dv_scores=scores,
            dv_target="continuous",
            config=config,
            merge_strategy="replace",
        )


@pytest.mark.parametrize("cdf_source", [None, "development", "optimisation"])
def test_saved_analysis_loader_reconstructs_split_without_models(tmp_path, cdf_source):
    rng = np.random.default_rng(4)
    n = 120
    labels = np.tile([0, 1], n // 2)
    probe = np.clip(0.2 + 0.6 * labels + rng.normal(0, 0.1, n), 0.001, 0.999)
    expert = np.clip(0.1 + 0.8 * labels + rng.normal(0, 0.1, n), 0.001, 0.999)
    value = np.where(labels == 1, expert - probe, probe - expert)
    dv = value + rng.normal(0, 0.05, n)
    groups = np.asarray(["a", "b", "c", "d"] * (n // 4))
    dev_probe = np.linspace(0.4, 0.6, 20)
    score_path = tmp_path / "scores.npz"
    np.savez_compressed(
        score_path,
        dev_probe=dev_probe,
        dev_dv=np.linspace(-0.4, 0.4, 20),
        test_probe=probe,
        test_expert=expert,
        test_labels=labels,
        test_value=value,
        test_dv=dv,
        test_groups=groups,
    )
    config = {
        "cell_name": "attention_attention",
        "expert_name": "strong",
        "seed": 42,
        "calib_fraction": 0.5,
        "pareto_split_proportion": 0.3,
        "baseline_model_name": "expert/model",
        "merge_strategy": "replace",
    }
    (tmp_path / "metadata.json").write_text(json.dumps({"config": config}))

    permutation = np.random.default_rng(42).permutation(n)
    eval_indices = permutation[n // 2 :]
    ltt = {
        "CTD": [{"alpha": 0.2, "tau": 0.1, "realized_budget": 0.15}],
        "Unc. calibrated": [{"alpha": 0.2, "tau": -0.1, "realized_budget": 0.18}],
    }
    results = {"probe_auc": roc_auc_score(labels[eval_indices], probe[eval_indices]), "ltt": ltt}
    if cdf_source is not None:
        results["uncertainty_cdf_source"] = cdf_source
    (tmp_path / "results.json").write_text(json.dumps(results))

    run = load_saved_run(score_path, require_ltt=True)

    np.testing.assert_array_equal(run["eval_ps"], probe[eval_indices])
    np.testing.assert_array_equal(run["eval_groups"], groups[eval_indices])
    assert run["cell"] == "attention_attention"
    assert run["ltt"] == ltt
    calibration_probe = probe[permutation[: n // 2]]
    expected_reference = calibration_probe
    if cdf_source == "development":
        expected_reference = dev_probe
    elif cdf_source == "optimisation":
        _, opt_idx = pareto_ht_opt_split(n // 2, 0.3, 42)
        expected_reference = calibration_probe[opt_idx]
    np.testing.assert_array_equal(run["unc"], probe_uncertainty(probe[eval_indices], reference=expected_reference))
    assert run["uncertainty_cdf_source"] == (cdf_source or "calibration")
