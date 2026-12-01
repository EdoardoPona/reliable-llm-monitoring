"""Compare Pareto budget calibration with full-calibration testing and selection."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dv_cascade_comparison import run_ltt_calibration
from dv_ltt_cascade import (
    cascade_metrics,
    make_threshold_grid,
    pareto_ht_opt_split,
    split_calib_eval,
    threshold_cascade,
)
from scipy.stats import binom

from reliable_monitoring.cascade import probe_uncertainty
from reliable_monitoring.learn_then_test import RiskParetoLTTResult, build_risk_pareto_ltt, fixed_sequence_testing
from reliable_monitoring.risks import RISK_RGISTRY, BudgetCostRisk, evaluate_threshold_risks

OBJECTIVES = {"accuracy_error": "accuracy", "roc_auc_error": "auc"}
SEEDS = (42, 43, 44)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_cell(source, manifest_cell, seed):
    with np.load(source / "scores.npz") as saved:
        arrays = dict(saved)
    with np.load(manifest_cell / "scores.npz") as reference:
        for key in ("dev_labels", "dev_expert", "test_labels", "test_expert", "test_groups"):
            np.testing.assert_array_equal(arrays[key], reference[key])
    config = SimpleNamespace(**json.loads((source / "metadata.json").read_text())["config"])
    config.guaranteed_risk = "budget"
    config.merge_strategy = "replace"
    config.pareto_testing = True
    rows = json.loads((manifest_cell / "rows.json").read_text())
    (cal,), (ev,) = split_calib_eval(
        np.arange(len(arrays["test_labels"])), calib_fraction=config.calib_fraction, seed=seed
    )
    testing, opt = pareto_ht_opt_split(len(cal), config.pareto_split_proportion, seed)
    for key, value in (
        ("calibration", cal),
        ("evaluation", ev),
        ("hypothesis_testing", cal[testing]),
        ("optimisation", cal[opt]),
    ):
        np.testing.assert_array_equal(value, rows[key])
    if (len(cal), len(ev), len(testing), len(opt)) != (793, 793, 556, 237):
        raise ValueError("Unexpected original calibration/evaluation allocation")
    if arrays["dev_probe"].shape != arrays["dev_dv"].shape:
        raise ValueError("Reference scores must cover matching development examples")
    return arrays, config, rows, cal, ev, testing, opt


def full_calibration_selector(probe, expert, labels, signal, grid, objective):
    taus = np.sort(grid)[::-1]
    values = evaluate_threshold_risks(
        probe,
        expert,
        taus,
        risks=[BudgetCostRisk, objective],
        labels=labels,
        delegation_scores=signal,
        merge_strategy="replace",
    )
    if not np.isfinite(values.get_empirical_risks_array()).all():
        raise ValueError("Nonfinite calibration risk")
    if np.any(np.diff(values["budget"]) < -1e-12):
        raise ValueError("Budget risk is not monotone in the testing order")
    return RiskParetoLTTResult(
        taus=taus,
        opt_risks=values[objective.name],
        ht_guaranteed_risks=values["budget"],
        n_ht=len(labels),
        guaranteed_risk=BudgetCostRisk,
    )


def select_and_audit(selector, alpha, delta):
    pvalues = selector.guaranteed_risk.compute_p_values(selector.ht_guaranteed_risks, selector.n_ht, alpha)
    count = np.ceil(selector.n_ht * selector.ht_guaranteed_risks).astype(int)
    np.testing.assert_allclose(pvalues, binom.cdf(count, selector.n_ht, alpha), atol=1e-14)
    accepted = fixed_sequence_testing(pvalues, delta)
    tau = selector.select_threshold(alpha, delta)
    if not accepted:
        if tau is not None:
            raise ValueError("Selected an uncertified threshold")
        return None, accepted, pvalues
    best = accepted[int(np.argmin(selector.opt_risks[accepted]))]
    if tau != float(selector.taus[best]) or pvalues[best] >= delta:
        raise ValueError("Selection did not minimise risk among certified thresholds")
    return best, accepted, pvalues


def evaluate_cell(source, manifest_cell, destination, expert, seed):
    arrays, config, rows, cal, ev, testing, opt = prepare_cell(source, manifest_cell, seed)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    config.seed = seed
    signals = {
        "CTD": (arrays["test_dv"], make_threshold_grid(arrays["dev_dv"], config.tau_steps)),
        "Uncertainty": (
            probe_uncertainty(arrays["test_probe"], reference=arrays["dev_probe"]),
            make_threshold_grid(probe_uncertainty(arrays["dev_probe"]), config.tau_steps),
        ),
    }
    delta = 1 - config.guarantee_probability
    budgets = np.linspace(0.05, 1, config.n_alpha_steps)
    output = []
    diagnostics = {}
    for risk_name, metric in OBJECTIVES.items():
        config.opt_risk = risk_name
        objective = RISK_RGISTRY[risk_name]
        control, _ = run_ltt_calibration(
            arrays["test_probe"][cal],
            arrays["test_expert"][cal],
            arrays["test_labels"][cal],
            arrays["test_dv"][cal],
            arrays["test_probe"][ev],
            arrays["test_expert"][ev],
            arrays["test_labels"][ev],
            arrays["test_dv"][ev],
            arrays["dev_dv"],
            "continuous",
            config,
            "replace",
            dev_probe_scores=arrays["dev_probe"],
        )
        archived = json.loads((source / f"results_{risk_name}_replace.json").read_text())
        for method, (signal, grid) in signals.items():
            pareto = build_risk_pareto_ltt(
                ht_probe_scores=arrays["test_probe"][cal[testing]],
                ht_baseline_scores=arrays["test_expert"][cal[testing]],
                ht_labels=arrays["test_labels"][cal[testing]],
                ht_delegation_scores=signal[cal[testing]],
                opt_probe_scores=arrays["test_probe"][cal[opt]],
                opt_baseline_scores=arrays["test_expert"][cal[opt]],
                opt_labels=arrays["test_labels"][cal[opt]],
                opt_delegation_scores=signal[cal[opt]],
                tau_grid=grid,
                guaranteed_risk=BudgetCostRisk,
                opt_risk=objective,
                merge_strategy="replace",
            )
            full = full_calibration_selector(
                arrays["test_probe"][cal],
                arrays["test_expert"][cal],
                arrays["test_labels"][cal],
                signal[cal],
                grid,
                objective,
            )
            if len(full.taus) != config.tau_steps:
                raise ValueError("Full-calibration arm lost candidate thresholds")
            original_method = "CTD" if method == "CTD" else "Unc. calibrated"
            control_rows = {r["alpha"]: r for r in control[original_method]}
            for procedure, selector in (("Pareto", pareto), ("Full calibration", full)):
                key = f"{risk_name}_{method}_{procedure}".replace(" ", "_")
                diagnostics[key + "_thresholds"] = selector.taus
                diagnostics[key + "_selection_risks"] = selector.opt_risks
                diagnostics[key + "_budget_risks"] = selector.ht_guaranteed_risks
                for alpha in budgets:
                    idx, accepted, pvalues = select_and_audit(selector, alpha, delta)
                    base = dict(
                        expert=expert,
                        seed=seed,
                        objective=metric,
                        method=method,
                        procedure=procedure,
                        budget=float(alpha),
                        test_examples=selector.n_ht,
                        candidates=len(selector.taus),
                        certified_candidates=len(accepted),
                        returned=idx is not None,
                        tau=None,
                        pvalue=None,
                        selection_score=None,
                        calibration_calls=None,
                        accuracy=None,
                        auc=None,
                        evaluation_calls=None,
                        evaluation_fixes=None,
                        evaluation_breaks=None,
                    )
                    if idx is not None:
                        tau = float(selector.taus[idx])
                        result = threshold_cascade(
                            arrays["test_probe"][ev],
                            arrays["test_expert"][ev],
                            signal[ev],
                            tau,
                            "replace",
                        )
                        labels = arrays["test_labels"][ev]
                        probe_ok = (arrays["test_probe"][ev] >= 0.5) == labels
                        expert_ok = (arrays["test_expert"][ev] >= 0.5) == labels
                        scores = cascade_metrics(result, labels)
                        base.update(
                            tau=tau,
                            pvalue=float(pvalues[idx]),
                            selection_score=float(1 - selector.opt_risks[idx]),
                            calibration_calls=float(np.mean(signal[cal] > tau)),
                            accuracy=float(scores["accuracy"]),
                            auc=float(scores["auc"]),
                            evaluation_calls=float(result.used_baseline.mean()),
                            evaluation_fixes=int(np.sum(result.used_baseline & ~probe_ok & expert_ok)),
                            evaluation_breaks=int(np.sum(result.used_baseline & probe_ok & ~expert_ok)),
                        )
                        if procedure == "Pareto":
                            expected = control_rows[float(alpha)]
                            np.testing.assert_allclose(
                                [tau, base["accuracy"], base["auc"], base["evaluation_calls"]],
                                [expected["tau"], expected["accuracy"], expected["auc"], expected["realized_budget"]],
                            )
                    elif procedure == "Pareto" and float(alpha) in control_rows:
                        raise ValueError("Paired Pareto comparator has different certification availability")
                    output.append(base)
            for row in archived["ltt"][original_method]:
                output.append(
                    dict(
                        expert=expert,
                        seed=seed,
                        objective=metric,
                        method=method,
                        procedure="Archived paper",
                        budget=row["alpha"],
                        test_examples=556,
                        returned=True,
                        tau=row["tau"],
                        accuracy=row["accuracy"],
                        auc=row["auc"],
                        evaluation_calls=row["realized_budget"],
                    )
                )
    np.savez_compressed(destination / "threshold_diagnostics.npz", **diagnostics)
    provenance = {
        "comparison": "New no-Pareto comparison with independent development references",
        "source": str(source.resolve()),
        "source_scores_sha256": digest(source / "scores.npz"),
        "source_metadata_sha256": digest(source / "metadata.json"),
        "row_manifest_source": str((manifest_cell / "rows.json").resolve()),
        "rows_sha256": digest(manifest_cell / "rows.json"),
        "config": vars(config),
        "reference": "Same 1,380 development examples define both grids and the uncertainty CDF",
        "selection": "Minimise error risk, equivalently maximise accuracy or AUROC, over certified thresholds",
        "code_sha256": {
            str(p): digest(p)
            for p in (
                Path(__file__),
                Path("reliable_monitoring/learn_then_test.py"),
                Path("reliable_monitoring/risks.py"),
                Path("reliable_monitoring/bounds.py"),
                Path("experiments/dv_ltt_cascade.py"),
            )
        },
    }
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (destination / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"{expert} seed {seed}: audited full-calibration selection and matched Pareto control", flush=True)
    return output


def summarize(data, output):
    rows = []
    for (expert, objective, method, budget), group in data.groupby(["expert", "objective", "method", "budget"]):
        for procedure, part in group.groupby("procedure"):
            successful = part[part.returned]
            score = successful[objective].to_numpy() * 100
            calls = successful.evaluation_calls.to_numpy() * 100
            rows.append(
                dict(
                    expert=expert,
                    objective=objective,
                    method=method,
                    budget=budget,
                    procedure=procedure,
                    returned_seeds=len(successful),
                    mean_score=np.mean(score) if len(score) else np.nan,
                    score_sd=np.std(score) if len(score) else np.nan,
                    mean_calls=np.mean(calls) if len(calls) else np.nan,
                    calls_sd=np.std(calls) if len(calls) else np.nan,
                )
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "budget_sweep_summary.csv", index=False)
    for variable, column, filename in (
        ("score", "mean_score", "no_pareto_budget_sweep.png"),
        ("calls", "mean_calls", "no_pareto_call_rates.png"),
    ):
        figure, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
        for i, (expert, title) in enumerate((("strong", "Gemma"), ("weak", "Llama"))):
            for j, (objective, label) in enumerate((("accuracy", "Accuracy"), ("auc", "AUROC"))):
                ax = axes[i, j]
                panel = summary[(summary.expert == expert) & (summary.objective == objective)]
                for method, color in (("CTD", "#005a8c"), ("Uncertainty", "#a55b00")):
                    for procedure, style in (("Full calibration", "-"), ("Pareto", "--")):
                        series = panel[(panel.method == method) & (panel.procedure == procedure)].sort_values("budget")
                        x, mean = series.budget.to_numpy(), series[column].to_numpy()
                        sd = series[variable + "_sd"].to_numpy()
                        ax.plot(x, mean, color=color, linestyle=style, label=f"{method}, {procedure.lower()}")
                        ax.fill_between(
                            x, np.clip(mean - sd, 0, 100), np.clip(mean + sd, 0, 100), color=color, alpha=0.07
                        )
                ax.set_title(f"{title} · {label}", loc="left")
                ax.set_ylabel(f"{label} (0–100)" if variable == "score" else "Realised expert calls (%)")
                ax.set_xticks([0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 1], ["5%", "20%", "35%", "50%", "65%", "80%", "100%"])
                ax.axvline(0.35, color=".6", linestyle=":", linewidth=0.8)
                ax.grid(axis="y", alpha=0.2)
                ax.spines[["top", "right"]].set_visible(False)
                if variable == "calls":
                    ax.set_ylim(0, 100)
                if i == 1:
                    ax.set_xlabel("Target expert-call budget")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
        figure.savefig(output / filename, dpi=170, bbox_inches="tight")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=Path("results/probe_ablation/cuda_run"))
    parser.add_argument("--manifest-root", type=Path, default=Path("results/rebuttal/01a"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rebuttal/no_pareto"))
    args = parser.parse_args()
    logging.getLogger("dv_cascade_comparison").setLevel(logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for expert in ("strong", "weak"):
        for seed in SEEDS:
            suffix = Path(expert) / "attention_attention" / f"seed_{seed}"
            rows.extend(
                evaluate_cell(
                    args.reference_root / suffix, args.manifest_root / suffix, args.output_dir / suffix, expert, seed
                )
            )
    data = pd.DataFrame(rows)
    data.to_csv(args.output_dir / "budget_sweep_by_seed.csv", index=False)
    summarize(data, args.output_dir)


if __name__ == "__main__":
    main()
