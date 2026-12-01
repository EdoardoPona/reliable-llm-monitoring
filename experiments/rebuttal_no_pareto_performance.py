"""Reproduce the 500-split accuracy validation and ablate Pareto filtering."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dv_ltt_cascade import cascade_metrics, make_threshold_grid, split_calib_eval, threshold_cascade
from ltt_coverage_validation import run_accuracy_trial

from reliable_monitoring.learn_then_test import RiskParetoLTTResult, fixed_sequence_testing
from reliable_monitoring.risks import AccuracyRisk, BudgetCostRisk, evaluate_threshold_risks

ARCHIVED_VALIDATION = Path("results/ltt_coverage_validation/20260723_221318/accuracy_guarantee_validation.json")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_reproduction(result, archived):
    expected = {key: value for key, value in archived.items() if key not in ("expert", "cell", "trial")}
    if result.keys() != expected.keys():
        raise ValueError(f"Replayed trial has different fields for seed {result['seed']}")
    for key, value in expected.items():
        if isinstance(value, float):
            np.testing.assert_allclose(result[key], value, rtol=0, atol=1e-12, err_msg=key)
        elif result[key] != value:
            raise ValueError(f"Archived trial differs at {key} for seed {result['seed']}")


def full_calibration_trial(arrays, seed, grid, target, delta, calib_fraction, merge):
    (cal,), (ev,) = split_calib_eval(np.arange(len(arrays["test_labels"])), calib_fraction=calib_fraction, seed=seed)
    if (len(cal), len(ev)) != (793, 793):
        raise ValueError("Unexpected calibration and evaluation sample sizes")
    taus = np.sort(grid)
    values = evaluate_threshold_risks(
        arrays["test_probe"][cal],
        arrays["test_expert"][cal],
        taus,
        risks=[AccuracyRisk, BudgetCostRisk],
        labels=arrays["test_labels"][cal],
        delegation_scores=arrays["test_dv"][cal],
        merge_strategy=merge,
    )
    selector = RiskParetoLTTResult(
        taus=taus,
        opt_risks=values["budget"],
        ht_guaranteed_risks=values["accuracy_error"],
        n_ht=len(cal),
        guaranteed_risk=AccuracyRisk,
    )
    pvalues = AccuracyRisk.compute_p_values(selector.ht_guaranteed_risks, selector.n_ht, 1 - target)
    certified = fixed_sequence_testing(pvalues, delta)
    chosen = selector.select_threshold(1 - target, delta)
    result = dict(
        seed=seed,
        target_accuracy=target,
        risk_alpha=1 - target,
        valid=chosen is not None,
        calibration_examples=len(cal),
        testing_examples=len(cal),
        selection_examples=len(cal),
        candidate_count=len(taus),
        certified_count=len(certified),
        first_threshold=float(taus[0]),
        first_calibration_accuracy=float(1 - selector.ht_guaranteed_risks[0]),
        first_pvalue=float(pvalues[0]),
        first_calibration_calls=float(selector.opt_risks[0]),
    )
    if chosen is not None:
        idx = int(np.flatnonzero(taus == chosen)[0])
        if idx not in certified or selector.opt_risks[idx] != np.min(selector.opt_risks[certified]):
            raise ValueError("Selected policy does not minimise calls over certified candidates")
        cascade = threshold_cascade(
            arrays["test_probe"][ev], arrays["test_expert"][ev], arrays["test_dv"][ev], chosen, merge
        )
        metrics = cascade_metrics(cascade, arrays["test_labels"][ev])
        result.update(
            tau=chosen,
            pvalue=float(pvalues[idx]),
            calibration_accuracy=float(1 - selector.ht_guaranteed_risks[idx]),
            calibration_calls=float(selector.opt_risks[idx]),
            realized_accuracy=float(metrics["accuracy"]),
            realized_auc=float(metrics["auc"]),
            realized_budget=float(cascade.used_baseline.mean()),
            violation=bool(metrics["accuracy"] < target),
        )
    elif certified:
        raise ValueError("Certified thresholds exist but no policy was returned")
    return result


def evaluate_expert(expert, archived, args):
    config = archived["config"]
    shared, coverage = config["shared"], config["coverage"]
    source = Path(config["artifact_root"]) / expert / "attention_attention" / f"seed_{coverage['artifact_seed']}"
    with np.load(source / "scores.npz") as saved:
        arrays = dict(saved)
    grid = make_threshold_grid(arrays["dev_dv"], shared["tau_steps"])
    trials = [row for row in archived["trials"] if row["expert"] == expert and row["cell"] == "attention_attention"]
    if len(trials) != coverage["n_trials"] or len(trials) != 500:
        raise ValueError("The archive does not contain the original 500 trials")
    expected_seeds = list(range(coverage["base_seed"], coverage["base_seed"] + len(trials)))
    if [row["seed"] for row in trials] != expected_seeds:
        raise ValueError("Archived repeated-split seeds differ")
    target, delta = coverage["target_performance"][expert], archived["delta"]
    output = args.output_dir / expert
    output.mkdir(parents=True, exist_ok=True)
    result_rows = []
    for trial in trials:
        replay = run_accuracy_trial(
            arrays["test_probe"],
            arrays["test_expert"],
            arrays["test_labels"],
            arrays["test_dv"],
            target_accuracy=target,
            delta=delta,
            dv_tau_grid=grid,
            seed=trial["seed"],
            calib_fraction=shared["calib_fraction"],
            pareto_split_proportion=shared["pareto_split_proportion"],
            merge_strategy=shared["merge_strategy"],
        )
        check_reproduction(replay, trial)
        full = full_calibration_trial(
            arrays, trial["seed"], grid, target, delta, shared["calib_fraction"], shared["merge_strategy"]
        )
        result_rows.extend(
            [
                dict(
                    expert=expert,
                    procedure="Pareto",
                    trial=trial["trial"],
                    testing_examples=556,
                    selection_examples=237,
                    calibration_examples=793,
                    **replay,
                ),
                dict(expert=expert, procedure="No Pareto", trial=trial["trial"], **full),
            ]
        )
        if (trial["trial"] + 1) % 50 == 0:
            print(f"{expert}: reproduced and evaluated {trial['trial'] + 1}/500 paired splits", flush=True)
    (output / "trials.json").write_text(json.dumps(result_rows, indent=2) + "\n")
    np.savez_compressed(output / "threshold_grid.npz", thresholds=grid)
    provenance = {
        "source": str(source.resolve()),
        "source_scores_sha256": sha256(source / "scores.npz"),
        "archived_validation": str(args.archive.resolve()),
        "archived_validation_sha256": sha256(args.archive),
        "archive_config": config,
        "expert": expert,
        "cell": "attention_attention",
        "trained_seed": coverage["artifact_seed"],
        "split_seeds": expected_seeds,
        "target_accuracy": target,
        "delta": delta,
        "threshold_source": "Original 1,380 development DV scores",
        "no_pareto_order": "Threshold ascending, from more delegation to less; fixed before calibration",
        "selection": "Lowest full-calibration call rate among fixed-sequence-certified thresholds",
        "code_sha256": {
            str(path): sha256(path)
            for path in [
                Path(__file__),
                Path("experiments/ltt_coverage_validation.py"),
                Path("reliable_monitoring/learn_then_test.py"),
                Path("reliable_monitoring/risks.py"),
                Path("reliable_monitoring/bounds.py"),
            ]
        },
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return result_rows


def summarize(data):
    rows = []
    for (expert, procedure), part in data.groupby(["expert", "procedure"]):
        selected = part[part.valid]
        violated = selected.violation.fillna(False).astype(bool)
        rows.append(
            dict(
                expert=expert,
                procedure=procedure,
                target_accuracy=part.target_accuracy.iloc[0],
                trials=len(part),
                selected=len(selected),
                abstention_rate=100 * (1 - part.valid.mean()),
                unconditional_violation_rate=100 * violated.sum() / len(part),
                conditional_violation_rate=100 * violated.mean() if len(selected) else np.nan,
                mean_accuracy=100 * selected.realized_accuracy.mean(),
                accuracy_sd=100 * selected.realized_accuracy.std(ddof=0),
                mean_calls=100 * selected.realized_budget.mean(),
                calls_sd=100 * selected.realized_budget.std(ddof=0),
            )
        )
    return pd.DataFrame(rows)


def plot(data, summary, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    colors = {"Pareto": "#a55b00", "No Pareto": "#1768AC"}
    for ax, (expert, title) in zip(
        axes, [("strong", "Gemma · 80% accuracy target"), ("weak", "Llama · 78% accuracy target")], strict=True
    ):
        part = summary[summary.expert == expert].set_index("procedure").loc[["Pareto", "No Pareto"]]
        heights = part.abstention_rate.to_numpy()
        ax.bar(["Pareto", "No Pareto"], heights, color=list(colors.values()), width=0.52)
        for i, height in enumerate(heights):
            ax.text(i, height + 1.5, f"{height:.1f}%", ha="center", va="bottom")
        ax.set_ylim(0, 110)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_ylabel("Trials returning no policy (%)")
        ax.set_title(title, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    figure.savefig(output / "abstention_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVED_VALIDATION)
    parser.add_argument("--output-dir", type=Path, default=Path("results/rebuttal/no_pareto_performance"))
    args = parser.parse_args()
    logging.getLogger("dv_ltt_cascade").setLevel(logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive = json.loads(args.archive.read_text())
    rows = []
    for expert in ("strong", "weak"):
        rows.extend(evaluate_expert(expert, archive, args))
    data = pd.DataFrame(rows)
    data.to_csv(args.output_dir / "trials.csv", index=False)
    summary = summarize(data)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    paired = []
    for expert, part in data.groupby("expert"):
        wide = part.pivot(index="seed", columns="procedure", values="valid")
        paired.append(
            dict(
                expert=expert,
                both_returned=int((wide.Pareto & wide["No Pareto"]).sum()),
                only_pareto=int((wide.Pareto & ~wide["No Pareto"]).sum()),
                only_no_pareto=int((~wide.Pareto & wide["No Pareto"]).sum()),
                neither_returned=int((~wide.Pareto & ~wide["No Pareto"]).sum()),
            )
        )
    pd.DataFrame(paired).to_csv(args.output_dir / "paired_availability.csv", index=False)
    plot(data, summary, args.output_dir)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
