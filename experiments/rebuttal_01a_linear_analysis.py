"""Evaluate the linear-safety 01A comparison using the archived 01A evaluator."""

import argparse
import csv
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from probe_ablation_analysis import evaluate_artifact

EXPERTS = {"strong": "Gemma-3-27B-IT", "weak": "Llama-3.2-1B-Instruct"}
OBJECTIVES = {"roc_auc_error": ("auc", "AUROC"), "accuracy_error": ("accuracy", "Accuracy")}
SEEDS = (42, 43, 44)
CELLS = ("mean_attention", "mean_ridge")


def evaluate_seed(root, reference, seed):
    results, headroom = [], []
    expected_rows = None
    score_sets = {"attention": {}, "linear": {}}
    for expert in EXPERTS:
        original = reference / expert / "attention_attention" / f"seed_{seed}"
        rows = json.loads((original / "rows.json").read_text())
        if expected_rows is not None and rows != expected_rows:
            raise ValueError(f"01A expert manifests differ for seed {seed}")
        expected_rows = rows
        with np.load(original / "scores.npz") as archive:
            score_sets["attention"][expert] = dict(archive)
            for cell in CELLS:
                destination = root / expert / cell / f"seed_{seed}"
                if json.loads((destination / "rows.json").read_text()) != rows:
                    raise ValueError(f"{destination}: splits differ from 01A")
                with np.load(destination / "scores.npz") as new:
                    for key in ("dev_labels", "test_labels", "test_groups", "dev_expert", "test_expert"):
                        np.testing.assert_array_equal(new[key], archive[key])
                    if cell == CELLS[0]:
                        score_sets["linear"][expert] = dict(new)
                    else:
                        for key in ("dev_probe", "test_probe", "dev_value", "test_value"):
                            np.testing.assert_array_equal(new[key], score_sets["linear"][expert][key])

        for objective in OBJECTIVES:
            filename = f"results_{objective}_replace.json"
            trials = {
                cell: evaluate_artifact(
                    root / expert / cell / f"seed_{seed}" / "scores.npz",
                    opt_risk=objective,
                    merge_strategy="replace",
                    results_filename=filename,
                    write_cell_figure=False,
                )
                for cell in CELLS
            }
            first, second = trials.values()
            if first["ltt"]["Unc. calibrated"] != second["ltt"]["Unc. calibrated"]:
                raise ValueError(f"{expert}/{seed}/{objective}: calibrated uncertainty differs by DV architecture")
            for method in ("Unc. top-k", "Oracle top-k"):
                if first["topk"]["signals"][method] != second["topk"]["signals"][method]:
                    raise ValueError(f"{expert}/{seed}/{objective}: {method} differs by DV architecture")
            results.append((expert, objective, trials))

    evaluation = expected_rows["evaluation"]
    for architecture, scores in score_sets.items():
        strong, weak = scores["strong"], scores["weak"]
        for key in ("dev_probe", "test_probe", "test_labels"):
            np.testing.assert_array_equal(strong[key], weak[key])
        y = strong["test_labels"][evaluation]
        probe_correct = (strong["test_probe"][evaluation] >= 0.5) == y
        correct = {expert: (arrays["test_expert"][evaluation] >= 0.5) == y for expert, arrays in scores.items()}
        for expert, good in correct.items():
            peer = correct["weak" if expert == "strong" else "strong"]
            fixes = ~probe_correct & good
            headroom.append(
                {
                    "safety_architecture": architecture,
                    "expert": EXPERTS[expert],
                    "seed": seed,
                    "n_eval": len(y),
                    "probe_accuracy_pct": 100 * probe_correct.mean(),
                    "expert_accuracy_pct": 100 * good.mean(),
                    "fixed": int(fixes.sum()),
                    "broken": int((probe_correct & ~good).sum()),
                    "fixed_only_by_this_expert": int((fixes & ~peer).sum()),
                }
            )
    return results, headroom


def curves(runs, cell, metric, method, regime, n_eval):
    selected = [run[cell] for run in runs]
    if regime == "LTT":
        points = [result["ltt"][method] for result in selected]
        budgets = [point["alpha"] for point in points[0]]
        assert all([point["alpha"] for point in series] == budgets for series in points)
        scores = [[point[metric] for point in series] for series in points]
        calls = [[point["realized_budget"] for point in series] for series in points]
    else:
        budgets = selected[0]["topk"]["budget_fractions"]
        assert all(result["topk"]["budget_fractions"] == budgets for result in selected)
        scores = [result["topk"]["signals"][method][metric] for result in selected]
        batch_size = selected[0]["batch_size"]
        full, last = divmod(n_eval, batch_size)
        quota = [round(budget * batch_size) for budget in budgets]
        calls = [[(full * k + min(k, last)) / n_eval for k in quota]] * len(runs)
    return np.array(budgets), 100 * np.array(scores), 100 * np.array(calls)


def summarize(results, root, n_eval):
    methods = (
        ("Calibrated uncertainty", "mean_attention", "Unc. calibrated", "Unc. top-k", "#667085"),
        ("Attention DV", "mean_attention", "CTD", "DV top-k", "#087780"),
        ("Linear DV", "mean_ridge", "CTD", "DV top-k", "#B74F26"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.3), layout="constrained", sharex=True)
    summaries = []
    for row, (expert, label) in enumerate(EXPERTS.items()):
        for column, (objective, (metric, measure)) in enumerate(OBJECTIVES.items()):
            ax = axes[row, column]
            runs = [values for e, obj, values in results if (e, obj) == (expert, objective)]
            assert [run[CELLS[0]]["seed"] for run in runs] == list(SEEDS)
            probe = 100 * np.array([run[CELLS[0]][f"probe_{metric}"] for run in runs])
            for regime in ("LTT", "Top-k"):
                uncertainty = "Unc. calibrated" if regime == "LTT" else "Unc. top-k"
                _, base, _ = curves(runs, "mean_attention", metric, uncertainty, regime, n_eval)
                for name, cell, ltt_method, topk_method, color in methods:
                    method = ltt_method if regime == "LTT" else topk_method
                    x, values, calls = curves(runs, cell, metric, method, regime, n_eval)
                    avg, sd = values.mean(axis=0), values.std(axis=0)
                    delta = values - base
                    if regime == "LTT":
                        ax.plot(x, avg, label=name, color=color)
                        ax.fill_between(x, avg - sd, avg + sd, color=color, alpha=0.10, linewidth=0)
                    for i, budget in enumerate(x):
                        summaries.append(
                            {
                                "expert": label,
                                "metric": measure,
                                "regime": regime,
                                "method": "Uncertainty top-k" if method == "Unc. top-k" else name,
                                "budget_fraction": budget,
                                "score_pct": avg[i],
                                "score_sd_points": sd[i],
                                "gain_over_linear_probe_points": avg[i] - probe.mean(),
                                "delta_vs_uncertainty_points": delta[:, i].mean(),
                                "paired_sd_points": delta[:, i].std(),
                                "realized_calls_pct": calls[:, i].mean(),
                            }
                        )
            ax.axhline(probe.mean(), color="0.30", linestyle="--", linewidth=0.9, label="Linear safety probe alone")
            ax.axvline(0.35, color="0.55", linestyle=":", linewidth=0.9)
            ax.set_title(f"{label} · {measure}", loc="left", fontsize=11)
            ax.set_ylabel(f"Held-out {measure} (%)")
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
            if row == 1:
                ax.set_xlabel("Target expert-call budget")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    figure.savefig(root / "linear_safety_budget_sweep.png", dpi=180)
    plt.close(figure)
    return summaries


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.getLogger("dv_cascade_comparison").setLevel(logging.WARNING)
    logging.getLogger("dv_ltt_cascade").setLevel(logging.WARNING)
    results, headroom = [], []
    for seed in SEEDS:
        trials, counts = evaluate_seed(args.output_dir, args.reference_root, seed)
        results.extend(trials)
        headroom.extend(counts)
        print(f"Seed {seed}: verified splits, shared probe and comparators", flush=True)
    counts = {row["n_eval"] for row in headroom}
    if len(counts) != 1:
        raise ValueError("Evaluation size varies across seeds")
    (n_eval,) = counts
    write_csv(args.output_dir / "expert_headroom_by_seed.csv", headroom)
    write_csv(args.output_dir / "budget_sweep_summary.csv", summarize(results, args.output_dir, n_eval))


if __name__ == "__main__":
    main()
