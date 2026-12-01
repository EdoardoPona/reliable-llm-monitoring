"""Compare the binary correctness target with the archived paper DV router."""

import argparse
import csv
import json
import logging
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from probe_ablation_analysis import METHOD_SPECIFIC_MERGE_STRATEGIES, evaluate_artifact

EXPERTS = {"strong": "Gemma-3-27B-IT", "weak": "Llama-3.2-1B-Instruct"}
OBJECTIVES = {"roc_auc_error": ("auc", "AUROC"), "accuracy_error": ("accuracy", "Accuracy")}
SEEDS = (42, 43, 44)


def evaluate_pair(reference: Path, binary: Path) -> list[dict]:
    """Verify inputs and reproduce the reference before scoring the new router."""
    with np.load(reference / "scores.npz") as old, np.load(binary / "scores.npz") as new:
        for key in old.files:
            if key not in ("dev_dv", "test_dv"):
                np.testing.assert_array_equal(new[key], old[key])
        probe_correct = (old["dev_probe"] >= 0.5) == old["dev_labels"]
        expert_correct = (old["dev_expert"] >= 0.5) == old["dev_labels"]
        np.testing.assert_array_equal(new["dev_binary_target"], ~probe_correct & expert_correct)

    comparisons = []
    with TemporaryDirectory(prefix="binary-dv-reference-") as directory:
        scratch = Path(directory)
        for name in ("scores.npz", "metadata.json"):
            shutil.copy2(reference / name, scratch / name)
        for objective in OBJECTIVES:
            name = f"results_{objective}_method_specific.json"
            archived = json.loads((reference / name).read_text())
            options = dict(
                opt_risk=objective,
                method_merge_strategies=METHOD_SPECIFIC_MERGE_STRATEGIES,
                results_filename=name,
                write_cell_figure=False,
            )
            reproduced = evaluate_artifact(scratch / "scores.npz", **options)
            for key in ("ltt", "topk", "probe_auc", "probe_accuracy", "expert_auc", "expert_accuracy"):
                if reproduced[key] != archived[key]:
                    raise ValueError(f"{reference}/{name}: {key} differs from the paper archive")

            result = evaluate_artifact(binary / "scores.npz", **options)
            if result["ltt"]["Unc. calibrated"] != archived["ltt"]["Unc. calibrated"]:
                raise ValueError(f"{binary}/{name}: calibrated uncertainty changed")
            for method in ("Unc. top-k", "Oracle top-k"):
                if result["topk"]["signals"][method] != archived["topk"]["signals"][method]:
                    raise ValueError(f"{binary}/{name}: {method} changed")
            comparisons.append(
                {
                    "expert": archived["expert"],
                    "seed": archived["seed"],
                    "objective": objective,
                    "original": archived,
                    "binary": result,
                }
            )
    return comparisons


def summarize(comparisons: list[dict], output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.3), layout="constrained", sharex=True)
    summary = []
    for row, (expert, expert_label) in enumerate(EXPERTS.items()):
        for col, (objective, (metric, metric_label)) in enumerate(OBJECTIVES.items()):
            ax = axes[row, col]
            runs = [run for run in comparisons if (run["expert"], run["objective"]) == (expert, objective)]
            assert [run["seed"] for run in runs] == list(SEEDS)
            scores, calls = {}, {}
            targets = [point["alpha"] for point in runs[0]["original"]["ltt"]["CTD"]]
            for key, label, color in (
                ("original", "Probability-gain DV", "#087780"),
                ("binary", "Binary expert improves", "#B74F26"),
            ):
                curves = [run[key]["ltt"]["CTD"] for run in runs]
                assert all([point["alpha"] for point in curve] == targets for curve in curves)
                scores[key] = 100 * np.array([[point[metric] for point in curve] for curve in curves])
                calls[key] = 100 * np.array([[point["realized_budget"] for point in curve] for curve in curves])
                avg, sd = scores[key].mean(axis=0), scores[key].std(axis=0)
                ax.plot(targets, avg, color=color, label=label)
                ax.fill_between(targets, avg - sd, avg + sd, color=color, alpha=0.14, linewidth=0)

            deltas = scores["binary"] - scores["original"]
            for i, target in enumerate(targets):
                summary.append(
                    {
                        "expert": expert_label,
                        "metric": metric_label,
                        "target_budget": target,
                        "dv_score_pct": float(scores["original"][:, i].mean()),
                        "binary_score_pct": float(scores["binary"][:, i].mean()),
                        "binary_minus_dv_points": float(deltas[:, i].mean()),
                        "paired_sd_points": float(deltas[:, i].std()),
                        "dv_calls_pct": float(calls["original"][:, i].mean()),
                        "binary_calls_pct": float(calls["binary"][:, i].mean()),
                    }
                )
            ax.axvline(0.35, color="0.55", linestyle=":", linewidth=0.9)
            ax.set_title(f"{expert_label} · {metric_label}", loc="left", fontsize=11)
            ax.set_ylabel(f"Held-out {metric_label} (%)")
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 1:
                ax.set_xlabel("Target expert-call budget")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    figure.savefig(output / "binary_dv_budget_sweep.png", dpi=180)
    plt.close(figure)
    with (output / "budget_sweep_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.getLogger("dv_cascade_comparison").setLevel(logging.WARNING)
    logging.getLogger("dv_ltt_cascade").setLevel(logging.WARNING)
    comparisons = []
    for expert in EXPERTS:
        for seed in SEEDS:
            suffix = Path(expert) / "attention_attention" / f"seed_{seed}"
            comparisons.extend(evaluate_pair(args.reference_root / suffix, args.output_dir / suffix))
            print(f"{expert} seed {seed}: verified reference and compared both objectives", flush=True)
    (args.output_dir / "paired_budget_curves.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    summarize(comparisons, args.output_dir)


if __name__ == "__main__":
    main()
