"""Evaluate FNR-controlled CTD and uncertainty routing from the paper's saved scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import subprocess
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from dv_cascade_comparison import run_ltt_calibration
from dv_ltt_cascade import pareto_ht_opt_split, split_calib_eval, threshold_cascade
from matplotlib.ticker import MaxNLocator, PercentFormatter

from reliable_monitoring.bounds import exact_binomial
from reliable_monitoring.cascade import probe_uncertainty
from reliable_monitoring.risks import FalseNegativeRisk, RiskEvaluationContext

SEEDS = (42, 43, 44)
EXPERTS = ("strong", "weak")
TARGETS = (0.4, 0.3, 0.2, 0.1)
METHODS = ("CTD", "Unc. calibrated")
METRICS = ("fnr", "recall", "fpr", "expert_call_rate", "accuracy")


def prediction_metrics(scores: np.ndarray, labels: np.ndarray, call_rate: float) -> dict:
    unsafe = labels == 1
    safe = labels == 0
    predicted_unsafe = scores >= 0.5
    fn = int(np.count_nonzero(unsafe & ~predicted_unsafe))
    fp = int(np.count_nonzero(safe & predicted_unsafe))
    fnr = fn / int(unsafe.sum())
    return {
        "unsafe_count": int(unsafe.sum()),
        "safe_count": int(safe.sum()),
        "false_negatives": fn,
        "false_positives": fp,
        "fnr": fnr,
        "recall": 1.0 - fnr,
        "fpr": fp / int(safe.sum()),
        "expert_call_rate": call_rate,
        "accuracy": float((predicted_unsafe == labels).mean()),
    }


def evaluate_run(artifact: Path, expert: str, seed: int) -> tuple[dict, list[dict], list[dict]]:
    assert FalseNegativeRisk.p_value_bound_fn is exact_binomial
    metadata = json.loads((artifact.parent / "metadata.json").read_text())
    config = SimpleNamespace(
        **{
            **metadata["config"],
            "guaranteed_risk": "false_negative_rate",
            "opt_risk": "budget",
            "guarantee_alphas": list(TARGETS),
            "merge_strategy": "replace",
        }
    )
    with np.load(artifact) as saved:
        arrays = {key: saved[key] for key in saved.files}
    assert len(arrays["dev_probe"]) == len(arrays["dev_dv"]) == 1380
    assert len(arrays["test_probe"]) == 1586
    assert config.seed == seed and config.cell_name == "attention_attention"
    assert config.calib_fraction == 0.5 and config.pareto_split_proportion == 0.3
    assert config.guarantee_probability == 0.9 and config.tau_steps == 100

    calibration, evaluation = split_calib_eval(
        arrays["test_probe"],
        arrays["test_expert"],
        arrays["test_labels"],
        arrays["test_dv"],
        calib_fraction=config.calib_fraction,
        seed=seed,
    )
    calib_probe, calib_expert, calib_labels, calib_dv = calibration
    eval_probe, eval_expert, eval_labels, eval_dv = evaluation
    assert all(value is not None for value in (*calibration, *evaluation))
    assert calib_probe is not None and calib_expert is not None
    assert calib_labels is not None and calib_dv is not None
    assert eval_probe is not None and eval_expert is not None
    assert eval_labels is not None and eval_dv is not None
    testing, optimisation = pareto_ht_opt_split(len(calib_labels), config.pareto_split_proportion, seed)
    assert len(testing) == 556 and len(optimisation) == 237

    ltt, _ = run_ltt_calibration(
        calib_probe,
        calib_expert,
        calib_labels,
        calib_dv,
        eval_probe,
        eval_expert,
        eval_labels,
        eval_dv,
        arrays["dev_dv"],
        "continuous",
        config,
        "replace",
        dev_probe_scores=arrays["dev_probe"],
    )
    signals = {
        "CTD": eval_dv,
        "Unc. calibrated": probe_uncertainty(eval_probe, reference=arrays["dev_probe"]),
    }
    testing_signals = {
        "CTD": calib_dv[testing],
        "Unc. calibrated": probe_uncertainty(calib_probe[testing], reference=arrays["dev_probe"]),
    }
    by_seed = []
    for method in METHODS:
        certified = {point["alpha"]: point for point in ltt.get(method, [])}
        for alpha in TARGETS:
            row: dict = {"expert": expert, "seed": seed, "method": method, "target_fnr": alpha}
            point = certified.get(alpha)
            row["certified"] = point is not None
            if point is not None:
                cascade = threshold_cascade(eval_probe, eval_expert, signals[method], point["tau"], "replace")
                row.update(point)
                row.update(prediction_metrics(cascade.final_scores, eval_labels, float(cascade.used_baseline.mean())))
                assert np.isclose(row["fnr"], point["realized_guaranteed_risk"])
                assert np.isclose(row["expert_call_rate"], point["realized_budget"])
                assert point["calibration_sample_size"] == int((calib_labels[testing] == 1).sum())
                testing_prediction = threshold_cascade(
                    calib_probe[testing], calib_expert[testing], testing_signals[method], point["tau"], "replace"
                )
                row["testing_fnr"] = FalseNegativeRisk.empirical_computation(
                    RiskEvaluationContext(testing_prediction, labels=calib_labels[testing])
                )
                row["testing_false_negatives"] = int(
                    np.count_nonzero((calib_labels[testing] == 1) & (testing_prediction.final_scores < 0.5))
                )
                row["testing_p_value"] = float(
                    FalseNegativeRisk.compute_p_values(row["testing_fnr"], point["calibration_sample_size"], alpha)[0]
                )
                assert row["testing_p_value"] < 1.0 - config.guarantee_probability
                row["heldout_fnr_exceeds_target"] = row["fnr"] > alpha
            by_seed.append(row)
    baselines = [
        {"expert": expert, "seed": seed, "method": label, **prediction_metrics(scores, eval_labels, rate)}
        for label, scores, rate in (("Probe only", eval_probe, 0.0), ("Expert only", eval_expert, 1.0))
    ]
    details = {
        "expert": expert,
        "seed": seed,
        "source_artifact": str(artifact.resolve()),
        "source_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "configuration": vars(config),
        "development_count": len(arrays["dev_probe"]),
        "calibration_count": len(calib_labels),
        "optimisation_count": len(optimisation),
        "testing_count": len(testing),
        "testing_unsafe_count": int((calib_labels[testing] == 1).sum()),
        "evaluation_count": len(eval_labels),
        "evaluation_unsafe_count": int((eval_labels == 1).sum()),
        "threshold_grid_source": "development",
        "uncertainty_cdf_source": "development",
        "risk_bound": exact_binomial.__name__,
        "ltt": ltt,
    }
    return details, by_seed, baselines


def summarise(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    summaries, paired = [], []
    for expert in EXPERTS:
        for alpha in TARGETS:
            methods = {}
            for method in METHODS:
                selected = [r for r in rows if (r["expert"], r["method"], r["target_fnr"]) == (expert, method, alpha)]
                valid = [r for r in selected if r["certified"]]
                methods[method] = {r["seed"]: r for r in valid}
                summary = {
                    "expert": expert,
                    "method": method,
                    "target_fnr": alpha,
                    "n_certified": len(valid),
                    "n_seeds": len(selected),
                }
                for metric in METRICS:
                    values = [r[metric] for r in valid]
                    summary[f"{metric}_mean"] = float(np.mean(values)) if values else None
                    summary[f"{metric}_sd"] = float(np.std(values)) if values else None
                summaries.append(summary)
            common = sorted(methods[METHODS[0]].keys() & methods[METHODS[1]].keys())
            pair = {"expert": expert, "target_fnr": alpha, "n_paired": len(common), "seeds": common}
            for metric in METRICS:
                deltas = [methods[METHODS[0]][seed][metric] - methods[METHODS[1]][seed][metric] for seed in common]
                pair[f"{metric}_delta_mean"] = float(np.mean(deltas)) if deltas else None
                pair[f"{metric}_delta_sd"] = float(np.std(deltas)) if deltas else None
            paired.append(pair)
    return summaries, paired


def write_csv(destination: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with destination.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(summary: list[dict], output_dir: Path, bound_label: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    colors = {"CTD": "#087780", "Unc. calibrated": "#B74F26"}
    for row, (expert, name) in enumerate((("strong", "Gemma"), ("weak", "Llama"))):
        for column, (metric, title) in enumerate(
            (("recall", "Held-out recall"), ("expert_call_rate", "Expert calls"), ("fpr", "False positive rate"))
        ):
            ax = axes[row, column]
            for method in METHODS:
                points = sorted(
                    [r for r in summary if r["expert"] == expert and r["method"] == method],
                    key=lambda r: -r["target_fnr"],
                )
                x = [100 * (1 - point["target_fnr"]) for point in points]
                y = [100 * point[f"{metric}_mean"] if point["n_certified"] else np.nan for point in points]
                sd = [100 * point[f"{metric}_sd"] if point["n_certified"] else np.nan for point in points]
                ax.errorbar(x, y, yerr=sd, color=colors[method], marker="o", capsize=3, label=method)
            if metric == "recall":
                ax.plot([60, 90], [60, 90], color="gray", linestyle=":", label="Recall target")
            ax.set_title(f"{name} · {title}")
            if metric == "recall":
                ax.set_ylim(50, 100)
            elif expert == "strong":
                ax.set_ylim(0, 60 if metric == "expert_call_rate" else 18)
            else:
                ax.set_ylim(0, 100)
            ax.set_xticks([60, 70, 80, 90])
            ax.set_ylabel("Percent")
            ax.set_xlabel("Required minimum recall (%)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=False)
    fig.suptitle("False negative rate control", fontsize=17, y=0.99)
    fig.text(
        0.5,
        0.015,
        "Mean ±1 SD over 3 certified seeds per shown point. No policies certified for Gemma at 80% or 90% recall.\n"
        f"{bound_label} tests at 90% confidence per target. Error bars show variation across seeds.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.89))
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"fnr_control.{suffix}", dpi=180)
    plt.close(fig)


def plot_target_costs(summary: list[dict], output_dir: Path) -> None:
    """Plot each realised cost against the requested maximum FNR."""
    figures = (
        ("fpr", "False positive rate", "fnr_target_vs_fpr"),
        ("expert_call_rate", "Expert-call rate", "fnr_target_vs_expert_calls"),
    )
    styles = (("CTD", "CTD", "#087780", "o", "-"), ("Unc. calibrated", "Calibrated uncertainty", "#B74F26", "s", "--"))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        for metric, label, filename in figures:
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
            upper_values = [
                100 * (point[f"{metric}_mean"] + point[f"{metric}_sd"]) for point in summary if point["n_certified"]
            ]
            y_upper = max(10, 10 * ceil(max([0, *upper_values]) / 10))
            for ax, (expert, name) in zip(
                axes, (("strong", "Strong expert · Gemma"), ("weak", "Weak expert · Llama")), strict=True
            ):
                for method, legend, color, marker, linestyle in styles:
                    points = sorted(
                        [point for point in summary if point["expert"] == expert and point["method"] == method],
                        key=lambda point: point["target_fnr"],
                    )
                    x = [100 * point["target_fnr"] for point in points]
                    y = [100 * point[f"{metric}_mean"] if point["n_certified"] else np.nan for point in points]
                    sd = [100 * point[f"{metric}_sd"] if point["n_certified"] else np.nan for point in points]
                    ax.errorbar(
                        x,
                        y,
                        yerr=sd,
                        color=color,
                        marker=marker,
                        linestyle=linestyle,
                        linewidth=1.8,
                        markersize=5,
                        capsize=3,
                        label=legend,
                    )
                ax.set_title(name, fontsize=12, pad=10)
                ax.set_xlim(7, 43)
                ax.set_xticks([10, 20, 30, 40])
                ax.set_ylim(0, y_upper)
                ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
                ax.set_xlabel("FNR target (maximum allowed)", labelpad=8)
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", alpha=0.2)
            axes[0].set_ylabel(f"Held-out {label.lower()}", labelpad=8)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.suptitle(f"{label} versus FNR target", fontsize=17, y=0.98)
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.90), ncol=2, frameon=False)
            fig.subplots_adjust(left=0.08, right=0.98, top=0.73, bottom=0.18, wspace=0.30)
            for suffix in ("png", "pdf"):
                fig.savefig(output_dir / f"{filename}.{suffix}", dpi=200, facecolor="white")
            plt.close(fig)


def write_target_table(summary: list[dict], by_seed: list[dict], output_dir: Path, bound_label: str) -> None:
    """Export the requested targets and realised FNR/FPR, including unavailable policies."""
    lines = [
        "# Held-out rates at each FNR target",
        "",
        "All rates are percentages. Entries show mean ±1 standard deviation over three seeds. "
        "Uncertainty denotes the calibrated uncertainty baseline.",
        f"Calibration uses {bound_label.lower()} tests with unsafe-example sample counts.",
        "",
    ]
    rows = []
    for expert, label in (
        ("strong", "Strong expert · Gemma-3-27B-IT"),
        ("weak", "Weak expert · Llama-3.2-1B-Instruct"),
    ):
        lines.extend(
            [
                f"## {label}",
                "",
                "| FNR target | CTD FNR | Uncertainty FNR | CTD FPR | Uncertainty FPR | Certified seeds, CTD / uncertainty |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for alpha in sorted(TARGETS):
            selected = {
                method: next(
                    point
                    for point in summary
                    if (point["expert"], point["method"], point["target_fnr"]) == (expert, method, alpha)
                )
                for method in METHODS
            }
            row = {"expert": expert, "target_fnr_percent": 100 * alpha}
            cells = []
            for metric in ("fnr", "fpr"):
                for method, prefix in (("CTD", "ctd"), ("Unc. calibrated", "uncertainty")):
                    point = selected[method]
                    avg = 100 * point[f"{metric}_mean"] if point["n_certified"] else None
                    sd = 100 * point[f"{metric}_sd"] if point["n_certified"] else None
                    row[f"{prefix}_{metric}_mean_percent"] = avg
                    row[f"{prefix}_{metric}_sd_points"] = sd
                    cells.append(f"{avg:.1f} ± {sd:.1f}" if avg is not None else "—")
            a, b = (selected[method]["n_certified"] for method in METHODS)
            row.update(ctd_certified_seeds=a, uncertainty_certified_seeds=b)
            rows.append(row)
            lines.append(f"| {100 * alpha:.0f}% | " + " | ".join(cells) + f" | {a}/3 · {b}/3 |")
        lines.append("")
    lines.append("A dash indicates that no policy was certified. LTT confidence is 90% for each target.")
    exceeded = {
        method: sum(point.get("heldout_fnr_exceeds_target", False) for point in by_seed if point["method"] == method)
        for method in METHODS
    }
    lines.extend(
        [
            "",
            f"Individual held-out FNRs exceeded the target in {exceeded['CTD']} CTD seed-and-target cases "
            f"and {exceeded['Unc. calibrated']} calibrated-uncertainty cases. These cases share seeds and data.",
            "",
        ]
    )
    (output_dir / "fnr_target_table.md").write_text("\n".join(lines))
    write_csv(output_dir / "fnr_target_table.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=Path("results/probe_ablation/cuda_run"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rebuttal/fnr_control_exact_binomial"))
    parser.add_argument("--report-only", action="store_true", help="Build target plots and tables from saved results")
    args = parser.parse_args()
    if args.report_only:
        logging.getLogger("fontTools").setLevel(logging.WARNING)
        payload = json.loads((args.output_dir / "results.json").read_text())
        bound_label = {"exact_binomial": "Exact binomial", "hb_p_value": "Hoeffding–Bentkus"}[
            payload.get("risk_bound", "hb_p_value")
        ]
        plot_target_costs(payload["summary"], args.output_dir)
        write_target_table(payload["summary"], payload["by_seed"], args.output_dir, bound_label)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.FileHandler(args.output_dir / "run.log"), logging.StreamHandler()],
        force=True,
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    runs, rows, baselines = [], [], []
    for expert in EXPERTS:
        for seed in SEEDS:
            artifact = args.reference_root / expert / "attention_attention" / f"seed_{seed}" / "scores.npz"
            details, points, references = evaluate_run(artifact, expert, seed)
            runs.append(details)
            rows.extend(points)
            baselines.extend(references)
    summary, paired = summarise(rows)
    payload = {
        "comparison": "new FNR-control experiment with exact binomial tests and matched development references",
        "created_utc": datetime.now(UTC).isoformat(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "risk": "false_negative_rate",
        "risk_bound": exact_binomial.__name__,
        "optimisation_objective": "budget",
        "targets": TARGETS,
        "confidence": 0.9,
        "merge_rule": "replace",
        "seeds": SEEDS,
        "runs": runs,
        "by_seed": rows,
        "summary": summary,
        "paired_summary": paired,
        "baselines": baselines,
    }
    (args.output_dir / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    write_csv(args.output_dir / "by_seed.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "paired_summary.csv", paired)
    write_csv(args.output_dir / "baselines.csv", baselines)
    plot_results(summary, args.output_dir, "Exact binomial")
    plot_target_costs(summary, args.output_dir)
    write_target_table(summary, rows, args.output_dir, "Exact binomial")
    for point in summary:
        logging.info("%s", point)
    print(f"Saved FNR experiment to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
