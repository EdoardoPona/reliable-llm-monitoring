"""Compare the development-CDF uncertainty baseline with the paper archive.

The ``verify`` command imports the original evaluator from an explicit paper
checkout. The ``run`` command uses the current calibration entry point and
retains only its uncertainty output. All CTD reference curves remain archived.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

PAPER_COMMIT = "960093fb739e678eb1d1e968f4433076a6e4e5c5"
SEEDS = (42, 43, 44)
CASES = {
    "gemma_main": ("strong", "avg", "method_specific", "Gemma · uncertainty averaging"),
    "llama_main": ("weak", "avg", "method_specific", "Llama · uncertainty averaging"),
    "llama_overwrite": ("weak", "replace", "replace", "Llama · uncertainty overwrite"),
}
OBJECTIVES = {
    "roc_auc_error": ("auc", "AUROC"),
    "accuracy_error": ("accuracy", "Accuracy"),
}
SOURCE_FILES = (
    "experiments/probe_ablation_analysis.py",
    "experiments/dv_cascade_comparison.py",
    "experiments/dv_ltt_cascade.py",
    "reliable_monitoring/cascade.py",
    "reliable_monitoring/learn_then_test.py",
    "reliable_monitoring/risks.py",
    "reliable_monitoring/bounds.py",
)


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text())


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(args) -> None:
    """Replay original curves without modifying any original artifacts."""
    paper = args.paper_root.resolve()
    repository = Path(__file__).resolve().parents[1]
    hashes = {}
    for relative in SOURCE_FILES:
        committed = subprocess.check_output(["git", "show", f"{PAPER_COMMIT}:{relative}"], cwd=repository)
        if (paper / relative).read_bytes() != committed:
            raise ValueError(f"Paper checkout differs from {PAPER_COMMIT}: {relative}")
        hashes[relative] = sha256(paper / relative)
    sys.path[:0] = [str(paper / "experiments"), str(paper)]
    import probe_ablation_analysis as original

    assert Path(original.__file__).resolve() == paper / "experiments/probe_ablation_analysis.py"
    records = []
    for case, (expert, _, archive_suffix, _) in CASES.items():
        for seed in SEEDS:
            source = args.reference_root / expert / "attention_attention" / f"seed_{seed}"
            with TemporaryDirectory(prefix="uncertainty-paper-replay-") as directory:
                scratch = Path(directory)
                for filename in ("scores.npz", "metadata.json"):
                    shutil.copy2(source / filename, scratch / filename)
                for objective in OBJECTIVES:
                    archive = source / f"results_{objective}_{archive_suffix}.json"
                    published = read_json(archive)
                    options = (
                        {"method_merge_strategies": original.METHOD_SPECIFIC_MERGE_STRATEGIES}
                        if archive_suffix == "method_specific"
                        else {"merge_strategy": "replace"}
                    )
                    replay = original.evaluate_artifact(
                        scratch / "scores.npz",
                        opt_risk=objective,
                        write_cell_figure=False,
                        **options,
                    )
                    keys = ("ltt", "topk", "probe_auc", "probe_accuracy", "expert_auc", "expert_accuracy")
                    for key in keys:
                        if replay[key] != published[key]:
                            raise ValueError(f"Original replay differs: {archive}, {key}")
                    records.append(
                        {
                            "case": case,
                            "expert": expert,
                            "seed": seed,
                            "objective": objective,
                            "source": str(source.resolve()),
                            "archive": str(archive.resolve()),
                            "scores_sha256": sha256(source / "scores.npz"),
                            "archive_sha256": sha256(archive),
                            "paper": published,
                        }
                    )
            print(f"Verified original {case}, seed {seed}, both objectives", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "published_curves.json", records)
    write_json(
        args.output_dir / "paper_replay_verification.json",
        {
            "paper_commit": PAPER_COMMIT,
            "source_sha256": hashes,
            "verified_runs": len(records),
            "verified_fields": list(keys),
            "exact_curve_equality": True,
        },
    )


def run(args) -> None:
    """Run the already-implemented baseline with independent development scores."""
    from dv_cascade_comparison import run_ltt_calibration
    from dv_ltt_cascade import make_threshold_grid, pareto_ht_opt_split, split_calib_eval

    from reliable_monitoring.cascade import probe_uncertainty

    records = read_json(args.output_dir / "published_curves.json")
    comparisons, manifests = [], {}
    for record in records:
        source = Path(record["source"])
        if sha256(source / "scores.npz") != record["scores_sha256"]:
            raise ValueError(f"Scores changed since paper replay: {source}")
        metadata = read_json(source / "metadata.json")
        config = SimpleNamespace(
            **{
                **metadata["config"],
                "guaranteed_risk": "budget",
                "opt_risk": record["objective"],
            }
        )
        merge = CASES[record["case"]][1]
        with np.load(source / "scores.npz") as arrays:
            n = len(arrays["test_probe"])
            indices = np.arange(n)
            calib, evaluation = split_calib_eval(
                arrays["test_probe"],
                arrays["test_expert"],
                arrays["test_labels"],
                arrays["test_dv"],
                indices,
                calib_fraction=config.calib_fraction,
                seed=config.seed,
            )
            calib_ps, calib_expert, calib_labels, calib_dv, calib_indices = calib
            eval_ps, eval_expert, eval_labels, eval_dv, eval_indices = evaluation
            ht_idx, opt_idx = pareto_ht_opt_split(len(calib_ps), config.pareto_split_proportion, config.seed)
            assert (len(arrays["dev_probe"]), len(opt_idx), len(ht_idx), len(eval_ps)) == (1380, 237, 556, 793)
            assert not set(calib_indices) & set(eval_indices)
            assert not set(opt_idx) & set(ht_idx)
            reference = arrays["dev_probe"]
            # This checks the existing CDF's convention and that evaluation
            # scores do not depend on which other evaluation examples arrive.
            expected = -np.abs((reference[:, None] < eval_ps[None, :]).mean(axis=0) - 0.5)
            np.testing.assert_array_equal(probe_uncertainty(eval_ps, reference=reference), expected)
            np.testing.assert_array_equal(probe_uncertainty(eval_ps[:7], reference=reference), expected[:7])
            ltt, _ = run_ltt_calibration(
                calib_ps,
                calib_expert,
                calib_labels,
                calib_dv,
                eval_ps,
                eval_expert,
                eval_labels,
                eval_dv,
                arrays["dev_dv"],
                "continuous",
                config,
                merge,
                dev_probe_scores=reference,
            )
            # Retain only the requested baseline. CTD's archived curve is used
            # throughout, so its updated grid is not part of this comparison.
            updated = ltt["Unc. calibrated"]
            original = record["paper"]["ltt"]["Unc. calibrated"]
            np.testing.assert_array_equal([row["alpha"] for row in updated], [row["alpha"] for row in original])
            manifest_key = f"{record['expert']}/seed_{config.seed}"
            manifest = {
                "source": str(source),
                "development_count": len(reference),
                "calibration_indices": calib_indices.tolist(),
                "optimization_indices": calib_indices[opt_idx].tolist(),
                "hypothesis_testing_indices": calib_indices[ht_idx].tolist(),
                "evaluation_indices": eval_indices.tolist(),
                "uncertainty_threshold_grid": make_threshold_grid(
                    probe_uncertainty(reference, reference=reference), config.tau_steps
                ).tolist(),
            }
            if manifest_key in manifests:
                assert manifests[manifest_key] == manifest
            manifests[manifest_key] = manifest
        comparisons.append({**record, "uncertainty_merge": merge, "development_cdf": updated})
        print(f"Reran {record['case']}, seed {config.seed}, {config.opt_risk}", flush=True)
    write_json(args.output_dir / "paired_budget_curves.json", comparisons)
    write_json(args.output_dir / "split_and_threshold_manifests.json", manifests)
    repository = Path(__file__).resolve().parents[1]
    write_json(
        args.output_dir / "metadata.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "comparison": "New comparison: independent development-CDF uncertainty versus published uncertainty",
            "cdf_reference": "Original 1,380 development safety scores, also used to train the DV router",
            "threshold_grid": "100 points from development-reference uncertainty range, with original +/- 0.01 margins",
            "unchanged": [
                "fitted probes",
                "expert scores",
                "seed-specific rows and splits",
                "budget targets",
                "Pareto objectives",
                "risk bounds",
                "confidence level",
                "score merging",
            ],
            "ctd": "Original archived curve; current evaluator CTD output is discarded",
            "new_inference": False,
            "new_model_training": False,
            "seeds": list(SEEDS),
            "standard_deviation_ddof": 0,
            "current_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip(),
            "current_source_sha256": {relative: sha256(repository / relative) for relative in SOURCE_FILES},
            "driver_sha256": sha256(Path(__file__)),
        },
    )
    summarize(comparisons, args.output_dir)


def summarize(comparisons: list[dict], output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    summary, individual = [], []
    figures = [plt.subplots(3, 2, figsize=(10.5, 9), layout="constrained", sharex=True) for _ in range(2)]
    for case_index, (case, (_, _, _, case_label)) in enumerate(CASES.items()):
        for col, (objective, (metric, metric_label)) in enumerate(OBJECTIVES.items()):
            runs = [r for r in comparisons if r["case"] == case and r["objective"] == objective]
            assert [r["seed"] for r in runs] == list(SEEDS)
            targets = np.array([r["alpha"] for r in runs[0]["development_cdf"]])
            scores, calls = {}, {}
            for key, label, color, linestyle in (
                ("published", "Published uncertainty", "#5879A2", "--"),
                ("development", "Development-CDF uncertainty", "#C26B30", "-"),
                ("ctd", "Published CTD (overwrite)", "#087C80", "-"),
            ):
                curves = [
                    r["development_cdf"]
                    if key == "development"
                    else r["paper"]["ltt"]["CTD" if key == "ctd" else "Unc. calibrated"]
                    for r in runs
                ]
                for curve in curves:
                    np.testing.assert_array_equal([row["alpha"] for row in curve], targets)
                scores[key] = 100 * np.array([[row[metric] for row in curve] for curve in curves])
                calls[key] = 100 * np.array([[row["realized_budget"] for row in curve] for curve in curves])
                for (_, axes), values in zip(figures, (scores[key], calls[key]), strict=True):
                    ax = axes[case_index, col]
                    mean, sd = values.mean(axis=0), values.std(axis=0)
                    ax.plot(100 * targets, mean, label=label, color=color, linestyle=linestyle, linewidth=1.8)
                    ax.fill_between(100 * targets, mean - sd, mean + sd, color=color, alpha=0.11, linewidth=0)
            deltas = scores["development"] - scores["published"]
            for i, target in enumerate(targets):
                row = {"case": case, "metric": metric_label, "target_budget": float(target)}
                for key in scores:
                    row.update(
                        {
                            f"{key}_score": float(scores[key][:, i].mean()),
                            f"{key}_score_sd": float(scores[key][:, i].std()),
                            f"{key}_calls_pct": float(calls[key][:, i].mean()),
                            f"{key}_calls_sd": float(calls[key][:, i].std()),
                        }
                    )
                row.update(
                    {
                        "updated_minus_published": float(deltas[:, i].mean()),
                        "paired_delta_sd": float(deltas[:, i].std()),
                    }
                )
                summary.append(row)
                for j, seed in enumerate(SEEDS):
                    individual.append(
                        {
                            "case": case,
                            "metric": metric_label,
                            "seed": seed,
                            "target_budget": float(target),
                            **{f"{key}_score": float(values[j, i]) for key, values in scores.items()},
                            **{f"{key}_calls_pct": float(values[j, i]) for key, values in calls.items()},
                        }
                    )
            for number, (_, axes) in enumerate(figures):
                ax = axes[case_index, col]
                ax.set_title(f"{case_label} · {metric_label}", loc="left", fontsize=11)
                ax.set_ylabel(metric_label if number == 0 else "Realized expert calls (%)")
                ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
                ax.set_xlim(5, 100)
                ax.axvline(35, color="0.6", linestyle=":", linewidth=0.8)
                if number == 1:
                    ax.plot([5, 100], [5, 100], color="0.65", linestyle=":", linewidth=0.8)
                ax.grid(axis="y", alpha=0.2)
                ax.spines[["top", "right"]].set_visible(False)
                if case_index == 2:
                    ax.set_xlabel("Target delegation budget")
    for (figure, axes), filename in zip(figures, ("budget_sweep", "call_rate_sweep"), strict=True):
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False, fontsize=9)
        for suffix in ("png", "pdf"):
            figure.savefig(output / f"development_cdf_{filename}.{suffix}", dpi=180, bbox_inches="tight")
        plt.close(figure)
    for filename, rows in (("budget_sweep_summary.csv", summary), ("budget_sweep_by_seed.csv", individual)):
        with (output / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("\n35% budget; scores and deltas in points; mean +/- population SD", flush=True)
    for row in summary:
        if np.isclose(row["target_budget"], 0.35):
            print(
                f"{row['case']:18s} {row['metric']:8s}: "
                f"{row['published_score']:.2f} +/- {row['published_score_sd']:.2f} -> "
                f"{row['development_score']:.2f} +/- {row['development_score_sd']:.2f}; "
                f"delta {row['updated_minus_published']:+.2f} +/- {row['paired_delta_sd']:.2f}; "
                f"calls {row['published_calls_pct']:.2f} -> {row['development_calls_pct']:.2f}; "
                f"CTD {row['ctd_score']:.2f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "run"))
    parser.add_argument("--reference-root", type=Path, default=Path("results/probe_ablation/cuda_run"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rebuttal/development_cdf"))
    parser.add_argument("--paper-root", type=Path)
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    if args.mode == "verify":
        if args.paper_root is None:
            parser.error("verify requires --paper-root")
        verify(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
