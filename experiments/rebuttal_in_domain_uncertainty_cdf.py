"""Recalibrate in-domain uncertainty and compare with frozen archived policies.

Requires archived_references.json from the original-evaluator verification.
Only the uncertainty reference CDF and its grid construction are changed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

EXPERTS = {"strong": "Gemma", "weak": "Llama"}
OBJECTIVES = {"roc_auc_error": ("auc", "AUROC"), "accuracy_error": ("accuracy", "Accuracy")}
SEEDS = (42, 43, 44)
METHODS = {
    "unc_old": "Uncertainty, old calibration CDF",
    "unc_new": "Uncertainty, independent CDF",
    "ctd_in_domain": "Five-fold CTD, in-domain safety",
    "ctd_paper": "Paper CTD, synthetic safety",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root: Path, reference: str) -> tuple[list[dict], dict]:
    from dv_cascade_comparison import run_ltt_calibration
    from dv_ltt_cascade import make_threshold_grid, pareto_ht_opt_split, split_calib_eval

    from reliable_monitoring.cascade import probe_uncertainty

    archived = json.loads((root / "archived_references.json").read_text())
    assert len(archived) == 36
    grouped = {(r["expert"], r["seed"], r["objective"], r["variant"]): r for r in archived}
    runs, manifests = [], {}
    for expert in EXPERTS:
        for seed in SEEDS:
            for objective in OBJECTIVES:
                refs = {
                    name: grouped[expert, seed, objective, name]
                    for name in ("in_domain_original", "in_domain_fivefold", "paper_synthetic")
                }
                for record in refs.values():
                    source = Path(record["source"])
                    assert digest(source / "scores.npz") == record["scores_sha256"]
                    result_file = source / f"results_{objective}_replace.json"
                    assert digest(result_file) == record["result_sha256"]
                source = Path(refs["in_domain_original"]["source"])
                config = SimpleNamespace(
                    **{
                        **json.loads((source / "metadata.json").read_text())["config"],
                        "guaranteed_risk": "budget",
                        "opt_risk": objective,
                    }
                )
                with np.load(source / "scores.npz") as arrays:
                    calib, evaluation = split_calib_eval(
                        arrays["test_probe"],
                        arrays["test_expert"],
                        arrays["test_labels"],
                        arrays["test_dv"],
                        np.arange(len(arrays["test_probe"])),
                        calib_fraction=config.calib_fraction,
                        seed=seed,
                    )
                    cps, ces, cy, cdv, ci = calib
                    eps, ees, ey, edv, ei = evaluation
                    ht, opt = pareto_ht_opt_split(len(cps), config.pareto_split_proportion, seed)
                    assert (len(opt), len(ht), len(eps)) == (237, 556, 793)
                    assert not set(ci) & set(ei)
                    assert not set(ht) & set(opt)
                    dev = reference == "development"
                    probe_ref = arrays["dev_probe"] if dev else cps[opt]
                    assert len(probe_ref) == (1380 if dev else 237)
                    expected = -np.abs((probe_ref[:, None] < eps[None, :]).mean(axis=0) - 0.5)
                    np.testing.assert_array_equal(probe_uncertainty(eps, reference=probe_ref), expected)
                    np.testing.assert_array_equal(probe_uncertainty(eps[:9], reference=probe_ref), expected[:9])
                    current, _ = run_ltt_calibration(
                        cps,
                        ces,
                        cy,
                        cdv,
                        eps,
                        ees,
                        ey,
                        edv,
                        arrays["dev_dv"] if dev else None,
                        "continuous",
                        config,
                        "replace",
                        dev_probe_scores=arrays["dev_probe"] if dev else None,
                    )
                    old = refs["in_domain_original"]["archive"]
                    fivefold = refs["in_domain_fivefold"]["archive"]
                    paper = refs["paper_synthetic"]["archive"]
                    assert old["ltt"]["Unc. calibrated"] == fivefold["ltt"]["Unc. calibrated"]
                    curves = {
                        "unc_old": old["ltt"]["Unc. calibrated"],
                        "unc_new": current["Unc. calibrated"],
                        "ctd_in_domain": fivefold["ltt"]["CTD"],
                        "ctd_paper": paper["ltt"]["CTD"],
                    }
                    for curve in curves.values():
                        assert len(curve) == 20
                        np.testing.assert_array_equal(
                            [r["alpha"] for r in curve], [r["alpha"] for r in curves["unc_old"]]
                        )
                    manifest = {
                        "source": str(source),
                        "scores_sha256": digest(source / "scores.npz"),
                        "calibration_indices": ci.tolist(),
                        "evaluation_indices": ei.tolist(),
                        "optimization_indices": ci[opt].tolist(),
                        "testing_indices": ci[ht].tolist(),
                        "cdf_reference": reference,
                        "reference_count": len(probe_ref),
                        "reference_median_safety_score": float(np.median(probe_ref)),
                        "old_calibration_median_safety_score": float(np.median(cps)),
                        "uncertainty_thresholds": make_threshold_grid(
                            probe_uncertainty(probe_ref, reference=probe_ref), config.tau_steps
                        ).tolist(),
                    }
                    key = f"{expert}/seed_{seed}"
                    assert key not in manifests or manifests[key] == manifest
                    manifests[key] = manifest
                runs.append(
                    {
                        "expert": expert,
                        "seed": seed,
                        "objective": objective,
                        "curves": curves,
                        "references": refs,
                        "probe_accuracy": old["probe_accuracy"],
                        "probe_auc": old["probe_auc"],
                    }
                )
                print(f"{expert} seed {seed}: {objective}, {reference} CDF", flush=True)
    return runs, manifests


def summarize(runs: list[dict], output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    summary, by_seed = [], []
    plots = {
        name: plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained", sharex=True)
        for name in ("in_domain_scores", "paper_context_scores", "call_rates")
    }
    colors = {"unc_old": "#6A7D98", "unc_new": "#BE652D", "ctd_in_domain": "#087C80", "ctd_paper": "#855AA0"}
    for row, expert in enumerate(EXPERTS):
        for col, (objective, (metric, metric_label)) in enumerate(OBJECTIVES.items()):
            paired = [r for r in runs if r["expert"] == expert and r["objective"] == objective]
            assert [r["seed"] for r in paired] == list(SEEDS)
            targets = [p["alpha"] for p in paired[0]["curves"]["unc_old"]]
            scores, calls = {}, {}
            for method in METHODS:
                scores[method] = 100 * np.array([[p[metric] for p in r["curves"][method]] for r in paired])
                calls[method] = 100 * np.array([[p["realized_budget"] for p in r["curves"][method]] for r in paired])
            for i, target in enumerate(targets):
                for method in METHODS:
                    values, rates = scores[method][:, i], calls[method][:, i]
                    record = {
                        "expert": EXPERTS[expert],
                        "metric": metric_label,
                        "target_budget": target,
                        "method": method,
                        "score_mean": float(values.mean()),
                        "score_sd": float(values.std()),
                        "calls_mean": float(rates.mean()),
                        "calls_sd": float(rates.std()),
                    }
                    for comparator in ("unc_old", "ctd_in_domain", "ctd_paper"):
                        delta = values - scores[comparator][:, i]
                        record[f"delta_vs_{comparator}"] = float(delta.mean())
                        record[f"paired_sd_vs_{comparator}"] = float(delta.std())
                    summary.append(record)
                    for j, seed in enumerate(SEEDS):
                        by_seed.append(
                            {
                                "expert": expert,
                                "seed": seed,
                                "metric": metric_label,
                                "target_budget": target,
                                "method": method,
                                "score": float(values[j]),
                                "calls_pct": float(rates[j]),
                            }
                        )
            for name, (_, axes) in plots.items():
                ax = axes[row, col]
                visible = ("unc_old", "unc_new", "ctd_in_domain") if name == "in_domain_scores" else tuple(METHODS)
                for method in visible:
                    values = calls[method] if name == "call_rates" else scores[method]
                    mean, sd = values.mean(axis=0), values.std(axis=0)
                    ax.plot(
                        targets,
                        mean,
                        label=METHODS[method],
                        color=colors[method],
                        linestyle="--" if method in ("unc_old", "ctd_paper") else "-",
                        linewidth=1.8,
                    )
                    ax.fill_between(targets, mean - sd, mean + sd, color=colors[method], alpha=0.1, linewidth=0)
                ax.set_title(f"{EXPERTS[expert]} · {metric_label}", loc="left", fontsize=11)
                ax.set_ylabel("Realized expert calls (%)" if name == "call_rates" else metric_label)
                ax.axvline(0.35, color="0.65", linestyle=":", linewidth=0.8)
                ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
                ax.set_xlim(0.05, 1)
                ax.grid(axis="y", alpha=0.2)
                ax.spines[["top", "right"]].set_visible(False)
                if row == 1:
                    ax.set_xlabel("Target expert-call budget")
    for name, (figure, axes) in plots.items():
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.10),
            ncols=2,
            fontsize=8.5,
            frameon=False,
        )
        for suffix in ("png", "pdf"):
            figure.savefig(output / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
        plt.close(figure)
    write_csv(output / "budget_sweep_summary.csv", summary)
    write_csv(output / "budget_sweep_by_seed.csv", by_seed)
    for r in summary:
        if np.isclose(r["target_budget"], 0.35):
            print(
                f"35% {r['expert']} {r['metric']} {r['method']}: "
                f"{r['score_mean']:.2f} +/- {r['score_sd']:.2f}; "
                f"calls {r['calls_mean']:.2f} +/- {r['calls_sd']:.2f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/rebuttal/in_domain_uncertainty_cdf"))
    parser.add_argument("--cdf-reference", choices=("development", "optimization"), required=True)
    args = parser.parse_args()
    output = args.root / args.cdf_reference
    output.mkdir(parents=True, exist_ok=True)
    runs, manifests = evaluate(args.root, args.cdf_reference)
    write_json(output / "paired_budget_curves.json", runs)
    write_json(output / "split_and_reference_manifests.json", manifests)
    write_json(
        output / "metadata.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "cdf_reference": args.cdf_reference,
            "comparison": "New comparison: independent-reference uncertainty with in-domain-trained safety probes",
            "implementation": "New orchestration driver calling the existing updated run_ltt_calibration; uncertainty output only",
            "reference_verification": "Original evaluator exactly replayed all 36 archived panels",
            "archived_references_sha256": digest(args.root / "archived_references.json"),
            "driver_sha256": digest(Path(__file__)),
            "merge_rule": "Expert overwrite throughout",
            "training": "Original archived fits; no retraining or new inference",
            "ctd": "Both in-domain five-fold and original-paper CTD curves are unchanged archived references",
            "paper_comparison_scope": "Original paper CTD uses synthetic-trained safety; cross-setting context, not an isolated router comparison",
            "development_cdf_scope": "For this in-domain experiment, development safety predictions are in sample; LTT testing and evaluation remain separate",
            "standard_deviation_ddof": 0,
        },
    )
    summarize(runs, output)


if __name__ == "__main__":
    main()
