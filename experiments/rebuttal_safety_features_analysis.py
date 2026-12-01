"""Compare feature-augmented attention DV against each setting's archived controls."""

import argparse
import json
import logging
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from probe_ablation_analysis import evaluate_artifact
from rebuttal_01a_linear_analysis import EXPERTS, OBJECTIVES, SEEDS, write_csv
from sklearn.metrics import roc_auc_score

from reliable_monitoring.cascade import probe_uncertainty


def evaluate_cell(cell, reference, setup, expert, seed, temporary):
    manifest = json.loads((cell / "rows.json").read_text())
    if (reference / "rows.json").exists() and manifest != json.loads((reference / "rows.json").read_text()):
        raise ValueError(f"Manifest mismatch for {cell}")
    with np.load(cell / "scores.npz") as new, np.load(reference / "scores.npz") as old:
        for key in old.files:
            if key not in ("dev_dv", "test_dv"):
                np.testing.assert_array_equal(new[key], old[key])
        arrays, original = dict(new), dict(old)
    for filename in ("metadata.json", "scores.npz"):
        shutil.copyfile(reference / filename, temporary / filename)
    ev = manifest["evaluation"]
    ps, es, labels = (arrays[f"test_{key}"][ev] for key in ("probe", "expert", "labels"))
    correct = (ps >= 0.5) == labels
    expert_correct = (es >= 0.5) == labels
    fixes, breaks = ~correct & expert_correct, correct & ~expert_correct
    uncertainty = probe_uncertainty(ps, reference=arrays["test_probe"][manifest["calibration"]])
    rows = []
    for objective, (metric, _) in OBJECTIVES.items():
        filename = f"results_{objective}_replace.json"
        archived = json.loads((reference / filename).read_text())
        arguments = dict(
            opt_risk=objective, merge_strategy="replace", write_cell_figure=False, results_filename=filename
        )
        replay = evaluate_artifact(temporary / "scores.npz", **arguments)
        augmented = evaluate_artifact(cell / "scores.npz", **arguments)
        for key in ("ltt", "topk", "probe_accuracy", "probe_auc", "expert_accuracy", "expert_auc"):
            if replay[key] != archived[key]:
                raise ValueError(f"Archived {key} differs on replay for {reference}")
        if augmented["ltt"]["Unc. calibrated"] != archived["ltt"]["Unc. calibrated"]:
            raise ValueError(f"Uncertainty changed for {cell}")
        for name in ("Unc. top-k", "Oracle top-k"):
            if augmented["topk"]["signals"][name] != archived["topk"]["signals"][name]:
                raise ValueError(f"{name} changed for {cell}")
        for router, result, method, top, signal in (
            ("DV + safety features", augmented, "CTD", "DV top-k", arrays["test_dv"][ev]),
            ("Reference DV", archived, "CTD", "DV top-k", original["test_dv"][ev]),
            ("Uncertainty", archived, "Unc. calibrated", "Unc. top-k", uncertainty),
        ):
            base = dict(
                setup=setup,
                expert=expert,
                seed=seed,
                objective=metric,
                router=router,
                probe_only=result[f"probe_{metric}"],
                expert_only=result[f"expert_{metric}"],
            )
            for point in result["ltt"][method]:
                mask = signal > point["tau"]
                prediction = np.where(mask, es, ps)
                value = (
                    np.mean((prediction >= 0.5) == labels)
                    if metric == "accuracy"
                    else roc_auc_score(labels, prediction)
                )
                np.testing.assert_allclose([mask.mean(), value], [point["realized_budget"], point[metric]])
                rows.append(
                    dict(
                        base,
                        regime="LTT",
                        budget=point["alpha"],
                        score=value,
                        calls=mask.sum(),
                        fixes=(mask & fixes).sum(),
                        breaks=(mask & breaks).sum(),
                    )
                )
            batch = result["batch_size"]
            full, last = divmod(len(ev), batch)
            for budget, value in zip(
                result["topk"]["budget_fractions"], result["topk"]["signals"][top][metric], strict=True
            ):
                k = round(budget * batch)
                rows.append(
                    dict(
                        base,
                        regime="Top-k",
                        budget=budget,
                        score=value,
                        calls=full * k + min(last, k),
                        fixes="",
                        breaks="",
                    )
                )
    return rows


def make_figure(data, setup, path):
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 6), sharex=True, layout="constrained")
    methods = (("DV + safety features", "#005a8c"), ("Reference DV", "#bf6400"), ("Uncertainty", "#4d7551"))
    for row, (expert, label) in enumerate((("strong", "Gemma"), ("weak", "Llama"))):
        for column, (metric, title) in enumerate((("accuracy", "Accuracy"), ("auc", "AUROC"))):
            ax = axes[row, column]
            subset = data[
                (data.setup == setup) & (data.expert == expert) & (data.objective == metric) & (data.regime == "LTT")
            ].copy()
            subset["gain"] = 100 * (subset.score - subset.probe_only)
            for method, color in methods:
                stats = subset[subset.router == method].groupby("budget").gain.agg(["mean", lambda x: x.std(ddof=0)])
                x, mean, sd = stats.index.to_numpy(), stats.iloc[:, 0].to_numpy(), stats.iloc[:, 1].to_numpy()
                ax.plot(x, mean, label=method, color=color, linewidth=1.6)
                ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.10, linewidth=0)
            ax.axhline(0, color="#393939", linestyle="--", linewidth=0.8)
            ax.axvline(0.35, color="#aaa", linestyle=":", linewidth=0.8)
            ax.set_title(f"{label} · {title}", loc="left")
            if column == 0:
                ax.set_ylabel("Gain over probe alone (points)")
            if row == 1:
                ax.set_xlabel("Target expert-call budget")
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks([0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 1])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=3, loc="outside upper center", frameon=False)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("paper-reference-root", "fivefold-reference-root", "output-dir"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    logging.getLogger("dv_cascade_comparison").setLevel(logging.WARNING)
    logging.getLogger("dv_ltt_cascade").setLevel(logging.WARNING)
    rows = []
    with tempfile.TemporaryDirectory() as temporary:
        for seed in SEEDS:
            for setup, reference in (("paper", args.paper_reference_root), ("fivefold", args.fivefold_reference_root)):
                previous = None
                for expert in EXPERTS:
                    suffix = Path(expert) / "attention_attention" / f"seed_{seed}"
                    cell = args.output_dir / setup / suffix
                    with np.load(cell / "scores.npz") as scores:
                        key = "dev_probe_oof" if setup == "fivefold" else "dev_probe"
                        shared = scores[key], scores["test_probe"]
                        if previous is not None:
                            for a, b in zip(previous, shared, strict=True):
                                np.testing.assert_array_equal(a, b)
                        previous = shared
                    rows.extend(evaluate_cell(cell, reference / suffix, setup, expert, seed, Path(temporary)))
                print(f"Seed {seed}: verified {setup} scores and original controls", flush=True)
    write_csv(args.output_dir / "budget_sweep_by_seed.csv", rows)
    data = pd.DataFrame(rows)
    for setup in ("paper", "fivefold"):
        make_figure(data, setup, args.output_dir / f"{setup}_budget_sweep.png")


if __name__ == "__main__":
    main()
