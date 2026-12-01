"""Evaluate five-fold DV and verify it against the matching archived 01A comparison."""

import argparse
import json
import logging
import shutil
import tempfile
from pathlib import Path

import numpy as np
from probe_ablation_analysis import evaluate_artifact
from rebuttal_01a_linear_analysis import EXPERTS, OBJECTIVES, SEEDS, write_csv
from sklearn.metrics import roc_auc_score

from reliable_monitoring.cascade import probe_uncertainty


def available_fixes(labels, safety, expert):
    correct = (safety >= 0.5) == labels
    expert_correct = (expert >= 0.5) == labels
    return ~correct & expert_correct, correct & ~expert_correct


def evaluate_cell(cell, original, tmp, expert, seed, sweep, headroom):
    manifest = json.loads((cell / "rows.json").read_text())
    if manifest != json.loads((original / "rows.json").read_text()):
        raise ValueError(f"Manifest differs from 01A for {cell}")
    with np.load(cell / "scores.npz") as new, np.load(original / "scores.npz") as old:
        for key in old.files:
            if key not in ("dev_dv", "test_dv"):
                np.testing.assert_array_equal(new[key], old[key])
        arrays = dict(new)
        old_dv = old["test_dv"]
    for filename in ("scores.npz", "metadata.json"):
        shutil.copyfile(original / filename, tmp / filename)

    ev = manifest["evaluation"]
    s = arrays["test_probe"][ev]
    e = arrays["test_expert"][ev]
    y = arrays["test_labels"][ev]
    for name, labels, safety, expert_p in (
        ("01A development", arrays["dev_labels"], arrays["dev_probe"], arrays["dev_expert"]),
        ("Five-fold development", arrays["dev_labels"], arrays["dev_probe_oof"], arrays["dev_expert"]),
        ("Held-out evaluation", y, s, e),
    ):
        fixes, breaks = available_fixes(labels, safety, expert_p)
        headroom.append(
            dict(
                expert=expert,
                seed=seed,
                population=name,
                rows=len(labels),
                probe_accuracy=np.mean((safety >= 0.5) == labels),
                fixes=fixes.sum(),
                breaks=breaks.sum(),
            )
        )
    fixes, breaks = available_fixes(y, s, e)
    uncertainty = probe_uncertainty(s, reference=arrays["test_probe"][manifest["calibration"]])
    for objective, (metric, _) in OBJECTIVES.items():
        filename = f"results_{objective}_replace.json"
        archived = json.loads((original / filename).read_text())
        args = dict(opt_risk=objective, merge_strategy="replace", write_cell_figure=False, results_filename=filename)
        replay = evaluate_artifact(tmp / "scores.npz", **args)
        result = evaluate_artifact(cell / "scores.npz", **args)
        for key in ("ltt", "topk", "probe_accuracy", "probe_auc"):
            if replay[key] != archived[key]:
                raise ValueError(f"01A {key} differs on replay for {original}")
        if result["ltt"]["Unc. calibrated"] != archived["ltt"]["Unc. calibrated"]:
            raise ValueError(f"Calibrated uncertainty differs for {cell}")
        for key in ("Unc. top-k", "Oracle top-k"):
            if result["topk"]["signals"][key] != archived["topk"]["signals"][key]:
                raise ValueError(f"{key} differs for {cell}")
        for name, run, method, top_method, scores in (
            ("Five-fold DV", result, "CTD", "DV top-k", arrays["test_dv"][ev]),
            ("01A DV", archived, "CTD", "DV top-k", old_dv[ev]),
            ("Uncertainty", archived, "Unc. calibrated", "Unc. top-k", uncertainty),
        ):
            base = dict(expert=expert, seed=seed, objective=metric, router=name, probe_only=run[f"probe_{metric}"])
            for row in run["ltt"][method]:
                mask = scores > row["tau"]
                prediction = np.where(mask, e, s)
                measured = np.mean((prediction >= 0.5) == y) if metric == "accuracy" else roc_auc_score(y, prediction)
                np.testing.assert_allclose([mask.mean(), measured], [row["realized_budget"], row[metric]])
                sweep.append(
                    dict(
                        base,
                        regime="LTT",
                        budget=row["alpha"],
                        score=row[metric],
                        calls=mask.sum(),
                        fixes=(mask & fixes).sum(),
                        breaks=(mask & breaks).sum(),
                    )
                )
            batch = run["batch_size"]
            full, last = divmod(len(ev), batch)
            for budget, score in zip(
                run["topk"]["budget_fractions"], run["topk"]["signals"][top_method][metric], strict=True
            ):
                k = round(batch * budget)
                sweep.append(
                    dict(
                        base,
                        regime="Top-k",
                        budget=budget,
                        score=score,
                        calls=full * k + min(last, k),
                        fixes="",
                        breaks="",
                    )
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cell", choices=("mean_ridge", "attention_attention"), default="mean_ridge")
    args = parser.parse_args()
    logging.getLogger("dv_cascade_comparison").setLevel(logging.WARNING)
    logging.getLogger("dv_ltt_cascade").setLevel(logging.WARNING)
    sweep, headroom = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in SEEDS:
            previous = None
            for expert in EXPERTS:
                suffix = Path(expert) / args.cell / f"seed_{seed}"
                cell = args.output_dir / suffix
                with np.load(cell / "scores.npz") as data:
                    predictions, folds = data["dev_probe_oof"], data["dev_fold"]
                    np.testing.assert_array_equal(np.bincount(folds), [276] * 5)
                    if previous is not None:
                        for a, b in zip(previous, (predictions, folds), strict=True):
                            np.testing.assert_array_equal(a, b)
                    previous = predictions, folds
                    positive = data["dev_labels"] == 1
                    expert_correct_class = np.where(positive, data["dev_expert"], 1.0 - data["dev_expert"])
                    safety_correct_class = np.where(positive, predictions, 1.0 - predictions)
                    np.testing.assert_array_equal(data["dev_value_oof"], expert_correct_class - safety_correct_class)
                evaluate_cell(cell, args.reference_root / suffix, Path(tmp), expert, seed, sweep, headroom)
            print(f"Seed {seed}: verified both five-fold arms and archived comparators", flush=True)
    write_csv(args.output_dir / "budget_sweep_by_seed.csv", sweep)
    write_csv(args.output_dir / "headroom_by_seed.csv", headroom)


if __name__ == "__main__":
    main()
