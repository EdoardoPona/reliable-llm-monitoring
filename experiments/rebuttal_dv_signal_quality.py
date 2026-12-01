"""Score original attention DV and a calibration-fitted constant on held-out evaluation data."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from dv_ltt_cascade import split_calib_eval
from probe_ablation import continuous_delegation_value
from scipy.stats import spearmanr

from reliable_monitoring.cascade import probe_uncertainty


def measure_cell(reference, verified, expert, seed):
    config = json.loads((reference / "metadata.json").read_text())["config"]
    if config.get("train_safety_on_dev", False) or config["probe"]["type"] != "attention":
        raise ValueError(f"Expected the original synthetic-trained attention safety probe in {reference}")
    if config["dv_probe"]["type"] != "attention" or config["seed"] != seed:
        raise ValueError(f"Unexpected DV configuration in {reference}")
    manifest = json.loads((verified / "rows.json").read_text())
    with np.load(reference / "scores.npz") as saved, np.load(verified / "scores.npz") as checked:
        for key in (
            "dev_probe",
            "dev_expert",
            "dev_labels",
            "test_probe",
            "test_expert",
            "test_labels",
            "test_groups",
        ):
            np.testing.assert_array_equal(saved[key], checked[key])
        for split in ("dev", "test"):
            np.testing.assert_array_equal(
                saved[f"{split}_value"],
                continuous_delegation_value(
                    saved[f"{split}_probe"], saved[f"{split}_expert"], saved[f"{split}_labels"]
                ),
            )
        (calibration,), (evaluation,) = split_calib_eval(
            np.arange(len(saved["test_value"])), calib_fraction=config["calib_fraction"], seed=seed
        )
        np.testing.assert_array_equal(calibration, manifest["calibration"])
        np.testing.assert_array_equal(evaluation, manifest["evaluation"])
        if (len(saved["dev_value"]), len(calibration), len(evaluation)) != (1380, 793, 793):
            raise ValueError("Unexpected original experiment sizes")

        if np.intersect1d(calibration, evaluation).size:
            raise ValueError("Calibration and evaluation overlap")
        constant_mean = saved["test_value"][calibration].mean()
        actual = saved["test_value"][evaluation]
        prediction = saved["test_dv"][evaluation]
        uncertainty = probe_uncertainty(saved["test_probe"][evaluation], reference=saved["test_probe"][calibration])
        dv_rho = float(spearmanr(prediction, actual).statistic)
        archived = json.loads((reference / "results_accuracy_error_replace.json").read_text())
        np.testing.assert_allclose(dv_rho, archived["dv_spearman"], rtol=0, atol=1e-12)
        return {
            "expert": expert,
            "seed": seed,
            "n_calibration": len(calibration),
            "n_evaluation": len(evaluation),
            "constant_calibration_mean": float(constant_mean),
            "dv_mse": float(np.mean((prediction - actual) ** 2)),
            "constant_mse": float(np.mean((constant_mean - actual) ** 2)),
            "dv_spearman": dv_rho,
            "uncertainty_spearman": float(spearmanr(uncertainty, actual).statistic),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=Path("results/probe_ablation/cuda_run"))
    parser.add_argument("--verified-root", type=Path, default=Path("results/rebuttal/binary_dv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for expert in ("strong", "weak"):
        for seed in (42, 43, 44):
            suffix = Path(expert) / "attention_attention" / f"seed_{seed}"
            results.append(measure_cell(args.reference_root / suffix, args.verified_root / suffix, expert, seed))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "heldout_signal_quality_by_seed.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summaries = []
    for expert in ("strong", "weak"):
        selected = [row for row in results if row["expert"] == expert]
        for metric in ("dv_mse", "constant_mse", "dv_spearman", "uncertainty_spearman"):
            values = np.array([row[metric] for row in selected])
            summaries.append(dict(expert=expert, metric=metric, mean=float(values.mean()), sd=float(values.std())))
    with (args.output_dir / "heldout_signal_quality_summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    for row in summaries:
        print(f"{row['expert']} {row['metric']}: {row['mean']:.6f} ± {row['sd']:.6f}")


if __name__ == "__main__":
    main()
