"""Calibrate saved signed-accuracy routers for AUROC under the paper protocol."""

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

import numpy as np

PAPER_COMMIT = "960093fb739e678eb1d1e968f4433076a6e4e5c5"
SOURCE_FILES = (
    "experiments/probe_ablation_analysis.py",
    "experiments/dv_cascade_comparison.py",
    "experiments/dv_ltt_cascade.py",
    "reliable_monitoring/cascade.py",
    "reliable_monitoring/learn_then_test.py",
    "reliable_monitoring/risks.py",
    "reliable_monitoring/bounds.py",
)
SEEDS = (42, 43, 44)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, default=Path("results/probe_ablation/cuda_run"))
    parser.add_argument("--signed-root", type=Path, default=Path("results/rebuttal/signed_dv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rebuttal/signed_dv_auroc"))
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    paper = args.paper_root.resolve()
    hashes = {}
    for relative in SOURCE_FILES:
        expected = subprocess.check_output(["git", "show", f"{PAPER_COMMIT}:{relative}"], cwd=repository)
        if (paper / relative).read_bytes() != expected:
            raise ValueError(f"Original evaluator differs from {PAPER_COMMIT}: {relative}")
        hashes[relative] = sha256(paper / relative)

    # Import the complete original evaluator, including its risk bounds and
    # candidate construction, before loading any project modules.
    sys.path[:0] = [str(paper / "experiments"), str(paper)]
    from dv_ltt_cascade import pareto_ht_opt_split, split_calib_eval
    from probe_ablation_analysis import evaluate_artifact

    assert Path(sys.modules["probe_ablation_analysis"].__file__).resolve() == (
        paper / "experiments/probe_ablation_analysis.py"
    )
    logging.disable(logging.WARNING)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparisons, by_seed, summary, provenance = [], [], [], []
    for expert in ("strong", "weak"):
        for seed in SEEDS:
            relative = Path(expert) / "attention_attention" / f"seed_{seed}"
            reference, signed = args.reference_root / relative, args.signed_root / relative
            archive_path = reference / "results_roc_auc_error_replace.json"
            accuracy_path = signed / "results_accuracy_error_replace.json"
            protected = {
                str(path): sha256(path)
                for path in (
                    reference / "scores.npz",
                    reference / "metadata.json",
                    archive_path,
                    signed / "scores.npz",
                    signed / "metadata.json",
                    signed / "rows.json",
                    accuracy_path,
                )
            }
            metadata = json.loads((signed / "metadata.json").read_text())
            config = metadata["config"]
            assert config["dv_training_target"] == "signed_accuracy_gain"
            original_config = json.loads((reference / "metadata.json").read_text())["config"]
            for key in (
                "seed",
                "calib_fraction",
                "pareto_split_proportion",
                "tau_steps",
                "n_alpha_steps",
                "guarantee_probability",
                "probe",
                "dv_probe",
            ):
                assert config[key] == original_config[key], key
            with np.load(reference / "scores.npz") as old, np.load(signed / "scores.npz") as new:
                for key in old.files:
                    if key not in ("dev_dv", "test_dv"):
                        np.testing.assert_array_equal(new[key], old[key])
                signed_target = ((old["dev_expert"] >= 0.5) == old["dev_labels"]).astype(float) - (
                    (old["dev_probe"] >= 0.5) == old["dev_labels"]
                ).astype(float)
                np.testing.assert_array_equal(new["dev_signed_target"], signed_target)
                calib, evaluation = split_calib_eval(
                    np.arange(len(old["test_probe"])), calib_fraction=config["calib_fraction"], seed=seed
                )
                ht, opt = pareto_ht_opt_split(len(calib[0]), config["pareto_split_proportion"], seed)
                manifest = json.loads((signed / "rows.json").read_text())
                for name, indices in (
                    ("calibration", calib[0]),
                    ("evaluation", evaluation[0]),
                    ("optimisation", calib[0][opt]),
                    ("hypothesis_testing", calib[0][ht]),
                ):
                    np.testing.assert_array_equal(manifest[name], indices)

            archive = json.loads(archive_path.read_text())
            options = {
                "opt_risk": "roc_auc_error",
                "merge_strategy": "replace",
                "write_cell_figure": False,
                "results_filename": "results_roc_auc_error_replace.json",
            }
            with TemporaryDirectory(prefix="signed-auroc-paper-") as directory:
                scratch = Path(directory)
                cells = []
                for name, source in (("reference", reference), ("signed", signed)):
                    cell = scratch / name
                    cell.mkdir()
                    for filename in ("scores.npz", "metadata.json"):
                        shutil.copy2(source / filename, cell / filename)
                    cells.append(cell)
                replay = evaluate_artifact(cells[0] / "scores.npz", **options)
                for key in ("ltt", "topk", "probe_auc", "probe_accuracy", "expert_auc", "expert_accuracy"):
                    if replay[key] != archive[key]:
                        raise ValueError(f"Original AUROC replay differs: {relative}, {key}")
                result = evaluate_artifact(cells[1] / "scores.npz", **options)
            assert result["ltt"]["Unc. calibrated"] == archive["ltt"]["Unc. calibrated"]
            for method in ("Unc. top-k", "Oracle top-k"):
                assert result["topk"]["signals"][method] == archive["topk"]["signals"][method]
            for path, expected_hash in protected.items():
                assert sha256(Path(path)) == expected_hash, path

            destination = args.output_dir / relative
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / options["results_filename"], result)
            comparisons.append({"expert": expert, "seed": seed, "original": archive, "signed": result})
            provenance.append({"expert": expert, "seed": seed, "input_sha256": protected})
            original_rows, signed_rows = archive["ltt"]["CTD"], result["ltt"]["CTD"]
            assert len(original_rows) == len(signed_rows) == 20
            for old_row, new_row in zip(original_rows, signed_rows, strict=True):
                assert old_row["alpha"] == new_row["alpha"]
                by_seed.append(
                    {
                        "expert": expert,
                        "seed": seed,
                        "target_budget": old_row["alpha"],
                        "dv_auc": 100 * old_row["auc"],
                        "signed_auc": 100 * new_row["auc"],
                        "signed_minus_dv": 100 * (new_row["auc"] - old_row["auc"]),
                        "dv_calls": 100 * old_row["realized_budget"],
                        "signed_calls": 100 * new_row["realized_budget"],
                        "dv_tau": old_row["tau"],
                        "signed_tau": new_row["tau"],
                    }
                )
            print(f"{expert}, seed {seed}: original curves reproduced; signed AUROC sweep complete", flush=True)

    for expert in ("strong", "weak"):
        for target in sorted({row["target_budget"] for row in by_seed}):
            rows = [row for row in by_seed if row["expert"] == expert and row["target_budget"] == target]
            assert len(rows) == 3
            entry = {"expert": expert, "target_budget": target}
            for key in ("dv_auc", "signed_auc", "signed_minus_dv", "dv_calls", "signed_calls"):
                values = [row[key] for row in rows]
                entry[key] = float(np.mean(values))
                entry[key + "_sd"] = float(np.std(values, ddof=0))
            summary.append(entry)
    for name, rows in (("budget_sweep_by_seed.csv", by_seed), ("budget_sweep_summary.csv", summary)):
        with (args.output_dir / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(args.output_dir / "paired_auroc_curves.json", comparisons)
    write_json(
        args.output_dir / "metadata.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "paper_commit": PAPER_COMMIT,
            "paper_source_sha256": hashes,
            "driver_sha256": sha256(Path(__file__)),
            "new_training": False,
            "new_model_inference": False,
            "protocol": "Original paper evaluator, expert overwrite, original splits and threshold construction",
            "change": "AUROC-based calibration of previously fitted signed-accuracy routers",
            "original_comparators_reproduced": True,
            "original_artifacts_unchanged": True,
            "standard_deviation_ddof": 0,
            "inputs": provenance,
        },
    )
    for row in summary:
        if np.isclose(row["target_budget"], 0.35):
            print(
                f"{row['expert']}: DV AUROC {row['dv_auc']:.2f}±{row['dv_auc_sd']:.2f}; "
                f"signed {row['signed_auc']:.2f}±{row['signed_auc_sd']:.2f}; "
                f"signed−DV {row['signed_minus_dv']:+.2f}±{row['signed_minus_dv_sd']:.2f}; "
                f"calls {row['dv_calls']:.2f}% → {row['signed_calls']:.2f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
