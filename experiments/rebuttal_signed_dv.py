"""Fit correctness-based DV probes with the paper's archived attention setup."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
from baseline_registry import _load_local_cache, normalize_dataset_key
from probe_ablation import _load_mixed_split, _spec_with_seed, save_cell
from probe_ablation_sweep import build_runs
from rebuttal_01a import PAPER_CONFIG, make_manifest

from reliable_monitoring.dv_probes import build_dv_probe

RESULT_FILENAME = "results_accuracy_error_replace.json"
EXPERTS = ("strong", "weak")
SEEDS = (42, 43, 44)
SIGNED_TARGET = "signed_accuracy_gain"
BINARY_TARGET = "binary_expert_improves"


def signed_accuracy_target(probe: np.ndarray, expert: np.ndarray, labels: np.ndarray) -> np.ndarray:
    probe_correct = (probe >= 0.5) == labels
    expert_correct = (expert >= 0.5) == labels
    return expert_correct.astype(np.float32) - probe_correct.astype(np.float32)


def verify_expert_scores(config, manifest: dict, reference, data_dir: Path) -> None:
    """Verify the row order against whole-file expert caches for both splits."""
    scores_by_split = {}
    for split in ("dev", "test"):
        per_source = {}
        for source in config.mixed_datasets["sources"]:
            path = source[split]
            scores = _load_local_cache(
                config.baseline_model_name, normalize_dataset_key(path), Path(config.cache_root) / "baseline_cache"
            )
            if scores is None:
                raise FileNotFoundError(f"Missing expert predictions for {path}")
            per_source[str(Path(path).relative_to(data_dir))] = scores
        scores_by_split[split] = np.asarray([per_source[path][index] for path, index in manifest[split]])
    for split, scores in scores_by_split.items():
        np.testing.assert_array_equal(scores, reference[f"{split}_expert"])


def fit_seed(
    configs: list,
    reference_root: Path,
    output_dir: Path,
    data_dir: Path,
    *,
    check_only: bool,
    training_target: str = SIGNED_TARGET,
) -> None:
    reference_arrays = {}
    manifest = None
    for config in configs:
        relative = Path(config.expert_name) / config.cell_name / f"seed_{config.seed}"
        reference_cell = reference_root / relative
        metadata = json.loads((reference_cell / "metadata.json").read_text())["config"]
        for key in (
            "seed",
            "dv_probe",
            "baseline_model_name",
            "activations_model_name",
            "activations_layer",
            "calib_fraction",
            "pareto_split_proportion",
            "tau_steps",
            "n_alpha_steps",
            "n_k_steps",
            "batch_size",
            "guarantee_probability",
            "pareto_testing",
        ):
            if getattr(config, key) != metadata[key]:
                raise ValueError(f"{relative}: {key} differs from the archived experiment")
        with np.load(reference_cell / "scores.npz") as reference:
            current = make_manifest(config, reference, data_dir)
            verify_expert_scores(config, current, reference, data_dir)
            reference_arrays[config.expert_name] = dict(reference)
        if manifest is not None and current != manifest:
            raise ValueError(f"Seed {config.seed} has different rows across experts")
        manifest = current
        logging.info(
            "%s seed %d: verified archived labels, expert scores and row order", config.expert_name, config.seed
        )
    if check_only:
        return

    anchor = configs[0]
    dev, _ = _load_mixed_split(anchor, "dev", {"raw"})
    test, _ = _load_mixed_split(anchor, "test", {"raw"})
    for config in configs:
        relative = Path(config.expert_name) / config.cell_name / f"seed_{config.seed}"
        arrays = reference_arrays[config.expert_name]
        np.testing.assert_array_equal(dev.labels_numpy(), arrays["dev_labels"])
        np.testing.assert_array_equal(test.labels_numpy(), arrays["test_labels"])
        np.testing.assert_array_equal(test.other_fields["group"], arrays["test_groups"])
        signed_gain = signed_accuracy_target(arrays["dev_probe"], arrays["dev_expert"], arrays["dev_labels"])
        logging.info(
            "Fitting %s seed %d: %d fixes, %d neutral, %d breaks",
            config.expert_name,
            config.seed,
            np.sum(signed_gain == 1),
            np.sum(signed_gain == 0),
            np.sum(signed_gain == -1),
        )
        if training_target == BINARY_TARGET:
            targets = (signed_gain > 0).astype(np.float32)
            target_key = "dev_binary_target"
        else:
            targets = signed_gain
            target_key = "dev_signed_target"
        probe = build_dv_probe(_spec_with_seed(config.dv_probe, config.seed))
        probe.fit(dev, targets)
        dev_dv, test_dv = probe.predict(dev), probe.predict(test)
        if not (np.isfinite(dev_dv).all() and np.isfinite(test_dv).all()):
            raise ValueError(f"Non-finite DV scores for {relative}")
        arrays.update(dev_dv=dev_dv, test_dv=test_dv)
        arrays[target_key] = targets
        config.dv_training_target = training_target
        config.reference_scores = str(reference_root / relative / "scores.npz")
        cell = output_dir / relative
        save_cell(config, arrays, cell)
        (cell / "rows.json").write_text(json.dumps(manifest, indent=2) + "\n")


def fit(args) -> None:
    data_dir = args.data_dir.resolve()
    os.environ["DATA_DIR"] = str(data_dir)
    configs = [config for config in build_runs(PAPER_CONFIG) if config.cell_name == "attention_attention"]
    for config in configs:
        config.rebuttal_variant = "binary_dv" if args.target == BINARY_TARGET else "signed_dv"
        config.local_only = True
        config.use_modal = False
        config.cache_root = str(args.cache_root.resolve())
    for seed in SEEDS:
        fit_seed(
            [config for config in configs if config.seed == seed],
            args.reference_root.resolve(),
            args.output_dir,
            data_dir,
            check_only=args.check_only,
            training_target=args.target,
        )


def evaluate(reference_root: Path, output_dir: Path) -> None:
    from probe_ablation_analysis import evaluate_artifact

    comparisons = []
    for expert in EXPERTS:
        for seed in SEEDS:
            relative = Path(expert) / "attention_attention" / f"seed_{seed}"
            cell = output_dir / relative
            reference_cell = reference_root / relative
            with np.load(cell / "scores.npz") as new, np.load(reference_cell / "scores.npz") as old:
                for key in old.files:
                    if key not in ("test_dv", "dev_dv"):
                        np.testing.assert_array_equal(new[key], old[key])
            new_result = evaluate_artifact(
                cell / "scores.npz",
                opt_risk="accuracy_error",
                merge_strategy="replace",
                results_filename=RESULT_FILENAME,
                write_cell_figure=False,
            )
            original_result = json.loads((reference_cell / RESULT_FILENAME).read_text())
            for section, method in (("ltt", "Unc. calibrated"), ("topk", "Unc. top-k"), ("topk", "Oracle top-k")):
                old = original_result[section]
                new = new_result[section]
                if section == "topk":
                    old, new = old["signals"], new["signals"]
                if old[method] != new[method]:
                    raise ValueError(f"{relative}: unchanged comparator {method} differs from its archive")
            comparisons.append({"expert": expert, "seed": seed, "signed": new_result, "original": original_result})
    (output_dir / "paired_accuracy_curves.json").write_text(json.dumps(comparisons, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit")
    training.add_argument("--data-dir", type=Path, required=True)
    training.add_argument("--cache-root", type=Path, required=True)
    training.add_argument("--check-only", action="store_true")
    training.add_argument("--target", choices=(SIGNED_TARGET, BINARY_TARGET), default=SIGNED_TARGET)
    commands.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "fit":
        fit(args)
    else:
        evaluate(args.reference_root, args.output_dir)


if __name__ == "__main__":
    main()
