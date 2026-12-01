"""Train the in-domain probes for rebuttal experiments 01A and 01B."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
from dv_ltt_cascade import pareto_ht_opt_split, split_calib_eval
from models_under_pressure.interfaces.dataset import LabelledDataset
from probe_ablation import _source_indices, compute_cell, save_cell
from probe_ablation_sweep import build_runs
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_CONFIG = REPO_ROOT / "experiments/configs/probe_ablation.yaml"


def make_manifest(config, reference, data_dir: Path) -> dict:
    manifest = {}
    for split, expected_size in (("dev", 1380), ("test", 1586)):
        rows, labels, groups = [], [], []
        for source in config.mixed_datasets["sources"]:
            path = Path(source[split])
            dataset = LabelledDataset.load_from(path)
            indices = _source_indices(len(dataset), config.mixed_datasets["balance_strategy"], config.seed)
            rows.extend((str(path.relative_to(data_dir)), int(index)) for index in indices)
            labels.extend(dataset.labels_numpy()[indices])
            groups.extend([source["group"]] * len(indices))
        if len(rows) != expected_size or not np.array_equal(labels, reference[f"{split}_labels"]):
            raise ValueError(f"Seed {config.seed} {split} rows do not match the archived labels")
        if split == "test" and not np.array_equal(groups, reference["test_groups"]):
            raise ValueError(f"Seed {config.seed} test rows do not match the archived source order")
        manifest[split] = rows
        if split == "dev" and config.rebuttal_variant == "01b":
            strata = [f"{group}:{label}" for group, label in zip(groups, labels, strict=True)]
            safety, dv = train_test_split(
                np.arange(len(rows)), test_size=460, random_state=config.seed, stratify=strata
            )
            manifest["safety_dev"] = sorted(safety.tolist())
            manifest["dv_dev"] = sorted(dv.tolist())

    (calibration,), (evaluation,) = split_calib_eval(
        np.arange(len(manifest["test"])), calib_fraction=config.calib_fraction, seed=config.seed
    )
    testing, optimisation = pareto_ht_opt_split(len(calibration), config.pareto_split_proportion, config.seed)
    manifest.update(
        calibration=calibration.tolist(),
        evaluation=evaluation.tolist(),
        optimisation=calibration[optimisation].tolist(),
        hypothesis_testing=calibration[testing].tolist(),
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("01a", "01b"), default="01a")
    parser.add_argument("--cell", choices=("attention_attention", "mean_ridge"), default="attention_attention")
    parser.add_argument(
        "--check-only", action="store_true", help="Validate rows against the reference without training"
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    os.environ["DATA_DIR"] = str(data_dir)
    configs = [config for config in build_runs(PAPER_CONFIG) if config.cell_name == args.cell]
    manifests = {}
    for config in configs:
        suffix = Path(config.expert_name) / "attention_attention" / f"seed_{config.seed}"
        config.rebuttal_variant = args.variant
        config.train_safety_on_dev = True
        config.local_only = True
        config.use_modal = False
        config.cache_root = str(args.cache_root.resolve())
        config.reference_scores = str((args.reference_root / suffix / "scores.npz").resolve())
        with np.load(config.reference_scores) as reference:
            manifest = make_manifest(config, reference, data_dir)
        if args.variant == "01b" and args.cell == "mean_ridge":
            archived = json.loads(Path(config.reference_scores).with_name("rows.json").read_text())
            if json.loads(json.dumps(manifest)) != archived:
                raise ValueError(f"01B linear requires the archived 920/460 partitions and evaluation rows: {suffix}")
        if manifests.setdefault(config.seed, manifest) != manifest:
            raise ValueError(f"Seed {config.seed} uses different rows for the two experts")
        logging.info("%s seed %d: verified dev/test row order against the archive", config.expert_name, config.seed)
    if args.check_only:
        return

    for config in configs:
        suffix = Path(config.expert_name) / config.cell_name / f"seed_{config.seed}"
        logging.info("Training %s %s seed %d", args.variant.upper(), config.expert_name, config.seed)
        manifest = manifests[config.seed]
        arrays = compute_cell(
            config, safety_dev_indices=manifest.get("safety_dev"), dv_dev_indices=manifest.get("dv_dev")
        )
        with np.load(config.reference_scores) as reference:
            for key in ("dev_labels", "test_labels", "test_groups", "dev_expert", "test_expert"):
                if not np.array_equal(arrays[key], reference[key]):
                    raise ValueError(f"{suffix}: {key} does not match the archive")
        cell_dir = args.output_dir / suffix
        save_cell(config, arrays, cell_dir)
        (cell_dir / "rows.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
