"""Train and evaluate a probe-error router on the original paper's cached attention runs."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
from probe_ablation import _load_mixed_split, _spec_with_seed, save_cell
from probe_ablation_sweep import build_runs
from rebuttal_01a import PAPER_CONFIG, make_manifest
from rebuttal_signed_dv import EXPERTS, SEEDS
from rebuttal_signed_dv import fit_seed as verify_reference_seed

from reliable_monitoring.dv_probes import build_dv_probe


def soft_probe_error(probe_scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.where(labels == 1, 1.0 - probe_scores, probe_scores).astype(np.float32)


def fit(args) -> None:
    data_dir = args.data_dir.resolve()
    reference_root = args.reference_root.resolve()
    os.environ["DATA_DIR"] = str(data_dir)
    runs = [config for config in build_runs(PAPER_CONFIG) if config.cell_name == "attention_attention"]
    for config in runs:
        config.rebuttal_variant = "probe_error"
        config.local_only = True
        config.use_modal = False
        config.cache_root = str(args.cache_root.resolve())

    for seed in SEEDS:
        configs = [config for config in runs if config.seed == seed]
        verify_reference_seed(configs, reference_root, args.output_dir, data_dir, check_only=True)
        references = {}
        for config in configs:
            relative = Path(config.expert_name) / config.cell_name / f"seed_{seed}"
            config.reference_scores = str(reference_root / relative / "scores.npz")
            with np.load(config.reference_scores) as scores:
                references[config.expert_name] = dict(scores)
        anchor = configs[0]
        arrays = references[anchor.expert_name]
        for other in references.values():
            for key in ("dev_probe", "dev_labels", "test_probe", "test_labels", "test_groups"):
                np.testing.assert_array_equal(arrays[key], other[key])
        if args.check_only:
            continue

        manifest = make_manifest(anchor, arrays, data_dir)
        dev, _ = _load_mixed_split(anchor, "dev", {"raw"})
        test, _ = _load_mixed_split(anchor, "test", {"raw"})
        np.testing.assert_array_equal(dev.labels_numpy(), arrays["dev_labels"])
        np.testing.assert_array_equal(test.labels_numpy(), arrays["test_labels"])
        np.testing.assert_array_equal(test.other_fields["group"], arrays["test_groups"])
        targets = soft_probe_error(arrays["dev_probe"], arrays["dev_labels"])
        logging.info("Fitting shared probe-error router for seed %d on %d rows", seed, len(targets))
        router = build_dv_probe(_spec_with_seed(anchor.dv_probe, seed))
        router.fit(dev, targets)
        dev_scores, test_scores = router.predict(dev), router.predict(test)
        if not (np.isfinite(dev_scores).all() and np.isfinite(test_scores).all()):
            raise ValueError(f"Non-finite scores for seed {seed}")

        for config in configs:
            config.dv_training_target = "soft_probe_error"
            scores = references[config.expert_name]
            scores.update(dev_dv=dev_scores, test_dv=test_scores, dev_probe_error_target=targets)
            cell = args.output_dir / config.expert_name / config.cell_name / f"seed_{seed}"
            save_cell(config, scores, cell)
            (cell / "rows.json").write_text(json.dumps(manifest, indent=2) + "\n")


def evaluate(reference_root: Path, output_dir: Path) -> None:
    from probe_ablation_analysis import PANEL_OPT_RISKS, evaluate_artifact

    pairs = []
    for seed in SEEDS:
        suffix = Path("attention_attention") / f"seed_{seed}" / "scores.npz"
        with np.load(output_dir / "strong" / suffix) as strong, np.load(output_dir / "weak" / suffix) as weak:
            for key in ("dev_dv", "test_dv", "dev_probe_error_target"):
                np.testing.assert_array_equal(strong[key], weak[key])
    for expert in EXPERTS:
        for seed in SEEDS:
            relative = Path(expert) / "attention_attention" / f"seed_{seed}"
            artifact = output_dir / relative / "scores.npz"
            reference = reference_root / relative
            with np.load(artifact) as new, np.load(reference / "scores.npz") as old:
                for key in old.files:
                    if key not in ("test_dv", "dev_dv"):
                        np.testing.assert_array_equal(new[key], old[key])
            for risk in PANEL_OPT_RISKS:
                filename = f"results_{risk}_replace.json"
                new = evaluate_artifact(
                    artifact,
                    opt_risk=risk,
                    merge_strategy="replace",
                    results_filename=filename,
                    write_cell_figure=False,
                )
                old = json.loads((reference / filename).read_text())
                if old["ltt"]["Unc. calibrated"] != new["ltt"]["Unc. calibrated"]:
                    raise ValueError(f"{relative}: calibrated uncertainty differs from the archive")
                for method in ("Unc. top-k", "Oracle top-k"):
                    if old["topk"]["signals"][method] != new["topk"]["signals"][method]:
                        raise ValueError(f"{relative}: {method} differs from the archive")
                pairs.append({"expert": expert, "seed": seed, "risk": risk, "dv": old, "probe_error": new})
    (output_dir / "paired_curves.json").write_text(json.dumps(pairs, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit")
    training.add_argument("--data-dir", type=Path, required=True)
    training.add_argument("--cache-root", type=Path, required=True)
    training.add_argument("--check-only", action="store_true")
    commands.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "fit":
        fit(args)
    else:
        evaluate(args.reference_root, args.output_dir)


if __name__ == "__main__":
    main()
