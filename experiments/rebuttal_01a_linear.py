"""Repeat 01A with a shared mean-pooled logistic safety probe."""

import argparse
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from probe_ablation import _load_mixed_split, _spec_with_seed, continuous_delegation_value, save_cell
from probe_ablation_sweep import build_runs
from rebuttal_01a import PAPER_CONFIG, make_manifest
from rebuttal_signed_dv import SEEDS, verify_expert_scores

from reliable_monitoring.dv_probes import build_dv_probe
from reliable_monitoring.probes import build_probe


def fit_seed(configs, linear_spec, ridge_spec, reference_root, output_dir, data_dir):
    reference = {}
    for config in configs:
        cell = reference_root / config.expert_name / "attention_attention" / f"seed_{config.seed}"
        with np.load(cell / "scores.npz") as arrays:
            manifest = make_manifest(config, arrays, data_dir)
            archived = json.loads((cell / "rows.json").read_text())
            if json.loads(json.dumps(manifest)) != archived:
                raise ValueError(f"{cell}: row order or splits differ from 01A")
            verify_expert_scores(config, manifest, arrays, data_dir)
            reference[config.expert_name] = dict(arrays)
        config.reference_scores = str(cell / "scores.npz")

    anchor = configs[0]
    dev, dev_expert = _load_mixed_split(anchor, "dev", {"raw", "mean"})
    test, test_expert = _load_mixed_split(anchor, "test", {"raw", "mean"})
    np.testing.assert_array_equal(dev_expert, reference[anchor.expert_name]["dev_expert"])
    np.testing.assert_array_equal(test_expert, reference[anchor.expert_name]["test_expert"])
    for arrays in reference.values():
        np.testing.assert_array_equal(dev.labels_numpy(), arrays["dev_labels"])
        np.testing.assert_array_equal(test.labels_numpy(), arrays["test_labels"])
        np.testing.assert_array_equal(test.other_fields["group"], arrays["test_groups"])

    safety = build_probe(_spec_with_seed(linear_spec, anchor.seed))
    logging.info("Seed %d: fitting shared linear safety probe on %d rows", anchor.seed, len(dev))
    safety.fit(dev)
    dev_probe = safety.predict(dev)
    test_probe = safety.predict(test)

    for config in configs:
        arrays = reference[config.expert_name]
        dev_value = continuous_delegation_value(dev_probe, arrays["dev_expert"], arrays["dev_labels"])
        test_value = continuous_delegation_value(test_probe, arrays["test_expert"], arrays["test_labels"])
        for cell, dv_spec in (
            ("mean_attention", config.dv_probe),
            ("mean_ridge", ridge_spec),
        ):
            logging.info("Fitting %s %s seed %d", config.expert_name, cell, config.seed)
            router = build_dv_probe(_spec_with_seed(dv_spec, config.seed), safety_probe=safety)
            router.fit(dev, dev_value)
            scores = {
                **arrays,
                "dev_probe": dev_probe,
                "test_probe": test_probe,
                "dev_value": dev_value,
                "test_value": test_value,
                "dev_dv": router.predict(dev),
                "test_dv": router.predict(test),
            }
            for key in ("dev_probe", "test_probe", "dev_dv", "test_dv"):
                if not np.isfinite(scores[key]).all():
                    raise ValueError(f"{cell}/{config.expert_name}/{config.seed}: non-finite {key}")
            variant = SimpleNamespace(**vars(config))
            variant.cell_name = cell
            variant.probe = linear_spec
            variant.dv_probe = dv_spec
            destination = output_dir / config.expert_name / cell / f"seed_{config.seed}"
            save_cell(variant, scores, destination)
            (destination / "rows.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True, help="Saved 01A attention results")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    os.environ["DATA_DIR"] = str(data_dir)
    runs = build_runs(PAPER_CONFIG)
    linear = next(config for config in runs if config.cell_name == "mean_ridge")
    configs = [config for config in runs if config.cell_name == "attention_attention"]
    for config in configs:
        config.rebuttal_variant = "01a_linear"
        config.train_safety_on_dev = True
        config.local_only = True
        config.use_modal = False
        config.cache_root = str(args.cache_root.resolve())

    for seed in SEEDS:
        fit_seed(
            [config for config in configs if config.seed == seed],
            linear.probe,
            linear.dv_probe,
            args.reference_root.resolve(),
            args.output_dir,
            data_dir,
        )


if __name__ == "__main__":
    main()
