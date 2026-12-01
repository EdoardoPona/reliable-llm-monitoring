"""Fit a DV router on out-of-fold safety predictions, paired with its 01A architecture."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from probe_ablation import _activation_kinds, _load_mixed_split, _spec_with_seed, continuous_delegation_value, save_cell
from rebuttal_01a import make_manifest
from rebuttal_signed_dv import EXPERTS, SEEDS, verify_expert_scores
from sklearn.model_selection import StratifiedKFold

from reliable_monitoring.dv_probes import build_dv_probe
from reliable_monitoring.probes import build_probe


def out_of_fold_scores(dev, config, score_dtype):
    labels = dev.labels_numpy()
    strata = [f"{group}:{label}" for group, label in zip(dev.other_fields["group"], labels, strict=True)]
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.seed)
    scores = np.full(len(dev), np.nan, dtype=score_dtype)
    folds = np.full(len(dev), -1, dtype=int)
    for fold, (train, holdout) in enumerate(splitter.split(labels, strata)):
        if (len(train), len(holdout)) != (1104, 276) or np.intersect1d(train, holdout).size:
            raise ValueError("Unexpected five-fold partition")
        if np.any(folds[holdout] != -1):
            raise ValueError("A development example appears in two holdouts")
        safety = build_probe(_spec_with_seed(config.probe, config.seed))
        safety.fit(dev[train.tolist()])
        scores[holdout] = safety.predict(dev[holdout.tolist()])
        folds[holdout] = fold
        print(f"Seed {config.seed}: scored fold {fold + 1}/5", flush=True)
    if not np.isfinite(scores).all() or np.any(folds < 0):
        raise ValueError("Missing out-of-fold predictions")
    return scores, folds


def fit_seed(args, seed):
    configs, references = {}, {}
    manifest = None
    cell_name, types = {
        "linear": ("mean_ridge", ("mean_logreg", "ridge")),
        "attention": ("attention_attention", ("attention", "attention")),
    }[args.architecture]
    for expert in EXPERTS:
        cell = args.reference_root / expert / cell_name / f"seed_{seed}"
        config = SimpleNamespace(**json.loads((cell / "metadata.json").read_text())["config"])
        if (config.probe["type"], config.dv_probe["type"]) != types:
            raise ValueError(f"Unexpected architecture in {cell}")
        config.cache_root = str(args.cache_root.resolve())
        config.reference_scores = str((cell / "scores.npz").resolve())
        config.rebuttal_variant = f"fivefold_{args.architecture}"
        config.dv_training_target = "out_of_fold_probability_gain"
        with np.load(cell / "scores.npz") as saved:
            references[expert] = dict(saved)
        archived = json.loads((cell / "rows.json").read_text())
        current = make_manifest(config, references[expert], args.data_dir)
        if json.loads(json.dumps(current)) != archived or (manifest is not None and manifest != archived):
            raise ValueError(f"Reference row mismatch for {cell}")
        verify_expert_scores(config, archived, references[expert], args.data_dir)
        manifest = archived
        configs[expert] = config

    anchor = configs[EXPERTS[0]]
    kinds = _activation_kinds(anchor.probe, anchor.dv_probe)
    dev, _ = _load_mixed_split(anchor, "dev", kinds)
    cross_scores, folds = out_of_fold_scores(dev, anchor, references[EXPERTS[0]]["dev_probe"].dtype)
    test, _ = _load_mixed_split(anchor, "test", kinds)
    for expert, config in configs.items():
        arrays = references[expert]
        np.testing.assert_array_equal(dev.labels_numpy(), arrays["dev_labels"])
        np.testing.assert_array_equal(test.labels_numpy(), arrays["test_labels"])
        np.testing.assert_array_equal(test.other_fields["group"], arrays["test_groups"])
        targets = continuous_delegation_value(cross_scores, arrays["dev_expert"], arrays["dev_labels"])
        router = build_dv_probe(_spec_with_seed(config.dv_probe, seed))
        router.fit(dev, targets)
        scores = dict(
            arrays,
            dev_probe_oof=cross_scores,
            dev_fold=folds,
            dev_value_oof=targets,
            dev_dv=router.predict(dev),
            test_dv=router.predict(test),
        )
        if not np.isfinite(scores["dev_dv"]).all() or not np.isfinite(scores["test_dv"]).all():
            raise ValueError(f"Nonfinite DV predictions for {expert} seed {seed}")
        destination = args.output_dir / expert / config.cell_name / f"seed_{seed}"
        save_cell(config, scores, destination)
        (destination / "rows.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Seed {seed}: 1,380 out-of-fold targets per expert, two fitted routers", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("linear", "attention"), default="linear")
    for argument in ("reference-root", "output-dir", "data-dir", "cache-root"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    args.data_dir = args.data_dir.resolve()
    os.environ["DATA_DIR"] = str(args.data_dir)
    for seed in SEEDS:
        fit_seed(args, seed)


if __name__ == "__main__":
    main()
