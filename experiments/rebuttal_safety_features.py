"""Add safety probability and probability uncertainty to the attention DV head."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from probe_ablation import _load_mixed_split, _spec_with_seed, save_cell
from rebuttal_01a import make_manifest
from rebuttal_signed_dv import EXPERTS, SEEDS, verify_expert_scores
from torch import nn

from reliable_monitoring.dv_probes import _DV_MODULES, TorchDVProbe, build_dv_probe, register_dv_probe
from reliable_monitoring.probes import AttentionProbeModule


class SafetyFeatureAttentionModule(AttentionProbeModule):
    """Keep token attention on the original activations and add two scalar terms."""

    def __init__(self, embed_dim):
        super().__init__(embed_dim - 2)
        self.safety_weights = nn.Parameter(torch.zeros(2))

    def forward(self, x, mask):
        prediction = super().forward(x[..., :-2], mask)
        return prediction + (x[:, 0, -2:] * self.safety_weights).sum(dim=-1)


_DV_MODULES["attention_safety_features"] = SafetyFeatureAttentionModule
register_dv_probe("attention_safety_features")(
    lambda **kwargs: TorchDVProbe(architecture="attention_safety_features", **kwargs)
)


def add_safety_features(dataset, probabilities):
    raw = np.asarray(dataset.other_fields["activations"])
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(dataset),) or not np.isfinite(probabilities).all():
        raise ValueError("Missing safety probabilities")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Safety probability outside [0, 1]")
    features = np.column_stack((probabilities, 4 * probabilities * (1 - probabilities)))
    # Store scalar inputs beside each token so the existing batch loader carries
    # them with their example. Attention reads only the original channels.
    packed = np.empty((*raw.shape[:-1], raw.shape[-1] + 2), dtype=raw.dtype)
    packed[..., :-2] = raw
    packed[..., -2:] = features[:, None, :]
    return dataset.assign(activations=packed)


def read_reference(root, expert, seed, data_dir, cache_root):
    cell = root / expert / "attention_attention" / f"seed_{seed}"
    config = SimpleNamespace(**json.loads((cell / "metadata.json").read_text())["config"])
    if (config.probe["type"], config.dv_probe["type"]) != ("attention", "attention"):
        raise ValueError(f"Unexpected reference architectures in {cell}")
    config.cache_root = str(cache_root.resolve())
    config.local_only = True
    config.use_modal = False
    config.rebuttal_variant = "safety_features"
    with np.load(cell / "scores.npz") as saved:
        arrays = dict(saved)
    manifest = json.loads(json.dumps(make_manifest(config, arrays, data_dir)))
    if (cell / "rows.json").exists() and manifest != json.loads((cell / "rows.json").read_text()):
        raise ValueError(f"Reference manifest differs for {cell}")
    verify_expert_scores(config, manifest, arrays, data_dir)
    return config, arrays, manifest, cell


def fit_seed(args, seed):
    references = {
        (setup, expert): read_reference(root, expert, seed, args.data_dir, args.cache_root)
        for setup, root in (("paper", args.paper_reference_root), ("fivefold", args.fivefold_reference_root))
        for expert in EXPERTS
    }
    anchor, anchor_arrays, manifest, _ = references["paper", EXPERTS[0]]
    for config, arrays, rows, _ in references.values():
        if rows != manifest:
            raise ValueError("The two settings use different data rows")
        for key in ("dev_labels", "test_labels", "test_groups"):
            np.testing.assert_array_equal(arrays[key], anchor_arrays[key])
        if config.dv_probe != anchor.dv_probe:
            raise ValueError("The settings use different DV training hyperparameters")
    dev, _ = _load_mixed_split(anchor, "dev", {"raw"})
    test, _ = _load_mixed_split(anchor, "test", {"raw"})
    np.testing.assert_array_equal(dev.labels_numpy(), anchor_arrays["dev_labels"])
    np.testing.assert_array_equal(test.labels_numpy(), anchor_arrays["test_labels"])
    np.testing.assert_array_equal(test.other_fields["group"], anchor_arrays["test_groups"])

    for setup in ("paper", "fivefold"):
        _, first, _, _ = references[setup, EXPERTS[0]]
        feature_key = "dev_probe_oof" if setup == "fivefold" else "dev_probe"
        target_key = "dev_value_oof" if setup == "fivefold" else "dev_value"
        augmented_dev = add_safety_features(dev, first[feature_key])
        augmented_test = add_safety_features(test, first["test_probe"])
        for expert in EXPERTS:
            config, arrays, rows, reference_cell = references[setup, expert]
            for key in (feature_key, "dev_probe", "test_probe"):
                np.testing.assert_array_equal(arrays[key], first[key])
            targets = arrays[target_key]
            positive = arrays["dev_labels"] == 1
            expected = np.where(positive, arrays["dev_expert"], 1 - arrays["dev_expert"]) - np.where(
                positive, arrays[feature_key], 1 - arrays[feature_key]
            )
            np.testing.assert_array_equal(targets, expected)
            config.reference_dv_probe = config.dv_probe
            config.dv_probe = dict(config.dv_probe, type="attention_safety_features")
            config.rebuttal_variant = f"safety_features_{setup}"
            config.dv_input_features = ["safety_probability", "4*p*(1-p)"]
            config.dev_safety_feature_source = feature_key
            config.reference_scores = str((reference_cell / "scores.npz").resolve())
            router = build_dv_probe(_spec_with_seed(config.dv_probe, seed))
            router.fit(augmented_dev, targets)
            dev_dv, test_dv = router.predict(augmented_dev), router.predict(augmented_test)
            if not (np.isfinite(dev_dv).all() and np.isfinite(test_dv).all()):
                raise ValueError(f"Nonfinite router predictions for {setup}/{expert}/{seed}")
            config.safety_feature_weights = router.model.safety_weights.detach().cpu().tolist()
            scores = dict(arrays, dev_dv=dev_dv, test_dv=test_dv)
            cell = args.output_dir / setup / expert / config.cell_name / f"seed_{seed}"
            save_cell(config, scores, cell)
            (cell / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(f"Seed {seed}: {setup}/{expert} completed with weights {config.safety_feature_weights}", flush=True)
        del augmented_dev, augmented_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("paper-reference-root", "fivefold-reference-root", "output-dir", "data-dir", "cache-root"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    args.data_dir = args.data_dir.resolve()
    os.environ["DATA_DIR"] = str(args.data_dir)
    for seed in SEEDS:
        fit_seed(args, seed)


if __name__ == "__main__":
    main()
