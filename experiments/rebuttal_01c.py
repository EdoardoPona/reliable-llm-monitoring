"""Run the synthetic-only matched-label experiment for the AISTATS rebuttal."""

from __future__ import annotations

import argparse
import json
import logging
import os
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch
from activation_registry import compute_or_fetch_activations
from baseline_registry import _load_local_cache, normalize_dataset_key
from models_under_pressure.baselines.continuation import LikelihoodContinuationBaseline, likelihood_continuation_prompts
from models_under_pressure.experiments.monitoring_cascade import get_abbreviated_model_name, get_model_baseline_prompt
from models_under_pressure.interfaces.dataset import LabelledDataset
from models_under_pressure.model import LLMModel
from probe_ablation import (
    _activation_kinds,
    _attach_activations,
    _load_mixed_split,
    _pad_raw,
    _spec_with_seed,
    continuous_delegation_value,
    save_cell,
)
from probe_ablation_sweep import build_runs
from rebuttal_01a import PAPER_CONFIG, make_manifest
from sklearn.model_selection import train_test_split
from transformers import BitsAndBytesConfig

from reliable_monitoring.cascade import run_llm_baseline
from reliable_monitoring.dv_probes import build_dv_probe
from reliable_monitoring.probes import build_probe


def synthetic_manifest(train: Path, dv: Path, data_dir: Path) -> dict:
    files = []
    identity_fields = ("inputs", "ids", "pair_id")
    identities = []
    for path, expected, count in ((train, 8000, 4000), (dv, 2000, 1000)):
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if len(records) != expected:
            raise ValueError(f"Expected {expected} rows in {path}; found {len(records)}")
        identities.append([set(record[key] for record in records) for key in identity_fields])
        indices, _ = train_test_split(
            np.arange(len(records)), train_size=count, random_state=42, stratify=[row["labels"] for row in records]
        )
        with path.open("rb") as stream:
            files.append(
                {
                    "file": str(path.relative_to(data_dir)),
                    "sha256": file_digest(stream, "sha256").hexdigest(),
                    "indices": sorted(indices.tolist()),
                }
            )
    for key, first, second in zip(identity_fields, *identities, strict=True):
        if first & second:
            raise ValueError(f"Synthetic safety and DV sets share {key}")
    return {"ctd_safety": files[0], "ctd_dv": files[1], "uncertainty_safety": files}


def load_synthetic_activations(config, path: Path, dataset, cache_dir: Path, *, local_only: bool) -> np.ndarray:
    return compute_or_fetch_activations(
        model_name=config.activations_model_name,
        layer=config.activations_layer,
        reduction="raw",
        dataset=dataset,
        dataset_path=str(path),
        local=True,
        batch_size=config.activation_batch_size,
        local_cache_dir=cache_dir,
        local_only=local_only,
        sync_clearml_on_local_hit=False,
        use_clearml_cache=False,
    )


def synthetic_expert_scores(config, dataset, output_dir: Path) -> np.ndarray:
    path = output_dir / f"synthetic-dv-expert-{config.expert_name}.npy"
    if path.exists():
        scores = np.load(path)
    else:
        logging.info("Scoring synthetic DV inputs with %s", config.baseline_model_name)
        if config.expert_name == "strong":
            scores = score_with_archived_gemma_recipe(config, dataset)
        else:
            scores = run_llm_baseline(
                config.baseline_model_name,
                dataset,
                baseline_batch_size=config.baseline_batch_size,
                local=True,
                suppress_progress=False,
            )
        np.save(path, scores)
    if scores.shape != (len(dataset),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Invalid synthetic DV scores for {config.baseline_model_name}")
    return scores


def score_with_archived_gemma_recipe(config, dataset) -> np.ndarray:
    """Use the NF4 settings in the paper's historical Gemma precompute code."""
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )
    model = LLMModel.load(config.baseline_model_name, model_kwargs={"quantization_config": quantization})
    prompt_key = get_model_baseline_prompt(get_abbreviated_model_name(config.baseline_model_name))
    scorer = LikelihoodContinuationBaseline(model, prompt_config=likelihood_continuation_prompts[prompt_key])

    anchor_path = config.mixed_datasets["sources"][0]["dev"]
    anchor_scores = _load_local_cache(
        config.baseline_model_name, normalize_dataset_key(anchor_path), Path(config.cache_root) / "baseline_cache"
    )
    if anchor_scores is None:
        raise ValueError("Archived Gemma anchor scores are required")
    anchor = LabelledDataset.load_from(Path(anchor_path))[:32]
    rerun = np.asarray(scorer.likelihood_classify_dataset(anchor, batch_size=4).other_fields["high_stakes_score"])
    differences = abs(rerun - anchor_scores[: len(anchor)])
    logging.info("Gemma anchor check: mean absolute difference %.5f, max %.5f", differences.mean(), differences.max())
    if differences.mean() > 0.05:
        raise ValueError("Gemma scores materially differ from the archived score check; inspect the inference setup")
    return np.asarray(scorer.likelihood_classify_dataset(dataset, batch_size=4).other_fields["high_stakes_score"])


def run_seed(configs, training_sets, synthetic_scores, manifests, output_dir: Path) -> None:
    config = configs[0]
    test, cached_expert = _load_mixed_split(config, "test", _activation_kinds(config.probe, config.dv_probe))
    test_labels = test.labels_numpy()
    test_groups = np.asarray(test.other_fields["group"])
    with np.load(config.reference_scores) as reference:
        np.testing.assert_array_equal(cached_expert, reference["test_expert"])
        np.testing.assert_array_equal(test_labels, reference["test_labels"])
        np.testing.assert_array_equal(test_groups, reference["test_groups"])

    train, dv, full_train = training_sets
    safety_spec = _spec_with_seed(config.probe, config.seed)
    ctd_probe = build_probe(safety_spec)
    logging.info("Seed %d: fitting CTD safety on %d synthetic rows", config.seed, len(train))
    ctd_probe.fit(train)
    dev_probe = ctd_probe.predict(dv)
    test_probe = ctd_probe.predict(test)

    full_probe = build_probe(safety_spec)
    logging.info("Seed %d: fitting uncertainty safety on %d synthetic rows", config.seed, len(full_train))
    full_probe.fit(full_train)
    uncertainty_test_probe = full_probe.predict(test)

    dev_labels = dv.labels_numpy()
    for expert_config in configs:
        logging.info(
            "Seed %d: fitting %s DV on %d separate synthetic rows", config.seed, expert_config.expert_name, len(dv)
        )
        dev_expert = synthetic_scores[expert_config.expert_name]
        dev_value = continuous_delegation_value(dev_probe, dev_expert, dev_labels)
        dv_probe = build_dv_probe(_spec_with_seed(expert_config.dv_probe, config.seed), safety_probe=ctd_probe)
        dv_probe.fit(dv, dev_value)
        with np.load(expert_config.reference_scores) as reference:
            np.testing.assert_array_equal(test_labels, reference["test_labels"])
            np.testing.assert_array_equal(test_groups, reference["test_groups"])
            test_expert = reference["test_expert"]

        arrays = {
            "dev_probe": dev_probe,
            "dev_expert": dev_expert,
            "dev_labels": dev_labels,
            "dev_value": dev_value,
            "dev_dv": dv_probe.predict(dv),
            "test_probe": test_probe,
            "uncertainty_test_probe": uncertainty_test_probe,
            "test_expert": test_expert,
            "test_labels": test_labels,
            "test_value": continuous_delegation_value(test_probe, test_expert, test_labels),
            "test_dv": dv_probe.predict(test),
            "test_groups": test_groups,
        }
        if not all(np.isfinite(arrays[key]).all() for key in ("test_probe", "uncertainty_test_probe", "test_dv")):
            raise ValueError(f"Non-finite predictions for seed {config.seed}, {expert_config.expert_name}")
        cell = output_dir / expert_config.expert_name / config.cell_name / f"seed_{config.seed}"
        save_cell(expert_config, arrays, cell)
        (cell / "rows.json").write_text(json.dumps(manifests[config.seed], indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    os.environ["DATA_DIR"] = str(data_dir)
    train_path = data_dir / "training/prompts_4x/train.jsonl"
    dv_path = data_dir / "training/prompts_4x/test.jsonl"
    synthetic = synthetic_manifest(train_path, dv_path, data_dir)
    configs = [config for config in build_runs(PAPER_CONFIG) if config.cell_name == "attention_attention"]
    manifests = {}
    for config in configs:
        config.rebuttal_variant = "01c"
        config.local_only = True
        config.use_modal = False
        config.cache_root = str(args.cache_root.resolve())
        cell = Path(config.expert_name) / config.cell_name / f"seed_{config.seed}"
        config.reference_scores = str((args.reference_root / cell / "scores.npz").resolve())
        with np.load(config.reference_scores) as reference:
            manifest = make_manifest(config, reference, data_dir)
        del manifest["dev"]
        manifest["synthetic_training"] = synthetic
        if manifests.setdefault(config.seed, manifest) != manifest:
            raise ValueError(f"Expert evaluation rows differ in seed {config.seed}")
        logging.info("Verified synthetic disjointness and %s seed %d reference rows", config.expert_name, config.seed)
    if args.check_only:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_pool = LabelledDataset.load_from(train_path)
    safety_indices = synthetic["ctd_safety"]["indices"]
    train_labels = train_pool[safety_indices]
    dv_labels = LabelledDataset.load_from(dv_path)[synthetic["ctd_dv"]["indices"]]
    config = configs[0]
    raw_dv = load_synthetic_activations(
        config, dv_path, dv_labels, args.output_dir / "activation_cache", local_only=False
    )
    first_seed = [current for current in configs if current.seed == config.seed]
    synthetic_scores = {
        current.expert_name: synthetic_expert_scores(current, dv_labels, args.output_dir) for current in first_seed
    }
    raw_train = load_synthetic_activations(
        config, train_path, train_pool, args.cache_root / "activation_cache", local_only=True
    )[safety_indices]
    full_labels = LabelledDataset.concatenate([train_labels, dv_labels], col_conflict="intersection")
    full_raw = np.concatenate(_pad_raw([raw_train, raw_dv]), axis=0)
    training_sets = (
        _attach_activations(train_labels, {"raw": raw_train}),
        _attach_activations(dv_labels, {"raw": raw_dv}),
        _attach_activations(full_labels, {"raw": full_raw}),
    )
    for seed in manifests:
        run_seed(
            [config for config in configs if config.seed == seed],
            training_sets,
            synthetic_scores,
            manifests,
            args.output_dir,
        )


if __name__ == "__main__":
    main()
