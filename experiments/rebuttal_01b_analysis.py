"""Pair 01B's split-dev DV results with 01A's full-dev uncertainty results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from probe_ablation_analysis import PANEL_OPT_RISKS, evaluate_artifact


def pair_results(dv_result: dict, uncertainty_result: dict, *, dv_probe: str, uncertainty_probe: str) -> dict:
    grid = dv_result["topk"]["budget_fractions"]
    if grid != uncertainty_result["topk"]["budget_fractions"]:
        raise ValueError("DV and uncertainty top-k grids differ")
    return {
        "expert": dv_result["expert"],
        "seed": dv_result["seed"],
        "opt_risk": dv_result["opt_risk"],
        "merge_strategy": "replace",
        "probe_only": {
            dv_probe: {"auc": dv_result["probe_auc"], "accuracy": dv_result["probe_accuracy"]},
            uncertainty_probe: {
                "auc": uncertainty_result["probe_auc"],
                "accuracy": uncertainty_result["probe_accuracy"],
            },
        },
        "ltt": {
            "CTD": dv_result["ltt"]["CTD"],
            "Unc. calibrated": uncertainty_result["ltt"]["Unc. calibrated"],
        },
        "topk": {
            "budget_fractions": grid,
            "signals": {
                "DV top-k": dv_result["topk"]["signals"]["DV top-k"],
                "Unc. top-k": uncertainty_result["topk"]["signals"]["Unc. top-k"],
            },
        },
    }


def analyse_pair(split_cell: Path, full_cell: Path) -> None:
    split_rows = json.loads((split_cell / "rows.json").read_text())
    full_rows = json.loads((full_cell / "rows.json").read_text())
    if any(split_rows[key] != value for key, value in full_rows.items()):
        raise ValueError(f"01A and 01B row manifests differ for {split_cell}")
    safety_indices = split_rows["safety_dev"]
    dv_indices = split_rows["dv_dev"]
    if len(safety_indices) != 920 or len(dv_indices) != 460:
        raise ValueError(f"Unexpected dev allocation for {split_cell}")
    if sorted(safety_indices + dv_indices) != list(range(len(split_rows["dev"]))):
        raise ValueError(f"The dev partitions do not form a disjoint cover for {split_cell}")

    with np.load(split_cell / "scores.npz") as split, np.load(full_cell / "scores.npz") as full:
        for key in ("test_labels", "test_expert", "test_groups"):
            if not np.array_equal(split[key], full[key]):
                raise ValueError(f"01A and 01B {key} arrays differ for {split_cell}")

    for risk in PANEL_OPT_RISKS:
        full_result = json.loads((full_cell / f"results_{risk}_replace.json").read_text())
        split_result = evaluate_artifact(
            split_cell / "scores.npz",
            opt_risk=risk,
            merge_strategy="replace",
            results_filename=f"diagnostics_{risk}_split_probe_all_routers.json",
            write_cell_figure=False,
        )
        result = pair_results(
            split_result, full_result, dv_probe="CTD safety (920)", uncertainty_probe="Uncertainty safety (1380)"
        )
        result.update(dv_source=str(split_cell / "scores.npz"), uncertainty_source=str(full_cell / "scores.npz"))
        (split_cell / f"results_{risk}_matched_labels.json").write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dev-root", type=Path, required=True)
    parser.add_argument("--full-dev-root", type=Path, required=True)
    parser.add_argument("--cell", choices=("attention_attention", "mean_ridge"), default="attention_attention")
    args = parser.parse_args()
    for expert in ("strong", "weak"):
        for seed in (42, 43, 44):
            cell = Path(expert) / args.cell / f"seed_{seed}"
            analyse_pair(args.split_dev_root / cell, args.full_dev_root / cell)


if __name__ == "__main__":
    main()
