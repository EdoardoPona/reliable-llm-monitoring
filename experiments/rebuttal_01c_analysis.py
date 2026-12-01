"""Evaluate synthetic-only CTD against the full-synthetic uncertainty baselines."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from probe_ablation import continuous_delegation_value
from probe_ablation_analysis import PANEL_OPT_RISKS, evaluate_artifact
from rebuttal_01b_analysis import pair_results


def analyse_cell(cell: Path) -> None:
    original = cell / "scores.npz"
    with np.load(original) as payload:
        arrays = dict(payload)
    arrays["test_probe"] = arrays["uncertainty_test_probe"]
    arrays["test_value"] = continuous_delegation_value(
        arrays["test_probe"], arrays["test_expert"], arrays["test_labels"]
    )
    rows = json.loads((cell / "rows.json").read_text())["synthetic_training"]
    n_safety = len(rows["ctd_safety"]["indices"])
    n_dv = len(rows["ctd_dv"]["indices"])

    with tempfile.TemporaryDirectory(prefix="01c-uncertainty-") as directory:
        workspace = Path(directory)
        uncertainty = workspace / "scores.npz"
        np.savez_compressed(uncertainty, **arrays)
        shutil.copyfile(cell / "metadata.json", workspace / "metadata.json")

        for risk in PANEL_OPT_RISKS:
            dv_result = evaluate_artifact(
                original,
                opt_risk=risk,
                merge_strategy="replace",
                results_filename=f"diagnostics_{risk}_ctd_probe_all_routers.json",
                write_cell_figure=False,
            )
            uncertainty_result = evaluate_artifact(
                uncertainty,
                opt_risk=risk,
                merge_strategy="replace",
                write_cell_figure=False,
            )
            paired = pair_results(
                dv_result,
                uncertainty_result,
                dv_probe=f"CTD safety ({n_safety})",
                uncertainty_probe=f"Uncertainty safety ({n_safety + n_dv})",
            )
            paired.update(
                dv_source=f"{original}::test_probe,test_dv",
                uncertainty_source=f"{original}::uncertainty_test_probe",
            )
            (cell / f"results_{risk}_matched_labels.json").write_text(json.dumps(paired, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for expert in ("strong", "weak"):
        for seed in (42, 43, 44):
            analyse_cell(args.root / expert / "attention_attention" / f"seed_{seed}")


if __name__ == "__main__":
    main()
