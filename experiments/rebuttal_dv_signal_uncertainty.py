"""Bootstrap the original held-out DV correlations and inspect expert error patterns."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from rebuttal_dv_signal_quality import measure_cell
from scipy.stats import rankdata, spearmanr

from reliable_monitoring.cascade import probe_uncertainty

SEEDS = (42, 43, 44)
EXPERTS = ("strong", "weak")


def weighted_ranks(values, weights):
    """Average ranks of repeated observations, represented by integer weights."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    order = np.argsort(values, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    group_weights = np.add.reduceat(weights[:, order], starts, axis=1)
    midranks = np.cumsum(group_weights, axis=1) - (group_weights - 1) / 2
    return midranks[:, inverse]


def weighted_spearman(x, y, weights):
    total = weights.sum(axis=1)
    if np.any(total < 2):
        raise ValueError("Too few resampled evaluation examples")
    centre = (total + 1)[:, None] / 2
    rx = weighted_ranks(x, weights) - centre
    ry = weighted_ranks(y, weights) - centre
    numerator = np.sum(weights * rx * ry, axis=1)
    denominator = np.sqrt(np.sum(weights * rx**2, axis=1) * np.sum(weights * ry**2, axis=1))
    if np.any(denominator == 0):
        raise ValueError("Constant score in a bootstrap sample")
    return numerator / denominator


def error_pattern(expert, seed, data):
    y, probe, scores, actual, prediction = (data[k] for k in ("labels", "probe", "expert", "actual", "dv"))
    safe = y == 0
    unsafe = y == 1
    predicted_unsafe = scores >= 0.5
    rx, ry = rankdata(prediction), rankdata(actual)
    within_x, within_y = rx.copy(), ry.copy()
    between_covariance = 0.0
    for selected in (safe, unsafe):
        within_x[selected] -= rx[selected].mean()
        within_y[selected] -= ry[selected].mean()
        between_covariance += selected.mean() * (rx[selected].mean() - rx.mean()) * (ry[selected].mean() - ry.mean())
    covariance = np.mean((rx - rx.mean()) * (ry - ry.mean()))
    within_covariance = np.mean(within_x * within_y)
    np.testing.assert_allclose(covariance, within_covariance + between_covariance)
    return dict(
        expert=expert,
        seed=seed,
        safe_count=int(safe.sum()),
        unsafe_count=int(unsafe.sum()),
        expert_unsafe_rate=float(predicted_unsafe.mean()),
        expert_false_positive_rate=float(predicted_unsafe[safe].mean()),
        expert_false_negative_rate=float((~predicted_unsafe[unsafe]).mean()),
        probe_false_positive_rate=float((probe[safe] >= 0.5).mean()),
        probe_false_negative_rate=float((probe[unsafe] < 0.5).mean()),
        mean_value_safe=float(actual[safe].mean()),
        mean_value_unsafe=float(actual[unsafe].mean()),
        dv_rho_safe=float(spearmanr(prediction[safe], actual[safe]).statistic),
        dv_rho_unsafe=float(spearmanr(prediction[unsafe], actual[unsafe]).statistic),
        dv_rho=float(spearmanr(prediction, actual).statistic),
        value_label_rho=float(spearmanr(actual, y).statistic),
        prediction_label_rho=float(spearmanr(prediction, y).statistic),
        fraction_rank_covariance_between_labels=float(between_covariance / covariance),
        within_label_rank_residual_correlation=float(np.corrcoef(within_x, within_y)[0, 1]),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval_row(expert, statistic, point, samples, **metadata):
    low, high = np.quantile(samples, [0.025, 0.975])
    return dict(
        expert=expert, statistic=statistic, estimate=float(point), ci_low=float(low), ci_high=float(high), **metadata
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=Path("results/probe_ablation/cuda_run"))
    parser.add_argument("--verified-root", type=Path, default=Path("results/rebuttal/binary_dv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261123)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cells, diagnostics, identities = {}, [], set()
    for seed in SEEDS:
        previous = None
        for expert in EXPERTS:
            suffix = Path(expert) / "attention_attention" / f"seed_{seed}"
            original, verified = args.reference_root / suffix, args.verified_root / suffix
            measured = measure_cell(original, verified, expert, seed)
            manifest = json.loads((verified / "rows.json").read_text())
            ev, cal = manifest["evaluation"], manifest["calibration"]
            ids = [tuple(manifest["test"][i]) for i in ev]
            if len(set(ids)) != len(ids) or (previous is not None and ids != previous):
                raise ValueError("Evaluation IDs are duplicated or differ between experts")
            previous = ids
            identities.update(ids)
            with np.load(original / "scores.npz") as saved:
                data = dict(
                    ids=ids,
                    labels=saved["test_labels"][ev],
                    probe=saved["test_probe"][ev],
                    expert=saved["test_expert"][ev],
                    actual=saved["test_value"][ev],
                    dv=saved["test_dv"][ev],
                    uncertainty=probe_uncertainty(saved["test_probe"][ev], reference=saved["test_probe"][cal]),
                )
            for method in ("dv", "uncertainty"):
                rho = spearmanr(data[method], data["actual"]).statistic
                np.testing.assert_allclose(rho, measured[f"{method}_spearman"], atol=1e-12)
                np.testing.assert_allclose(
                    weighted_spearman(data[method], data["actual"], np.ones((1, len(ids)), dtype=int)),
                    [rho],
                    atol=1e-12,
                )
            cells[expert, seed] = data
            diagnostics.append(error_pattern(expert, seed, data))

    identity_order = {identity: i for i, identity in enumerate(sorted(identities))}
    label_by_identity = {}
    for data in cells.values():
        data["indices"] = np.array([identity_order[identity] for identity in data["ids"]])
        for identity, label in zip(data["ids"], data["labels"], strict=True):
            if label_by_identity.setdefault(identity, int(label)) != label:
                raise ValueError("A repeated evaluation example has inconsistent labels")

    # Validate integer-weight ranks against explicit resampling, including ties.
    check_rng = np.random.default_rng(7193)
    for data in cells.values():
        draw = check_rng.integers(len(data["actual"]), size=len(data["actual"]))
        weights = np.bincount(draw, minlength=len(data["actual"]))[None, :]
        for method in ("dv", "uncertainty"):
            np.testing.assert_allclose(
                weighted_spearman(data[method], data["actual"], weights)[0],
                spearmanr(data[method][draw], data["actual"][draw]).statistic,
                atol=1e-12,
            )

    rng = np.random.default_rng(args.bootstrap_seed)
    draws = {key: np.empty((args.resamples, 2)) for key in cells}
    n_unique = len(identity_order)
    for start in range(0, args.resamples, 200):
        stop = min(start + 200, args.resamples)
        # The same example receives the same multiplicity in every seed and expert.
        weights = rng.multinomial(n_unique, np.full(n_unique, 1 / n_unique), size=stop - start)
        for key, data in cells.items():
            selected = weights[:, data["indices"]]
            for j, method in enumerate(("dv", "uncertainty")):
                draws[key][start:stop, j] = weighted_spearman(data[method], data["actual"], selected)
    if not all(np.isfinite(samples).all() for samples in draws.values()):
        raise ValueError("Nonfinite bootstrap correlations")

    per_seed, summary, means = [], [], {}
    for expert in EXPERTS:
        points = []
        for seed in SEEDS:
            data = cells[expert, seed]
            point = np.array([spearmanr(data[method], data["actual"]).statistic for method in ("dv", "uncertainty")])
            points.append(point)
            for j, method in enumerate(("dv", "uncertainty")):
                per_seed.append(interval_row(expert, method, point[j], draws[expert, seed][:, j], seed=seed))
            per_seed.append(
                interval_row(
                    expert,
                    "dv_minus_uncertainty",
                    point[0] - point[1],
                    draws[expert, seed][:, 0] - draws[expert, seed][:, 1],
                    seed=seed,
                )
            )
        samples = np.mean([draws[expert, seed] for seed in SEEDS], axis=0)
        point = np.mean(points, axis=0)
        means[expert] = samples, point
        for j, method in enumerate(("dv", "uncertainty")):
            summary.append(interval_row(expert, method, point[j], samples[:, j]))
        summary.append(interval_row(expert, "dv_minus_uncertainty", point[0] - point[1], samples[:, 0] - samples[:, 1]))
    summary.append(
        interval_row(
            "weak_minus_strong",
            "dv",
            means["weak"][1][0] - means["strong"][1][0],
            means["weak"][0][:, 0] - means["strong"][0][:, 0],
        )
    )
    write_csv(args.output_dir / "correlation_bootstrap_by_seed.csv", per_seed)
    write_csv(args.output_dir / "correlation_bootstrap_summary.csv", summary)
    write_csv(args.output_dir / "expert_error_patterns_by_seed.csv", diagnostics)
    np.savez_compressed(
        args.output_dir / "correlation_bootstrap_draws.npz",
        **{f"{expert}_{seed}": samples for (expert, seed), samples in draws.items()},
    )
    metadata = dict(
        confidence_level=0.95,
        method="percentile bootstrap of unique evaluation example IDs, shared across seeds and experts",
        resamples=args.resamples,
        bootstrap_seed=args.bootstrap_seed,
        unique_evaluation_examples=n_unique,
        evaluation_observations_per_seed=793,
        mean_statistic="arithmetic mean of the three seed-specific Spearman correlations",
        conditional_on="original fitted probes, selected data splits and fixed calibration references",
        resample_sizes="each seed receives the sampled multiplicities of its evaluation IDs and can change size",
        rank_ties="average ranks recomputed using each resampled multiplicity",
        reference_root=str(args.reference_root),
    )
    (args.output_dir / "correlation_bootstrap_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Verified and resampled {n_unique} unique held-out examples across the three overlapping seed sets.")


if __name__ == "__main__":
    main()
