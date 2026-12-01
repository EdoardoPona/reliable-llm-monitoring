# Budget control using the full calibration set

KZGo Q3 asks whether allocating every calibration example to LTT can improve the stability and performance of budget control.

## Protocol

Reuse the original paper’s synthetic-trained attention safety probes, attention probability-gain DV routers, cached scores for both experts and seeds 42, 43 and 44. Each seed retains the original 793 calibration and 793 evaluation rows. Both cascade methods use expert overwrite.

For each router, construct 100 thresholds from its development scores. The uncertainty score uses the CDF of the 1,380 development safety scores. These references are fixed independently of the calibration and evaluation examples and are identical between the two procedures below.

- The Pareto comparator uses the original 237 optimisation examples to filter the threshold grid by call rate and prediction error. It uses the other 556 examples for fixed-sequence budget testing, then chooses the certified threshold with the lowest optimisation-set error.
- The new procedure tests all 100 thresholds, in descending order, on all 793 calibration examples. It then chooses the certified threshold with the lowest error measured on those same 793 examples. Accuracy and AUROC have separate selections. Lower error risk means higher predictive performance.

The new procedure uses the original binomial budget bound and 90% confidence per target, with the original 20 targets from 5% to 100%. Fixed-sequence testing stops at the first failed test. Only certified thresholds are eligible for performance selection. If certification returns no threshold, report that no policy was returned.

The [new experiment driver](../../experiments/rebuttal_no_pareto.py) reuses the existing risk, cascade, fixed-sequence testing and threshold-selection implementations. The new code constructs a selector using the full calibration set without Pareto filtering. Its paired Pareto results are checked against the existing calibration entry point on the same development references. Source hashes, complete row manifests and threshold diagnostics are recorded for each expert and seed.

This is a new comparison using the original fitted probes. The submitted results use a full-calibration uncertainty CDF and test-pool score range for the DV grid. The new comparison uses development references for both procedures, so the paired difference isolates the calibration change. Archived submitted results are recorded separately as historical context.

Joint budget certification allows selection based on calibration accuracy or AUROC within the certified set. Calibration performance is used for selection. Reported performance is measured on the independent 793 evaluation examples. Three seed-specific evaluation call rates describe this comparison and provide a limited estimate of variability.

## Results

All three seeds returned a policy for every tested budget, method, objective and calibration procedure. The new comparisons below use the same development references on both sides. Values are mean ± SD across seeds, using divisor 3. Scores are on a 0–100 scale and call rates are percentages.

At the 35% target, CTD changed little after removing Pareto filtering.

| Expert | Metric | Pareto CTD | Full-calibration CTD | Full minus Pareto, paired |
| --- | --- | ---: | ---: | ---: |
| Gemma | Accuracy | 82.60 ± 1.86 | 82.64 ± 1.81 | +0.04 ± 0.06 |
| Gemma | AUROC | 91.00 ± 1.71 | 91.01 ± 1.68 | +0.02 ± 0.03 |
| Llama | Accuracy | 82.43 ± 1.48 | 82.22 ± 1.61 | −0.21 ± 0.30 |
| Llama | AUROC | 89.19 ± 1.63 | 89.19 ± 1.63 | 0.00 ± 0.00 |

| Expert | CTD threshold objective | Pareto calls | Full-calibration calls |
| --- | --- | ---: | ---: |
| Gemma | Accuracy | 32.07 ± 0.69 | 32.96 ± 0.63 |
| Gemma | AUROC | 26.73 ± 7.06 | 27.62 ± 7.69 |
| Llama | Accuracy | 33.59 ± 1.29 | 32.62 ± 0.66 |
| Llama | AUROC | 32.62 ± 0.66 | 32.62 ± 0.66 |

The uncertainty comparator also changes because it uses the new calibration procedure.

| Expert | Metric | Pareto uncertainty | Full-calibration uncertainty | Full minus Pareto, paired |
| --- | --- | ---: | ---: | ---: |
| Gemma | Accuracy | 79.40 ± 1.92 | 79.45 ± 1.92 | +0.04 ± 0.06 |
| Gemma | AUROC | 84.23 ± 2.02 | 84.95 ± 1.55 | +0.72 ± 0.51 |
| Llama | Accuracy | 72.51 ± 2.08 | 71.79 ± 1.66 | −0.71 ± 1.10 |
| Llama | AUROC | 84.53 ± 1.97 | 84.77 ± 2.00 | +0.24 ± 0.34 |

At the 35% target, full-calibration uncertainty calls Gemma on 33.08 ± 1.95% of examples for the accuracy objective and 12.19 ± 14.98% for AUROC. Its Llama rates are 14.08 ± 12.51% and 0.00 ± 0.00%. The Llama AUROC policy equals the standalone safety probe.

The differences grow at some larger budgets. At the 80% target, CTD’s Gemma accuracy rises from 84.57 to 85.20 and AUROC from 90.81 to 91.81. Uncertainty’s Gemma accuracy rises from 82.68 to 84.11 and AUROC from 86.03 to 89.91. The AUROC-selected uncertainty policy calls Gemma on 78.39% of evaluation examples, compared with 26.19% under Pareto filtering.

Over all 20 budgets, full-calibration CTD has higher mean Gemma accuracy at 12 targets and lower accuracy at six, with two ties. Its Gemma AUROC is higher at 19 targets and lower at one. With Llama, accuracy is higher at 13 targets, lower at four and tied at three. Llama AUROC is higher at 16 targets, lower at two and tied at two.

The results support a simpler budget-calibration procedure while showing that using more calibration examples can change performance selection in either direction. Across-seed variability also changes in either direction. These three training/split seeds provide descriptive variance estimates. The performance-control abstention result raised elsewhere in Q3 uses a different guaranteed risk.

[Score sweep with ±1 SD bands](../../results/rebuttal/no_pareto/no_pareto_budget_sweep.png) · [Realised call-rate sweep with ±1 SD bands](../../results/rebuttal/no_pareto/no_pareto_call_rates.png) · [Mean scores and call rates](../../results/rebuttal/no_pareto/budget_sweep_summary.csv) · [All per-seed selections](../../results/rebuttal/no_pareto/budget_sweep_by_seed.csv)
