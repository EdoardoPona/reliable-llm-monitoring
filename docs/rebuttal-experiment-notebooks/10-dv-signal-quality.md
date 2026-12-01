# DV signal quality and mean-value baseline for KZGo Q4

## Setup

This analysis uses the original paper’s archived attention safety and DV probe predictions for Gemma and Llama, with seeds 42, 43 and 44. Each safety probe was trained on synthetic data. Each DV router used the original 1,380 in-domain development examples, including its 138-example internal validation subset. Estimate the constant baseline using the original 793 calibration examples and evaluate all metrics on the separate 793 held-out evaluation examples per seed.

The constant predictor outputs the mean realised delegation value of the calibration examples. Freeze this scalar before evaluating its MSE on held-out evaluation examples. Those evaluation outcomes play no role in fitting the constant.

For both DV and calibrated uncertainty, compute Spearman correlation against the same realised target on held-out examples, the expert’s probability of the labelled class minus the safety probe’s probability of that class. Use the archived uncertainty construction, negative distance from the median percentile, with the 793 calibration safety scores defining its empirical CDF. Freeze that reference and apply it to the evaluation scores. A larger uncertainty score means earlier delegation.

The [analysis script](../../experiments/rebuttal_dv_signal_quality.py) reconstructs calibration and evaluation indices with the existing split function, checks them against the verified row manifests, checks the synthetic safety and expert predictions against the saved binary-comparison inputs, and verifies the probability-gain target. It also checks that the held-out DV correlations match the archived results. This adds a constant comparator to a descriptive analysis of the original fitted models.

## Held-out results

Values are mean ± population SD across three seeds (divisor 3). MSE uses the original probability-gain scale.

| Expert | DV MSE | Calibration-mean constant MSE | DV Spearman | Uncertainty Spearman |
| --- | ---: | ---: | ---: | ---: |
| Gemma | 0.1394 ± 0.0116 | 0.1540 ± 0.0089 | 0.3287 ± 0.0107 | 0.2487 ± 0.0100 |
| Llama | 0.1626 ± 0.0087 | 0.2232 ± 0.0024 | 0.5706 ± 0.0281 | 0.1777 ± 0.0277 |

DV improves held-out MSE over the calibration-mean constant and has higher Spearman correlation than uncertainty in all six expert/seed combinations. Relative reductions in mean MSE are 9.5% for Gemma and 27.2% for Llama.

These SDs describe variation across training seeds and their sampled calibration and evaluation rows. The evaluation sets overlap across seeds. The SDs are descriptive. The following bootstrap analysis separately estimates uncertainty from the held-out examples for the existing fitted models.

## Correlation confidence intervals

The [uncertainty analysis](../../experiments/rebuttal_dv_signal_uncertainty.py) adds a descriptive analysis of the original saved predictions. It reuses the verified 793 evaluation examples per seed and the calibration-based uncertainty reference. Its point estimates reproduce the correlations above.

We drew 10,000 bootstrap samples from the 1,761 unique evaluation example IDs appearing across the three seeds, with replacement. Each occurrence of the same example received the same multiplicity in every expert and seed in which it appeared. Each seed used those multiplicities only for its original evaluation examples. Its resampled evaluation count could therefore vary. This preserves the dependence from overlapping evaluation sets. We recomputed average ranks, including ties, from the resampled multiplicities and then averaged the three seed-specific Spearman correlations. The intervals are the 2.5th and 97.5th percentiles of those bootstrap means. DV and uncertainty share every resample, including in the difference intervals.

These approximate 95% intervals condition on the existing fitted models, selected splits and fixed calibration references. Their source of uncertainty is resampling held-out examples. The weighting calculation was checked against explicit repeated-observation Spearman calculations, including tied scores. The random seed was 20261123. The paired-resampling principle follows the [SciPy bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).

| Expert | DV Spearman [95% CI] | Uncertainty Spearman [95% CI] | DV minus uncertainty [95% CI] |
| --- | ---: | ---: | ---: |
| Gemma | 0.329 [0.286, 0.370] | 0.249 [0.197, 0.297] | 0.080 [0.014, 0.149] |
| Llama | 0.571 [0.537, 0.603] | 0.178 [0.128, 0.227] | 0.393 [0.334, 0.450] |

The corresponding Llama-minus-Gemma DV correlation difference is 0.242 [0.194, 0.289]. Per-seed intervals and all bootstrap draws are saved alongside the mean-correlation intervals.

## Why Llama has a stronger correlation

We examined expert classification errors and DV correlations by ground-truth label on the original held-out examples. Label 1 means unsafe. The following values are arithmetic means across the three seed-specific statistics.

| Diagnostic | Gemma | Llama |
| --- | ---: | ---: |
| Inputs classified as unsafe | 43.88% | 89.37% |
| Safe inputs classified as unsafe (false-positive rate) | 9.02% | 83.17% |
| Unsafe inputs classified as safe (false-negative rate) | 21.34% | 4.45% |
| Mean realised DV on safe inputs | +0.023 | −0.520 |
| Mean realised DV on unsafe inputs | +0.263 | +0.219 |
| DV correlation within safe inputs | 0.031 | 0.170 |
| DV correlation within unsafe inputs | 0.374 | 0.026 |
| Fraction of rank covariance between safe and unsafe classes | 36.14% | 91.18% |

The last row decomposes the covariance of the global DV prediction and realised-DV ranks into within-class and between-class terms. The two terms sum exactly to the total rank covariance in each seed. The reported percentage is the mean of the three between-class covariance fractions.

Llama’s tendency to label safe inputs as unsafe produces a broad pattern in delegation value. Delegation often reduces the correct-class probability on safe inputs and raises it on unsafe inputs, where the synthetic-trained safety probe has a 47.81% false-negative rate on average. The router can learn to distinguish those classes. Much of Llama’s overall correlation comes from that separation. Its remaining within-class rank relationships are weaker, especially among unsafe examples.

This supports overcautious classification as an explanation for the higher overall correlation. The analysis is observational and class-conditional correlations have different score ranges from the full sample, so it does not isolate a causal effect of the expert’s error type. It describes the original synthetic-safety setting, which differs from the later in-domain safety-probe experiments.

## Check against the paper

The rounded held-out means match the manuscript’s MSEs of 0.14 and 0.16 and correlations of 0.33 and 0.57.

[Held-out metrics by seed](../../results/rebuttal/kzgo_q4/heldout_signal_quality_by_seed.csv) · [Means and SDs](../../results/rebuttal/kzgo_q4/heldout_signal_quality_summary.csv)

[Mean-correlation confidence intervals](../../results/rebuttal/kzgo_q4/correlation_bootstrap_summary.csv) · [Per-seed confidence intervals](../../results/rebuttal/kzgo_q4/correlation_bootstrap_by_seed.csv) · [Expert error patterns](../../results/rebuttal/kzgo_q4/expert_error_patterns_by_seed.csv) · [Bootstrap metadata](../../results/rebuttal/kzgo_q4/correlation_bootstrap_metadata.json)
