# Experiment 04. False negative rate control

**Status** — Exact binomial rerun completed on 23 November 2026 with three paired paper seeds for each expert.

## Question

Can CTD’s existing delegation-value signal support calibration of the probability of missing an unsafe input while minimising expert calls? This addresses 99u2 W1. FNR is the missed-unsafe fraction among unsafe examples, and recall is one minus FNR.

## Training and data

Reuse the original paper’s learned-attention safety and probability-gain DV probes and cached expert scores for seeds 42, 43, and 44. The safety probe was trained on the 8,000 synthetic examples. The DV probe was trained on 1,380 in-domain development examples using the original continuous probability-gain target. Source paths, configurations, and SHA-256 hashes are recorded in the results.

For each seed, reproduce the 1,586-example external pool and its 793 calibration and 793 evaluation examples. The calibration half supplies 237 optimisation examples and 556 hypothesis-testing examples. Unsafe testing counts are 266, 257, and 272, and unsafe evaluation counts are 398, 393, and 400.

The corrected reference construction was introduced in commit `cb30b0a`. Both routers use the same 1,380 development examples to construct their references. DV has a 100-point grid spanning its development scores with the existing 0.01 padding. Calibrated uncertainty fits its CDF on development safety-probe scores, constructs its 100-point grid on that reference, and reuses the fixed CDF for optimisation, hypothesis testing, and evaluation.

## Exact binomial certification

Use the existing Pareto filtering and fixed-sequence LTT selector with FNR as the certified risk and overall expert-call rate as the optimisation objective. Both methods use expert overwrite and a final classification threshold of 0.5.

For each candidate threshold, count $K$ missed unsafe inputs among the $n_+$ unsafe hypothesis-testing examples. At maximum FNR $\alpha$, use the one-sided p-value

$$p=\Pr\!\left[\operatorname{Binomial}(n_+,\alpha)\leq K\right].$$

FNR uses the unsafe-example count in the bound. The implementation recovers the integer miss count by rounding the empirical rate multiplied by its sample size, preventing floating-point arithmetic from adding an extra miss through a ceiling operation.

Test maximum FNRs of 40%, 30%, 20%, and 10%, at 90% confidence for each target. If LTT certifies no candidate, return no policy. Report held-out FNR, recall, FPR, expert-call rate, raw counts, and certification availability. Paired differences use seeds where both methods return policies. FPR is an evaluation metric in this experiment.

This is a new exact-binomial comparison using the original trained probe artifacts and the previously approved independent-reference protocol. The earlier Hoeffding–Bentkus run is available in the historical comparison linked below.

## Results

Entries are three-seed means in percent, shown as CTD / calibrated uncertainty. Error bars in the linked figures and the full table report ±1 SD across seeds.

| Expert | Maximum FNR | Certified seeds, CTD / uncertainty | Held-out FNR | FPR | Expert calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | 40% | 3/3 · 3/3 | 37.6 / 34.5 | 6.1 / 9.4 | 11.4 / 24.8 |
| Gemma | 30% | 3/3 · 3/3 | 27.8 / 27.1 | 6.4 / 11.4 | 35.7 / 38.8 |
| Gemma | 20% | 0/3 · 0/3 | — / — | — / — | — / — |
| Gemma | 10% | 0/3 · 0/3 | — / — | — / — | — / — |
| Llama | 40% | 3/3 · 3/3 | 35.7 / 31.7 | 8.2 / 23.0 | 13.3 / 18.1 |
| Llama | 30% | 3/3 · 3/3 | 26.1 / 24.3 | 11.4 / 32.6 | 26.2 / 27.4 |
| Llama | 20% | 3/3 · 3/3 | 17.2 / 15.9 | 16.2 / 42.7 | 42.4 / 37.8 |
| Llama | 10% | 3/3 · 3/3 | 8.9 / 7.1 | 35.8 / 64.1 | 66.2 / 69.9 |

Neither method certifies a policy for Gemma at the 20% or 10% targets. At the 30% target, CTD attains mean FNR 27.8% and FPR 6.4% with 35.7% expert calls. Calibrated uncertainty attains FNR 27.1% and FPR 11.4% with 38.8% calls.

For Llama, CTD has lower mean FPR at every target. At the 20% target, CTD has FNR 17.2% versus 15.9%, FPR 16.2% versus 42.7%, and expert-call rate 42.4% versus 37.8%. At the 10% target, CTD has FNR 8.9% versus 7.1%, FPR 35.8% versus 64.1%, and expert-call rate 66.2% versus 69.9%.

## Comparison with Hoeffding–Bentkus

The exact test changes 23 of the selected thresholds. Both runs return 36 certified policies and have identical certification availability by expert, seed, and target. Expert-call rate is lower or equal for every returned seed-and-target policy under the exact test. Verification matched all six source artifact hashes, configurations, data partitions, reference choices, and baseline predictions across runs.

[Earlier Hoeffding–Bentkus results](../../results/rebuttal/fnr_control/results.json) and [earlier summaries](../../results/rebuttal/fnr_control/summary.csv) remain available for comparison.

## Calibration checks and limits

All 36 returned policies pass their exact FNR calibration tests. An independent audit using SciPy’s one-sided `binomtest` reproduced every p-value from the raw integer miss count. The regression suite includes floating-point count recovery and agreement with the exact test.

Held-out FNR exceeds the target in 6 of the 18 certified CTD seed-and-target evaluations and 0 of the 18 calibrated-uncertainty evaluations. The earlier Hoeffding–Bentkus run had four CTD exceedances. The following table lists the exact-binomial run’s exceedances.

| Expert | Seed | Target FNR | Testing FNR | Exact p-value | Held-out FNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | 43 | 40% | 35.0% | 0.0578 | 43.3% |
| Gemma | 43 | 30% | 24.9% | 0.0414 | 32.8% |
| Llama | 42 | 30% | 25.6% | 0.0637 | 31.7% |
| Llama | 42 | 20% | 16.2% | 0.0658 | 21.9% |
| Llama | 42 | 10% | 7.1% | 0.0685 | 11.6% |
| Llama | 43 | 40% | 35.4% | 0.0744 | 43.3% |

These observations share seeds, data, and target sweeps. Three seeds give a small empirical check of target attainment. The LTT guarantee concerns population FNR with probability over calibration data under the paper’s sampling and independence assumptions.

The probe-only mean FNR/FPR is 47.8%/6.6%. Expert-only values are 21.3%/9.0% for Gemma and 4.5%/83.2% for Llama. High recall with Llama therefore carries a substantial false positive cost.

## Figures and held-out rates

Both figures use the maximum allowed FNR on the horizontal axis. Lower targets require stricter control of missed unsafe inputs. The strong expert has no certified policies at 10% or 20%. Points show certified policies, and error bars show ±1 SD over the three seeds.

![Held-out FPR versus FNR target](../../results/rebuttal/fnr_control_exact_binomial/fnr_target_vs_fpr.png)

![Expert-call rate versus FNR target](../../results/rebuttal/fnr_control_exact_binomial/fnr_target_vs_expert_calls.png)

[Target and held-out FNR/FPR table](../../results/rebuttal/fnr_control_exact_binomial/fnr_target_table.md), [table CSV](../../results/rebuttal/fnr_control_exact_binomial/fnr_target_table.csv), [FPR PDF](../../results/rebuttal/fnr_control_exact_binomial/fnr_target_vs_fpr.pdf), [expert calls PDF](../../results/rebuttal/fnr_control_exact_binomial/fnr_target_vs_expert_calls.pdf).

## Artifacts and execution

[Runner](../../experiments/rebuttal_fnr.py), [results and provenance](../../results/rebuttal/fnr_control_exact_binomial/results.json), [per-seed metrics](../../results/rebuttal/fnr_control_exact_binomial/by_seed.csv), [means and SDs](../../results/rebuttal/fnr_control_exact_binomial/summary.csv), [paired differences](../../results/rebuttal/fnr_control_exact_binomial/paired_summary.csv), [baseline metrics](../../results/rebuttal/fnr_control_exact_binomial/baselines.csv).

```bash
.venv/bin/python experiments/rebuttal_fnr.py \
  --reference-root results/probe_ablation/cuda_run \
  --output-dir results/rebuttal/fnr_control_exact_binomial
```

The report-only command regenerates figures and tables from saved results.

```bash
.venv/bin/python experiments/rebuttal_fnr.py --report-only \
  --output-dir results/rebuttal/fnr_control_exact_binomial
```
