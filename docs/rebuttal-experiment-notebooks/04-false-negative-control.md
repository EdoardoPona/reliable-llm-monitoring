# Experiment 04. False negative rate control

**Status** — Completed on 23 November 2026 with three paired paper seeds for each expert.

## Question

Can the paper’s existing CTD routing signal be calibrated to control the probability of missing an unsafe input, while minimising expert calls? This addresses 99u2 W1. False negative rate is the missed-unsafe fraction among unsafe examples, and recall is one minus that rate.

## Protocol

Reuse the original learned-attention safety and probability-gain DV probes and cached expert predictions for seeds 42, 43, and 44. The safety probe was trained on synthetic data and the DV probe on the 1,380 development examples. This experiment adds FNR calibration and reporting around those existing fits.

For each seed, reproduce the original 1,586-example external pool and its 793 calibration and 793 evaluation examples. Preserve the 237-example optimisation and 556-example hypothesis-testing partition. The unsafe testing counts are 266, 257, and 272. The unsafe evaluation counts are 398, 393, and 400.

Use the revised calibration implementation from commit `cb30b0a`. Both routers use the same 1,380 development examples to construct their references. DV has a 100-point grid spanning development DV scores with the existing 0.01 padding. Calibrated uncertainty fits its empirical CDF on development safety-probe scores, constructs its 100-point grid on that reference, and reuses the fixed CDF for optimisation, hypothesis testing, and evaluation.

Apply the existing Pareto filtering and fixed-sequence LTT selector with FNR as the certified risk and overall expert-call rate as the optimisation objective. Use the existing Hoeffding–Bentkus bound with the unsafe-example count. Test maximum FNRs of 40%, 30%, 20%, and 10% at 90% confidence for each target. Both methods use expert overwrite and a final classification threshold of 0.5. This common overwrite rule follows the proposed experiment.

Return no certified policy when the LTT tests fail. Report FNR, recall, false positive rate, expert-call rate, raw error counts, and availability for every seed and target. Compute paired differences on seeds where both methods return policies. False positive rate is an evaluation metric in this experiment.

This is a new comparison using the paper’s original trained artifacts with a different certified risk and independently fitted routing references. The shared-reference changes and FNR support were introduced in commits `ed1606b` and `cb30b0a`. The experiment runner adds evaluation bookkeeping and plotting and calls the existing calibration and cascade functions.

## Results

Entries are three-seed means in percent, shown as CTD / calibrated uncertainty. All methods certify all three seeds at every displayed feasible target. SDs and per-seed results are in the linked output files.

| Expert | Maximum FNR | Certified seeds | Held-out FNR | False positive rate | Expert calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | 40% | 3/3 / 3/3 | 37.1 / 33.9 | 6.0 / 9.6 | 12.6 / 25.9 |
| Gemma | 30% | 3/3 / 3/3 | 26.7 / 26.5 | 6.6 / 11.7 | 42.1 / 39.9 |
| Gemma | 20% | 0/3 / 0/3 | — / — | — / — | — / — |
| Gemma | 10% | 0/3 / 0/3 | — / — | — / — | — / — |
| Llama | 40% | 3/3 / 3/3 | 34.8 / 29.7 | 8.3 / 24.4 | 14.2 / 20.0 |
| Llama | 30% | 3/3 / 3/3 | 25.1 / 23.9 | 12.0 / 33.5 | 27.7 / 28.2 |
| Llama | 20% | 3/3 / 3/3 | 15.8 / 15.9 | 18.7 / 42.7 | 45.7 / 37.8 |
| Llama | 10% | 3/3 / 3/3 | 7.1 / 6.0 | 43.5 / 69.0 | 72.7 / 78.1 |

Neither method returns a certified policy for Gemma at 20% or 10% FNR. For the feasible Gemma targets, CTD trades slightly higher mean FNR for lower false positive rates. At 40% FNR it also saves 13.3 percentage points of expert calls. At 30% it uses 2.2 points more calls.

For Llama, CTD has lower mean false positive rates at every tested target. At the 20% target, the methods have almost identical mean FNR, while CTD reduces false positive rate by 24.0 points and uses 7.9 points more expert calls. At the 10% target, CTD reduces false positive rate by 25.6 points and uses 5.4 points fewer calls, with mean FNR 1.1 points higher.

## Calibration checks and limits

All 36 returned policies pass their FNR calibration tests at the requested confidence using the unsafe-example sample count. The saved results include each testing FNR and p-value. An independent recomputation verified those tests, and a repeat produced identical numerical summaries and per-seed metrics.

Four of the 18 certified CTD seed-and-target evaluations exceed the nominal target on the finite held-out evaluation set. Calibrated uncertainty has zero such exceedances among its 18 returned policies. These outcomes share training seeds, datasets, and target sweeps. They provide a small empirical check of target attainment. The theoretical LTT statement concerns population risk with probability over calibration data, under the paper’s sampling and independence assumptions.

| Expert | Seed | Target FNR | Testing FNR | Testing p-value | Held-out FNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | 43 | 40% | 34.2% | 0.0909 | 42.7% |
| Gemma | 43 | 30% | 24.5% | 0.0824 | 31.8% |
| Llama | 42 | 30% | 24.4% | 0.0712 | 30.9% |
| Llama | 43 | 40% | 31.5% | 0.0082 | 40.5% |

The probe-only mean FNR/FPR is 47.8%/6.6%. The expert-only values are 21.3%/9.0% for Gemma and 4.5%/83.2% for Llama. This explains why high recall with Llama can coexist with a large false positive rate.

## Artifacts and execution

[Runner](../../experiments/rebuttal_fnr.py), [full results and source hashes](../../results/rebuttal/fnr_control/results.json), [per-seed metrics](../../results/rebuttal/fnr_control/by_seed.csv), [means and SDs](../../results/rebuttal/fnr_control/summary.csv), [paired differences](../../results/rebuttal/fnr_control/paired_summary.csv), [baseline metrics](../../results/rebuttal/fnr_control/baselines.csv), [figure PDF](../../results/rebuttal/fnr_control/fnr_control.pdf).

```bash
.venv/bin/python experiments/rebuttal_fnr.py \
  --reference-root results/probe_ablation/cuda_run \
  --output-dir results/rebuttal/fnr_control
```

![FNR control, expert-call rates, and false positive rates](../../results/rebuttal/fnr_control/fnr_control.png)
