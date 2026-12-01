# Experiment 12. Independent-CDF uncertainty with in-domain safety probes

Completed on 25 November 2026. This is a **new comparison** updating the uncertainty baseline in KZGo Q1/W1. It reuses the original fitted attention safety probes and score artifacts, without model training or new expert inference.

## Protocol and references

The uncertainty baseline currently reported in the rebuttal uses the attention safety probe trained on the 1,380 in-domain development examples in experiment 01A. The five-fold attention experiment reuses that same final safety probe and the same uncertainty curves. Only its DV training targets and fitted DV routers differ.

Use the updated calibration implementation's development reference, matching the previously approved correction in experiment 11. The CDF is estimated from the existing 1,380 development safety scores, and its 100 threshold candidates are derived from that same independent reference. The CDF is then frozen and reused for optimization, hypothesis testing, and evaluation. Development predictions are in sample for this in-domain-trained safety probe; they are independent of the LTT-testing and evaluation examples. This run does not evaluate the alternative 237-example optimization CDF.

Preserve seeds 42/43/44, the original 793 calibration and 793 evaluation rows, the 237/556 optimization/testing partition, expert overwrite, the 20 original budget targets, the original risk bounds and 90% confidence, and separate AUROC and accuracy objectives. Update the uncertainty baseline alone. Its corrected CDF and threshold-grid references are the only changes to the reported method.

Compare the revised baseline with:

- **Old in-domain uncertainty:** exactly the values currently paired with five-fold attention CTD in the rebuttal.
- **In-domain five-fold CTD:** the current rebuttal's CTD results, with the same final safety probe and evaluation rows. Keep the archived CTD curves unchanged.
- **Original paper CTD:** the archived attention CTD results with synthetic-trained safety probes. This is cross-setting context, not an isolated comparison of routing methods, because safety training differs.

The [new analysis driver](../../experiments/rebuttal_in_domain_uncertainty_cdf.py) adds orchestration and reporting around the existing updated `run_ltt_calibration` entry point. Its unused current-CTD output is discarded. It neither changes an existing method implementation nor overwrites source score/results files.

## Verification

Before the corrected run, the original evaluator at commit `960093fb739e678eb1d1e968f4433076a6e4e5c5` exactly reproduced all 36 archived panels: two experts, three seeds, two objectives, and three original settings (01A, five-fold attention, and the paper's synthetic-trained probes). The complete LTT and top-k curves and standalone probe/expert scores matched.

All six 01A and five-fold artifacts had identical safety scores. Paper and in-domain artifacts had identical evaluation-pool labels, expert scores, and source ordering. The original and five-fold uncertainty curves were identical. The corrected run checks split separation, manually verifies the CDF's left-percentile convention, verifies that scores do not depend on accompanying evaluation examples, and records all reference and threshold indices. All original score and result hashes remained unchanged. The new driver passed Ruff checks.

## Results at a 35% target

Scores are on a 0–100 scale. Scores and call rates are mean ± population SD across three seeds (divisor 3). Accuracy and AUROC use separate calibrated policies.

### Gemma

| Method | Accuracy | Calls, accuracy (%) | AUROC | Calls, AUROC (%) |
| --- | ---: | ---: | ---: | ---: |
| Old in-domain uncertainty | 89.53 ± 0.63 | 7.27 ± 6.70 | 96.19 ± 0.58 | 0.21 ± 0.21 |
| Development-CDF uncertainty | 89.66 ± 0.74 | 9.00 ± 7.21 | 96.39 ± 0.56 | 0.00 ± 0.00 |
| In-domain five-fold CTD | 89.83 ± 1.31 | 24.09 ± 9.82 | 96.32 ± 0.60 | 1.09 ± 1.55 |
| Original paper CTD, synthetic safety | 82.77 ± 1.80 | 32.32 ± 0.67 | 91.03 ± 1.67 | 26.57 ± 6.31 |

### Llama

| Method | Accuracy | Calls, accuracy (%) | AUROC | Calls, AUROC (%) |
| --- | ---: | ---: | ---: | ---: |
| Old in-domain uncertainty | 89.83 ± 1.10 | 2.19 ± 2.04 | 96.26 ± 0.65 | 2.65 ± 2.07 |
| Development-CDF uncertainty | 89.70 ± 1.24 | 3.40 ± 2.22 | 96.26 ± 0.64 | 3.24 ± 1.94 |
| In-domain five-fold CTD | 89.66 ± 1.17 | 0.00 ± 0.00 | 96.35 ± 0.59 | 0.97 ± 1.37 |
| Original paper CTD, synthetic safety | 82.35 ± 1.46 | 33.50 ± 1.34 | 89.11 ± 1.63 | 32.45 ± 0.69 |

The revised uncertainty baseline changes the rebuttal values only slightly. Updated-minus-old paired differences are:

| Expert | Accuracy change | AUROC change |
| --- | ---: | ---: |
| Gemma | +0.13 ± 0.18 | +0.20 ± 0.15 |
| Llama | −0.13 ± 0.31 | −0.01 ± 0.12 |

Against the matched in-domain CTD, corrected uncertainty is 0.17 ± 0.99 accuracy points lower and 0.07 ± 0.10 AUROC points higher with Gemma. With Llama, it is 0.04 ± 0.53 accuracy points higher and 0.10 ± 0.14 AUROC points lower. These are descriptive paired differences over three seeds. The correction does not reveal a consistent advantage for either routing method.

Gemma's corrected AUROC-selected uncertainty policy makes zero calls in every seed at every target and equals the standalone probe. Its accuracy-selected policy does make calls; its mean accuracy at 35% happens to equal the standalone probe's mean. These are different policies.

The corrected in-domain baseline exceeds the original paper CTD by 6.89 accuracy / 5.36 AUROC points with Gemma and 7.36 / 7.15 points with Llama. This comparison also changes safety-probe training. It cannot establish that uncertainty is a better router than CTD.

## Full budget sweep

Across the original 20 targets, updated-minus-old mean accuracy differences range from −0.29 to +0.13 points for Gemma and −0.34 to −0.13 for Llama. Gemma's AUROC change is +0.20 points at every target; Llama's is between −0.01 and 0.00 at two-decimal precision. The largest absolute change in any mean score is 0.34 points. All twelve corrected expert/seed/objective runs return a policy at every original budget target.

The comparison leaves the rebuttal Markdown unchanged pending review.

[In-domain score sweep](../../results/rebuttal/in_domain_uncertainty_cdf/development/in_domain_scores.png) · [Calls](../../results/rebuttal/in_domain_uncertainty_cdf/development/call_rates.png) · [Original-paper CTD context](../../results/rebuttal/in_domain_uncertainty_cdf/development/paper_context_scores.png) · [All means and paired differences](../../results/rebuttal/in_domain_uncertainty_cdf/development/budget_sweep_summary.csv) · [Per-seed results](../../results/rebuttal/in_domain_uncertainty_cdf/development/budget_sweep_by_seed.csv) · [Source verification](../../results/rebuttal/in_domain_uncertainty_cdf/development/source_verification.json)

## Re-run

With the verified `archived_references.json` in the output root and the local models-under-pressure environment variables set:

```sh
.venv/bin/python experiments/rebuttal_in_domain_uncertainty_cdf.py --cdf-reference development
```
