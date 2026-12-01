# Experiment 01B with linear safety and DV probes

Does separating the examples used to train safety and delegation value improve routing when both probes are linear?

## Protocol

Reuse the [01B development partitions](01b-split-dev-label-budget.md) for seeds 42, 43 and 44. For each seed, fit the paper’s mean-pooled logistic safety probe on the 920 safety examples. Freeze it, score the other 460 development examples, and fit one ridge DV router per expert on those 460 mean-pooled activations. The target is the expert’s probability of the correct class minus the frozen probe’s probability of that class. All expert scores and layer-11 Llama activations come from the existing caches.

Compare DV with uncertainty using the same 920-example safety probe. For the equal-label-budget comparison, reuse the full 1,380-example linear uncertainty arm from [01A-linear](01a-linear-safety-probe.md). The 793 calibration and 793 evaluation rows, common expert overwrite, separately optimised accuracy and AUROC panels, LTT budget sweep, and fixed quotas match the archived 01B evaluator at commit `960093f`. Its uncertainty reference uses the full calibration pool and its DV grid spans the unlabelled test scores. The reported comparisons use that original protocol.

The [training driver](../../experiments/rebuttal_01a.py) and [pairing analysis](../../experiments/rebuttal_01b_analysis.py) gained a `--cell mean_ridge` option. These are three new linear safety fits and six new linear DV fits. The training driver checks the complete row manifests against the original attention 01B artifacts. Both experts have identical safety predictions for each seed. Replaying the evaluator on the archived attention 01B scores matched its original LTT and fixed-quota curves for both experts, all three seeds and both objectives.

## Results

At a 35% LTT target budget, each cell gives the three-seed mean score in percentage points and the realised call rate in parentheses. SDs are computed across the three paired differences using the same convention as 01B.

| Expert | Metric | DV, 920 safety + 460 DV | Uncertainty, same 920 safety | Uncertainty, 1,380 safety | DV minus same-probe uncertainty | DV minus full-data uncertainty |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | Accuracy | 87.98 (18.16%) | 87.98 (20.68%) | 88.78 (10.47%) | 0.00 ± 0.37 | −0.80 ± 0.36 |
| Llama | Accuracy | 85.83 (13.03%) | 87.18 (0.97%) | 87.85 (1.22%) | −1.35 ± 1.10 | −2.02 ± 1.08 |
| Gemma | AUROC | 94.40 (10.47%) | 94.40 (0.00%) | 95.23 (0.04%) | 0.00 ± 0.58 | −0.83 ± 0.53 |
| Llama | AUROC | 94.35 (5.72%) | 94.26 (2.77%) | 95.11 (1.22%) | +0.09 ± 0.04 | −0.76 ± 0.25 |

The standalone 920-example safety probe reaches 87.22% accuracy and 94.40 AUROC. The 1,380-example probe reaches 88.06% and 95.22. The full-data uncertainty baseline has higher mean accuracy and AUROC for both experts at every calibrated budget tested.

With a fixed quota of 44 calls per full batch (36.44% realised), DV minus same-probe uncertainty gives +0.25 accuracy and +6.56 AUROC points for Gemma, and +3.57 accuracy and −0.76 AUROC points for Llama. At this quota the linear DV cascade reaches 87.35% accuracy with Gemma and 81.76% with Llama.

## Fixable errors and realised calls

On the 460 development examples reserved for DV, Gemma could fix 32.0 probe errors on average (6.96%) and Llama 28.3 (6.16%). The corresponding rates on the 920 safety-training examples were 1.09% and 0.91%. On the 793 held-out examples, Gemma could fix 64.3 errors and Llama 50.3.

At the 35% accuracy-selected target, Gemma DV made 144 calls, fixed 14.3 errors, and broke 8.3 correct predictions. Same-probe uncertainty made 164 calls, fixed 39.0 and broke 33.0. Each policy gained six correct answers. Llama DV made 103.3 calls, fixed 6.7 and broke 17.7. Same-probe uncertainty made 7.7 calls, fixed 1.3 and broke 1.7. Counts are means across seeds.

[Full budget sweep by seed](../../results/rebuttal/01b_linear/budget_sweep_by_seed.csv) · [Fixes, breaks and calls by seed](../../results/rebuttal/01b_linear/fixes_and_breaks_by_seed.csv)
