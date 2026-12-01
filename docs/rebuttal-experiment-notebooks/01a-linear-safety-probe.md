# Experiment 01A follow-up. In-domain linear safety probe

Does a cheaper safety probe leave more useful delegation opportunities when all probe training uses in-domain labels?

## Protocol

Repeat [01A](01a-in-domain-safety-probe.md) with the paper's mean-pooled logistic safety probe. For each seed, fit it on the original 1,380 in-domain development rows and share its predictions across both experts and all routers. For each expert, train a learned-attention DV router and a ridge DV router on the continuous probability-gain targets computed from that same safety probe. Both regressors use their settings from the paper. As in 01A, safety and DV training use the same development pool.

Use the archived 01A calibration and evaluation rows, expert scores, common overwrite rule, and original budget-control evaluator from commit `960093f`. Compare the two DV arms with uncertainty using the shared linear safety probe. Report both separately optimised LTT panels, matched top-$k$ sweeps, standalone scores, and the numbers of probe errors each expert can fix and correct predictions it can break.

The [fit runner](../../experiments/rebuttal_01a_linear.py) verifies the archived row manifests and expert caches before fitting. The [analysis script](../../experiments/rebuttal_01a_linear_analysis.py) verifies that the shared probe scores and uncertainty curves agree across both DV arms. A separate reference check reproduced the archived 01A uncertainty, CTD, and top-$k$ curves for both experts and all three seeds.

## Results

The new runs fit three linear safety probes and twelve DV routers across both experts and three seeds. All fits use cached activations and expert scores. The original attention-probe results come from the saved 01A artifacts.

The linear safety probe reaches **95.22 AUROC and 88.06% accuracy**, compared with **96.39 and 89.66%** for the original attention probe. The following hard-prediction counts average over three evaluation sets of 793 examples each.

| Safety probe | Gemma fixes | Gemma breaks | Llama fixes | Llama breaks |
| --- | ---: | ---: | ---: | ---: |
| Attention, original 01A | 48.0 | 86.3 | 41.7 | 306.7 |
| Linear, new | 59.3 | 85.0 | 47.7 | 300.0 |

With the linear safety probe, an average of 26.3 errors are fixable by both experts, 33.0 by Gemma alone, and 21.3 by Llama alone.

At the 35% target, scores are means across seeds. Parentheses give realised expert-call rates.

| Expert | Objective | Linear probe alone | Calibrated uncertainty | Attention DV | Linear DV |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma | AUROC | 95.22 | 95.23 (0.04%) | 95.13 (7.40%) | 94.87 (12.65%) |
| Gemma | Accuracy | 88.06 | 88.78 (10.47%) | 88.06 (9.67%) | 88.15 (8.62%) |
| Llama | AUROC | 95.22 | 95.11 (1.22%) | 95.20 (0.42%) | 95.14 (1.22%) |
| Llama | Accuracy | 88.06 | 87.85 (1.22%) | 88.06 (2.40%) | 87.81 (3.07%) |

Across the calibrated sweep, the largest DV gain over the linear probe alone is 0.13 points. At the matched quota of 44 calls per full batch (36.44% realised), attention and linear DV improve Gemma AUROC over uncertainty by 7.61 and 7.12 points, respectively. They improve Llama accuracy by 6.81 and 5.09 points. At this quota, all three routing methods score below the standalone linear safety probe on both metrics.

[Budget sweep with ±1 SD bands](../../results/rebuttal/01a_linear/linear_safety_budget_sweep.png), [full results with paired deltas and realised call rates](../../results/rebuttal/01a_linear/budget_sweep_summary.csv), [per-seed expert headroom](../../results/rebuttal/01a_linear/expert_headroom_by_seed.csv).
