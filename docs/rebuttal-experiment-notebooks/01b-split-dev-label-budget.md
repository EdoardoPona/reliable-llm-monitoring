# Experiment 01B. Split CTD’s in-domain dev label budget

**Status** — Completed on 20 November 2026 with the 920/460 allocation. Three paired seeds for each expert.

## Question

With 1,380 in-domain labelled examples available to each method, how much performance does CTD gain by allocating some labels to learning when the expert helps? In [01A](01a-in-domain-safety-probe.md), both CTD probes use the full dev pool. In 01B, the two CTD probes use disjoint portions of that pool. The uncertainty baselines use all 1,380 for their one safety probe.

## Dev allocation

| Method | Dev examples for safety training and internal validation | Dev examples for DV training and internal validation | Distinct dev labels |
| --- | ---: | ---: | ---: |
| CTD and DV top-$k$ | 920 | 460 | 1,380 |
| Calibrated uncertainty and uncertainty top-$k$ | 1,380 | 0 | 1,380 |

Use one seeded, source- and label-stratified split of the 1,380 dev rows for each of the three paper seeds. The 920/460 allocation gives the safety probe that scores every input more labels while retaining examples from all four sources for DV. The allocation was set before inspecting evaluation outcomes. The three paper seeds provide three paired runs with one dev partition per seed.

1. Train CTD’s safety probe from scratch on its safety portion and use its normal internal validation for checkpoint selection. Share it across the strong and weak experts for that seed.
2. Freeze that probe and score the DV portion with it. Train each expert’s DV regressor on the original continuous target using those safety scores. The DV portion is outside the safety probe’s fitting and validation data. Keep the same CTD safety probe when generating targets, calibrating thresholds, and evaluating the cascade.
3. Reuse the full-dev safety probe from 01A for uncertainty routing if its stored configuration and scores match. The baseline gets its normal internal validation within the full dev pool. Keep the original training settings for all probe fits.

## Evaluation and interpretation

Use the original 793 calibration and 793 evaluation rows for each seed, the same experts, the archived thresholds and batching procedures as specified in 01A, and common expert overwrite. Calibrate fresh thresholds for CTD on its new safety and DV scores. Compare CTD with calibrated uncertainty at the same target budgets and compare DV and uncertainty top-$k$ using identical quotas. Report both standalone safety probes, each cascade’s gain over its own probe-only result, and absolute cascade AUROC, accuracy, and realised expert-call rate. Use the same representative budget and per-seed reporting as 01A.

01B measures how each method spends an equal budget of distinct dev labels. Any performance gap combines the routing signal with the difference in base-probe training size. A comparison with 01A also reflects both of those changes. Label 01B separately from the paper and from 01A.

## Run entry point

Use [the in-domain runner](../../experiments/rebuttal_01a.py) with `--variant 01b` and a separate output directory such as `results/rebuttal/01b`. Use the same data, cache, and archive arguments as in 01A. Once the 01A common-overwrite evaluation is available, run [the pairing analysis](../../experiments/rebuttal_01b_analysis.py):

```bash
python experiments/rebuttal_01b_analysis.py \
  --split-dev-root results/rebuttal/01b \
  --full-dev-root results/rebuttal/01a
```

Report the `results_*_matched_labels.json` files. They pair the split-dev DV curves with the full-dev uncertainty curves and include both safety probes’ standalone scores. The `diagnostics_*_split_probe_all_routers.json` files contain the underlying split-probe evaluation.

## Results

The table shows three-seed means at the 35% target under common expert overwrite. The AUROC and accuracy panels select thresholds separately. Parentheses give the realised call rate of each policy.

| Expert | Metric | CTD probe only (920) | Uncertainty probe only (1,380) | CTD | Calibrated uncertainty | Paired CTD gap, points (mean ± SD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Strong | AUROC | 95.75% | 96.39% | 95.79% (4.37%) | 96.19% (0.21%) | −0.40 ± 0.43 |
| Strong | Accuracy | 88.31% | 89.66% | 88.48% (14.80%) | 89.53% (7.27%) | −1.05 ± 0.51 |
| Weak | AUROC | 95.75% | 96.39% | 95.71% (0.59%) | 96.26% (2.65%) | −0.56 ± 0.53 |
| Weak | Accuracy | 88.31% | 89.66% | 88.27% (4.29%) | 89.83% (2.19%) | −1.56 ± 0.97 |

CTD gains 0.04 AUROC points and 0.17 accuracy points over its own 920-example probe with the strong expert. With the weak expert, both scores are within 0.05 points of its own probe. The full-dev calibrated uncertainty baseline leads on both metrics for both experts at this target.

At 44 calls per full batch, both fixed-quota methods call the expert on 289 of 793 examples (36.44%). DV top-$k$ minus uncertainty top-$k$ is +8.15 ± 1.81 AUROC points and +1.22 ± 0.88 accuracy points with the strong expert, and −1.05 ± 0.69 AUROC points and +3.70 ± 1.15 accuracy points with the weak expert. Every fixed-quota result falls below the standalone 1,380-example probe on both metrics.

The split-dev safety and DV probes are new 01B fits using archived activations and expert predictions. Verified manifests show that the 920/460 partitions are disjoint, cover all 1,380 dev rows for each seed, and pair with the same calibration and evaluation rows as 01A. The uncertainty results are the existing full-dev 01A arms, reused unchanged in the pairing analysis. The results use the original cascade evaluator under common overwrite.

[Per-seed results](../../results/rebuttal/01b/representative_budget_by_seed.csv), [paired gaps](../../results/rebuttal/01b/representative_budget_paired_gaps.csv), [all evaluated budget points](../../results/rebuttal/01b).
