# Five-fold delegation-value training with linear probes

Does predicting the delegation value of a safety probe on development examples it has never seen improve routing relative to [01A-linear](01a-linear-safety-probe.md)?

## Protocol

For each of seeds 42, 43 and 44, split the 1,380 original in-domain development rows into five shuffled folds stratified by source and label. Fit the paper’s linear logistic safety probe on four folds (1,104 rows) and score the fifth (276 rows). Repeat until each row has one out-of-fold safety prediction. The fold probes serve only to generate training targets.

For each expert, fit one ridge DV router on all 1,380 mean-pooled layer-11 activations. Its target is the expert’s probability of the correct class minus the out-of-fold safety probe’s probability of that class. Use the archived 01A full-development safety predictions for every final cascade. Compare with the archived 01A linear DV and uncertainty policies using the same final safety scores, cached expert scores, expert overwrite, calibration and evaluation rows.

The [fit driver](../../experiments/rebuttal_fivefold_linear.py) adds the out-of-fold target construction and records each row’s fold and training target. There were 15 temporary safety fits and six new DV fits. The [evaluation driver](../../experiments/rebuttal_fivefold_linear_analysis.py) uses the cascade evaluator from paper commit `960093f`. The empirical comparison retains the archived full-calibration uncertainty reference and the DV threshold grid derived from unlabelled test-pool scores. Accuracy and AUROC use their separately selected thresholds. Replaying both objectives on the original 01A-linear scores matched the archived LTT and top-k curves for all six expert/seed combinations. Calibrated uncertainty was identical in the original and five-fold arms.

## Training signal

Numbers of fixable hard errors are three-seed means. Each fix is a case on which the safety probe is wrong and the expert is correct. The continuous target also captures changes in probability when both make the same hard prediction.

| Safety predictions | Examples | Safety accuracy | Gemma could fix | Llama could fix |
| --- | ---: | ---: | ---: | ---: |
| 01A development, in sample | 1,380 | 97.10% | 20.7 (1.50%) | 19.3 (1.40%) |
| Five-fold development, out of fold | 1,380 | 89.25% | 90.0 (6.52%) | 80.0 (5.80%) |
| Full-data safety probe, held-out evaluation | 793 | 88.06% | 59.3 (7.48%) | 47.7 (6.01%) |

## Held-out performance

At the 35% LTT target budget, results are means across three seeds. Parentheses give realised call rates. Deltas are five-fold DV minus the respective comparator, in points, with the population standard deviation of the three paired seed differences.

| Expert | Objective | Five-fold DV | Original 01A DV | Uncertainty | Δ vs original DV | Δ vs uncertainty |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | Accuracy | 88.10 (9.00%) | 88.15 (8.62%) | 88.78 (10.47%) | −0.04 ± 0.33 | −0.67 ± 0.60 |
| Gemma | AUROC | 95.00 (12.19%) | 94.87 (12.65%) | 95.23 (0.04%) | +0.13 ± 0.21 | −0.23 ± 0.67 |
| Llama | Accuracy | 87.98 (1.47%) | 87.81 (3.07%) | 87.85 (1.22%) | +0.17 ± 0.24 | +0.13 ± 0.18 |
| Llama | AUROC | 95.07 (1.60%) | 95.14 (1.22%) | 95.11 (1.22%) | −0.07 ± 0.15 | −0.04 ± 0.26 |

The standalone safety probe scores 88.06% accuracy and 95.22 AUROC. With the accuracy-selected threshold, Gemma five-fold DV makes 71.3 calls, fixes 4.7 errors and breaks 4.3 correct predictions per evaluation split. Original DV fixes 3.0 and breaks 2.3. Uncertainty fixes 21.3 and breaks 15.7. With Llama, five-fold DV makes 11.7 calls, fixes 0.7 errors and breaks 1.3 correct predictions. Original DV fixes 0.7 and breaks 2.7.

Across all 20 calibrated budgets, Gemma five-fold DV gains 0.04 to 0.29 accuracy points over zero calls. It leads uncertainty at the 5% and 10% targets. Llama five-fold DV gains 0.13 to 0.21 points over uncertainty, while its accuracy ranges from 0.08 points below zero calls to a tie.

When all routers make 289 calls per 793 examples (44 per full batch), five-fold minus original DV accuracy is +0.34 points with Gemma and −0.88 with Llama. Five-fold minus uncertainty accuracy is +0.46 and +4.20 points respectively. The corresponding five-fold minus original DV AUROC differences are −0.09 and −0.31 points.

## Interpretation

The five-fold targets yield training fix rates much closer to those measured on held-out inputs. This produces little change in calibrated end-to-end performance under these linear probe settings. The fold probes use fewer training examples than the final safety probe. Only the safety prediction used for each training target is out of fold. The DV router fits all 1,380 targets, so its development fit remains in sample.

[All budgets and held-out fixes and breaks by seed](../../results/rebuttal/fivefold_linear/budget_sweep_by_seed.csv) · [Training and held-out fixable errors by seed](../../results/rebuttal/fivefold_linear/headroom_by_seed.csv)
