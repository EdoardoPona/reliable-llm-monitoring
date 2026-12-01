# Accuracy control without Pareto filtering

KZGo Q3 asks whether removing Pareto filtering and using the full calibration sample reduces non-selection. The reported 34% abstention rate comes from the accuracy-control validation in Section 5.3.

## Original experiment

Reuse the paper’s synthetic-trained attention safety probe and continuous attention DV router from training seed 42. For each expert, reconstruct all 500 original calibration/evaluation splits using seeds 1000–1499 on its fixed 1,586-example external pool. Each trial has 793 calibration and 793 evaluation examples. The target accuracy is 80% with Gemma and 78% with Llama, at 90% confidence. The original 100-point DV threshold grid is defined from the 1,380 development predictions.

Replay the existing Pareto implementation for every original trial and verify each recorded result against the [archived validation](../../results/ltt_coverage_validation/20260723_221318/accuracy_guarantee_validation.json). It uses 237 examples for Pareto filtering and ordering by empirical accuracy risk, 556 for accuracy-risk testing, and the original Hoeffding–Bentkus bound. It selects the certified policy with the lowest optimisation-set call rate.

## New comparison

The [experiment driver](../../experiments/rebuttal_no_pareto_performance.py) retains the same fitted probes, development-defined grid, split seeds, expert overwrite, final classification threshold, accuracy-risk bound and target accuracies. Its new selector removes Pareto filtering.

Test all 100 thresholds in ascending threshold order, from more delegation to less delegation. This order is fixed before seeing any calibration examples. Accuracy can be non-monotone in this order, so an early failure can block certification of later thresholds. Use all 793 calibration examples for the accuracy tests. Among the certified prefix, select the policy with the lowest call rate measured on those same examples. If the first test fails, return no policy.

This ablation changes candidate filtering, candidate order, and the allocation of calibration data. It measures their combined effect. It uses the existing fixed-sequence and threshold-selection implementations. The accuracy family, testing level and score grid are identical to the original experiment.

Report policy-return and abstention rates over all 500 paired trials, the fraction of all trials returning a policy below the held-out accuracy target, the corresponding conditional fraction among returned policies, and mean held-out accuracy and calls among returned policies. The held-out violation fractions use finite-sample accuracy as a proxy for population accuracy. Variability across the 500 splits conditions on one fitted model and one fixed external pool per expert.

## Results

Every Pareto replay matched the archived original trial, including its empirical-selector comparison. There are 500 paired splits per expert. The new no-Pareto arm reuses the original fitted probes and threshold grid.

| Expert | Required accuracy | Pareto abstentions | No-Pareto abstentions |
| --- | ---: | ---: | ---: |
| Gemma | 80% | 170/500 (34.0%) | 20/500 (4.0%) |
| Llama | 78% | 79/500 (15.8%) | 500/500 (100.0%) |

For Gemma, both procedures returned a policy on 329 splits. Only no-Pareto returned a policy on 151 splits, only Pareto on one split, and neither on 19 splits.

The following means and SDs condition on a policy being returned by that procedure. The two procedures consequently average different trial subsets.

| Expert | Procedure | Returned policies | Held-out accuracy | Held-out calls | Below target, among all trials | Below target, among returned policies |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | Pareto | 330 | 82.35 ± 1.58% | 45.25 ± 22.13% | 28/500 (5.6%) | 28/330 (8.48%) |
| Gemma | No Pareto | 480 | 82.63 ± 1.71% | 43.82 ± 19.58% | 32/500 (6.4%) | 32/480 (6.67%) |
| Llama | Pareto | 421 | 81.35 ± 2.01% | 23.32 ± 7.49% | 24/500 (4.8%) | 24/421 (5.70%) |
| Llama | No Pareto | 0 | — | — | — | — |

On the 329 Gemma splits where both procedures returned a policy, Pareto averaged 82.34% held-out accuracy and 45.08% calls. No-Pareto averaged 82.23% and 38.60%. Its mean paired differences were −0.11 accuracy points and −6.48 call-rate points.

AUROC is a secondary held-out metric for the same accuracy-certified policies. These values were computed from the saved selected thresholds and source predictions, with accuracy and call rates checked against every original trial. Means and SDs below condition on each procedure returning a policy.

| Expert | Pareto AUROC | No-Pareto AUROC |
| --- | ---: | ---: |
| Gemma | 90.61 ± 0.94 (330 policies) | 90.71 ± 0.86 (480 policies) |
| Llama | 88.99 ± 1.20 (421 policies) | — (0 policies) |

On the same 329 Gemma splits where both returned a policy, Pareto averaged 90.60 ± 0.93 AUROC and no-Pareto averaged 90.55 ± 0.78. The paired no-Pareto-minus-Pareto AUROC difference was −0.05 ± 0.66 points. The small overall mean increase conditions on a different set of returned policies.

On the 151 Gemma splits where only no-Pareto returned a policy, its mean held-out accuracy was 83.51%, AUROC 91.06 and call rate 55.20%. Four of those policies fell below the 80% held-out accuracy target. These additional policies use more delegation than the no-Pareto policies on the 329 jointly certified splits (38.60% calls), while attaining higher mean accuracy. Among the 329 common splits, no-Pareto used fewer calls than Pareto in 192, the same number in 47 and more calls in 90.

[AUROC summaries](../../results/rebuttal/no_pareto_performance/auroc_summary.csv) · [Per-trial AUROC](../../results/rebuttal/no_pareto_performance/auroc_by_trial.csv)

## Why the experts differ

The first threshold delegates all calibration examples with Gemma. Its observed accuracy across trials ranges from 81.59% to 86.76%. Twenty trials fail the first accuracy test, accounting for all twenty no-Pareto abstentions. Using 793 testing examples allows certification in many trials where the original 556-example Pareto test did not return a policy.

A first-test audit quantifies the effects of the starting candidate and testing sample. The middle row evaluates the fixed all-Gemma policy on each trial’s existing 556-example testing subset. It is a diagnostic of the first test.

| Starting policy | Testing examples | First-test failures |
| --- | ---: | ---: |
| Original Pareto-selected starting policy | 556 | 170/500 (34.0%) |
| Delegate everything to Gemma | 556 | 79/500 (15.8%) |
| Delegate everything to Gemma | 793 | 20/500 (4.0%) |

The Pareto-selected starting policy averages 85.11% accuracy on the 237 optimisation examples and 83.50% on the independent testing subset. The fixed all-Gemma policy averages 84.23% on that testing subset. The all-Gemma threshold is removed from the Pareto candidate set in 486/500 trials because another candidate empirically dominates it on the optimisation examples.

With the original accuracy bound and confidence, a fixed policy needs at least 462/556 correct classifications (83.09%) to certify the 80% target, compared with 656/793 (82.72%) on the full calibration sample. Once the first threshold is certified, later fixed-sequence failures stop additional certifications while leaving the already certified prefix available. Abstention therefore depends entirely on the first test passing.

[First-test diagnostics for all 500 Gemma splits](../../results/rebuttal/no_pareto_performance/strong_first_test_diagnostics.csv)

With Llama, the first threshold delegates 99.75–100% of calibration examples. Its calibration accuracy ranges from 51.95% to 59.14%, well below the 78% target. All 500 trials therefore fail immediately. The original Pareto procedure uses its independent optimisation sample to start testing candidates with low estimated accuracy risk, which can lie in the middle of the threshold range.

This result shows the importance of testing order in non-monotone accuracy control. The strong-expert result supports full-calibration testing in this particular fixed order. The weak-expert failure is specific to starting with maximal delegation. This ablation combines removing the learned ordering and filtering with increasing the testing sample.

[Abstention figure](../../results/rebuttal/no_pareto_performance/abstention_comparison.png) · [Summary](../../results/rebuttal/no_pareto_performance/summary.csv) · [Paired availability](../../results/rebuttal/no_pareto_performance/paired_availability.csv) · [All paired trial results](../../results/rebuttal/no_pareto_performance/trials.csv)
