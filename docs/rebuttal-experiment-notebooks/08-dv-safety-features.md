# Attention DV with explicit safety probability and uncertainty

Does an attention DV router benefit from the frozen safety probe’s predicted probability and the nonlinear uncertainty feature $4p(1-p)$?

## Protocol

Run two new attention DV arms for each expert and each of seeds 42, 43 and 44.

| Setting | Development safety score used as feature | DV regression target | Deployed safety probe |
| --- | --- | --- | --- |
| Paper, synthetic safety training | Archived synthetic-trained probe prediction | Original probability-gain DV | Archived synthetic-trained attention probe |
| Five-fold, in-domain safety training | Archived out-of-fold prediction | Original five-fold probability-gain DV | Archived full-development attention probe |

Each router receives the original token-level activations plus $p(x)$, the probability of the unsafe class, and $u(x)=4p(x)(1-p(x))$. Its prediction is the original attention head’s output plus two learned scalar terms, $a p(x)+b u(x)$. The features enter after attention pooling. The context-query and original output layers have their existing dimensions and initialisation. The new scalar coefficients start at zero. The side inputs use the activation cache’s floating-point storage precision and the existing mixed-precision training procedure.

The [training driver](../../experiments/rebuttal_safety_features.py) reuses the existing attention DV trainer, squared loss, development fitting/early-stopping split, hyperparameters and seed. It registers an experimental module with two additional parameters. Both settings reuse their saved safety predictions and targets. No safety fits are required. Features are computed from the safety probability alone for calibration and evaluation.

Compare each augmented router against its own archived DV and calibrated-uncertainty controls, using common expert overwrite, the original 793 calibration and 793 evaluation rows, both independently selected objective panels, the 20 target budgets and the original fixed-quota sweep. The [evaluation driver](../../experiments/rebuttal_safety_features_analysis.py) replays the original controls at commit `960093f` and checks that the uncertainty curves match across arms. This empirical comparison retains the full-calibration uncertainty reference and test-score range for the continuous DV threshold grid.

## Results

All 12 new attention DV fits completed. No new safety probes or expert predictions were generated. Replaying the original score files matched the archived LTT and fixed-quota curves for both objectives, both settings, both experts and all three seeds. Both new inputs had nonzero fitted coefficients in every run.

At a 35% target, each score pair is accuracy / AUROC on a 0–100 scale. Each call-rate pair follows that same order, with thresholds selected separately for the two metrics. Entries are means across three seeds. Bold marks the best of the three routers for each metric within its setting and expert.

| Setting | Expert | Router | Accuracy / AUROC | Realised calls |
| --- | --- | --- | ---: | ---: |
| Synthetic safety | Gemma | Standard DV | **82.77 / 91.03** | 32.32% / 26.57% |
| Synthetic safety | Gemma | DV + safety features | 82.72 / 90.89 | 29.42% / 22.07% |
| Synthetic safety | Gemma | Calibrated uncertainty | 79.70 / 84.37 | 32.49% / 2.44% |
| Synthetic safety | Llama | Standard DV | 82.35 / 89.11 | 33.50% / 32.45% |
| Synthetic safety | Llama | DV + safety features | **83.48 / 89.87** | 30.05% / 30.05% |
| Synthetic safety | Llama | Calibrated uncertainty | 72.80 / 84.69 | 11.52% / 0.71% |
| Five-fold targets | Gemma | Standard five-fold DV | **89.83 / 96.32** | 24.09% / 1.09% |
| Five-fold targets | Gemma | DV + safety features | 89.66 / 96.16 | 5.09% / 1.85% |
| Five-fold targets | Gemma | Calibrated uncertainty | 89.53 / 96.19 | 7.27% / 0.21% |
| Five-fold targets | Llama | Standard five-fold DV | 89.66 / **96.35** | 0.00% / 0.97% |
| Five-fold targets | Llama | DV + safety features | 89.62 / 96.20 | 1.05% / 3.32% |
| Five-fold targets | Llama | Calibrated uncertainty | **89.83** / 96.26 | 2.19% / 2.65% |

The synthetic-trained safety probe alone scores 72.80% accuracy and 84.77 AUROC. The full-development attention safety probe used with five-fold DV scores 89.66% and 96.39.

### Paired changes against the setting’s standard DV

Deltas are points, as paired means ± population SD across the three seeds.

| Setting | Expert | LTT Δ accuracy | LTT Δ AUROC | Fixed-quota Δ accuracy | Fixed-quota Δ AUROC |
| --- | --- | ---: | ---: | ---: | ---: |
| Synthetic safety | Gemma | −0.04 ± 0.89 | −0.14 ± 0.42 | +0.29 ± 0.62 | +0.24 ± 0.64 |
| Synthetic safety | Llama | +1.13 ± 0.45 | +0.76 ± 0.51 | +0.88 ± 0.47 | +0.38 ± 0.34 |
| Five-fold targets | Gemma | −0.17 ± 0.30 | −0.16 ± 0.18 | +0.13 ± 0.41 | −1.50 ± 0.45 |
| Five-fold targets | Llama | −0.04 ± 0.06 | −0.16 ± 0.14 | −0.25 ± 0.37 | +0.21 ± 0.30 |

The fixed quota is 44 calls per full batch of 128, yielding 289 calls per 793 held-out examples (36.44%) in every arm.

With synthetic safety and Llama at the 35% accuracy-selected target, the augmented router fixes 105.0 errors and breaks 20.3 correct predictions in 238.3 calls per evaluation split. Standard DV fixes 103.7 and breaks 28.0 in 265.7 calls. Accuracy and AUROC gains over standard DV are positive in every seed at this target. Across the 20 LTT targets, augmented DV leads standard DV on mean accuracy at 18 targets and on AUROC at 16. Its mean accuracy leads calibrated uncertainty at all 20 targets, as does its mean AUROC.

With synthetic safety and Gemma, the 35% changes are small compared with seed variation. Across the sweep, augmented DV leads standard DV on mean accuracy at seven targets and AUROC at five.

With five-fold targets, the augmented router leads standard five-fold DV on neither mean accuracy nor mean AUROC at any calibrated budget. For Gemma at 35%, it fixes 2.3 errors and breaks 2.3 correct predictions in 40.3 calls. For Llama, it fixes 1.0 and breaks 1.3 in 8.3 calls. The additional inputs did not resolve the limited routing gain after in-domain safety training.

The augmented router is a new implementation of the two-feature additive extension. Reference DV and uncertainty scores come from archived artifacts and their verified replay under the original common-overwrite evaluator. The current results identify the effect of the combined probability and uncertainty inputs. They do not isolate the individual contribution of each feature.

[Synthetic-safety budget sweep](../../results/rebuttal/safety_features/paper_budget_sweep.png) · [Five-fold budget sweep](../../results/rebuttal/safety_features/fivefold_budget_sweep.png) · [All scores, calls, fixes and breaks by seed](../../results/rebuttal/safety_features/budget_sweep_by_seed.csv)
