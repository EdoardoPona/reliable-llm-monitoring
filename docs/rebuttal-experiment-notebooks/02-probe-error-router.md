# Experiment 2. Route using predicted safety-probe error

**Status** — Completed on 23 November 2026. Three shared probe-error fits, each evaluated with both experts.

## Question

Rcv4 Q1 asks whether the DV probe gains from learning where an expert helps or from learning where the frozen safety probe struggles on in-domain inputs. Compare the original DV router with a router trained to predict the frozen probe’s error from the same activations and dev labels. Also quantify how much of the strong-expert Figure 3 gap remains under the existing common score-merging controls.

## Matched training

Use the `attention_attention` setting in [the paper’s experiment configuration](../../experiments/configs/probe_ablation.yaml), with seeds 42, 43, and 44. For each seed, load `dev_probe`, `dev_labels`, and the test score arrays from `results/probe_ablation/cuda_run/{strong,weak}/attention_attention/seed_{42,43,44}/scores.npz`. The saved strong and weak runs have identical safety-score, label, and test source-tag arrays for each seed. Reconstruct the original dev and test rows in their saved order and verify that the row IDs align with the layer-11 Llama-3.2-1B-Instruct token activations and masks before fitting a shared router.

For each of the same 1,380 dev examples available to the DV probe, compute the soft error of the original synthetic-trained safety probe:

$$
e_{\mathrm{probe}}(x,y)=1-p_{\mathrm{probe}}(y\mid x).
$$

Here $p_{\mathrm{probe}}(y\mid x)$ is the probability assigned to the observed label. This target ranges from zero to one and is larger when the probe assigns less probability to the correct class. It is the DV target obtained by assigning the expert a correct-class probability of one on every example. The existing DV router uses the actual expert's correct-class probability, so this comparison varies the training target while holding the underlying probe and inputs fixed.

1. Fit the existing [learned-attention DV regressor](../../reliable_monitoring/dv_probes.py) to $e_{\mathrm{probe}}$ with squared loss. Match the original DV regressor’s architecture, settings, seeded initialisation and dev train/validation indices. These are batch size 256, validation batch size 128, at most 50 epochs, cosine learning rate $5\times10^{-3}$ to $10^{-4}$, weight decay $10^{-3}$, patience 10, and a 10% internal dev validation split. Keep the same continuous scalar output. The new target uses the label and frozen probe score only.
2. Fit one error router per seed and score the original calibration and evaluation rows. The fitted score at inference uses activations alone. Use the same score arrays for both experts and select thresholds separately for each expert, as the preferred candidates can depend on how the expert changes predictions.
3. Reuse the saved per-expert DV predictions, expert predictions and original safety scores for the reference arms. Every arm uses the original frozen safety probe.

## Cascade evaluation

Use the original 1,586 test examples per seed, with the same row order and seeds for the 793/793 calibration and evaluation split and the 237/556 optimisation and LTT split. Use the [existing calibration and batching code](../../experiments/dv_cascade_comparison.py). Keep the same 100-point continuous-score grid construction for the error and DV scores, the same Pareto objectives for the AUROC and accuracy panels, and the same fixed-sequence LTT procedure for the expert-call budget at 90% confidence. Reuse the archived LTT budget sweep from 0.05 through 1.00 and the original top-$k$ grid, evaluation order, and batches of 128.

| Comparison | Arms | Score merging |
| --- | --- | --- |
| Primary test of the training target | Original CTD vs calibrated probe-error router | Expert overwrite for both |
| Fixed-quota check | Original DV top-$k$ vs probe-error top-$k$ | Expert overwrite for both |
| Figure 3 context | Original CTD, DV top-$k$, calibrated uncertainty, and uncertainty top-$k$ | Original method-specific rules, common overwrite, and common averaging, shown separately |

For the Figure 3 context, start from the existing strong-expert per-seed results in `results_roc_auc_error_method_specific.json`, `results_roc_auc_error_replace.json`, and `results_roc_auc_error_avg.json` within the archived cell directories. Use each protocol’s own calibrated threshold. This part of the response should draw on the saved supplement controls if their provenance and row alignment are verified.

The archived continuous grid uses the minimum and maximum scores across the full external test pool, including unlabelled evaluation scores. Retain that convention equally for DV and probe error in the empirical comparison. The archived uncertainty results also use the full calibration half as their CDF reference. Record these dependencies when reporting results. Any comparison with independently fixed grids or CDF references needs separate approval and paired reruns of the affected methods.

## Results to record

- For both experts, report the per-seed and mean AUROC, accuracy at score $\ge 0.5$, and realised delegation rate. At the representative budget of 0.35, show the paired CTD-minus-error-router difference in AUROC and accuracy points and its standard deviation over seeds. For the fixed-quota check use the nearest archived point, $k=44$ of 128 (34.375% nominal), and report the realised rate. Use the full curves to show where the gap opens or closes.
- For the strong expert, report the CTD-minus-uncertainty-top-$k$ and DV-top-$k$-minus-uncertainty-top-$k$ AUROC gaps under the original and common merge rules. That answers the separate Figure 3 part of Rcv4 Q1. Keep these gaps distinct from the CTD-minus-error-router contrast.
- If the error router closes much of the gap for the strong expert, report how much signal can be recovered from the safety probe’s errors alone. If DV retains a gap, especially with the weak expert, report the incremental gain from this expert-aware target under the matched comparison.
- Record the saved reference artifacts and new fit metadata, row manifests, scores, thresholds, and metrics. Label the original paper and supplement results, any reruns, and the new error-router results by provenance.

## Results

The calibrated results use the 35% target, with objectives selected separately for AUROC and accuracy. Parentheses give realised calls. Fixed-quota results use 289 calls per 793 evaluation examples (36.44%) for both routers. The gap columns report the difference in cascade performance between the DV and probe-error routing signals. Positive values mean that DV routing achieved higher AUROC or accuracy. Entries give the paired mean difference in percentage points ± one standard deviation across three seeds.

| Expert | Metric | Calibrated DV | Calibrated probe error | Calibrated gap | Fixed-quota gap |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma | AUROC | 91.03% (26.57%) | 86.78% (14.17%) | +4.25 ± 1.50 | +4.51 ± 1.10 |
| Gemma | Accuracy | 82.77% (32.32%) | 81.84% (30.26%) | +0.92 ± 0.16 | +0.55 ± 0.83 |
| Llama | AUROC | 89.11% (32.45%) | 87.49% (22.74%) | +1.62 ± 0.94 | +1.35 ± 0.67 |
| Llama | Accuracy | 82.35% (33.50%) | 79.99% (24.00%) | +2.35 ± 0.74 | +2.10 ± 0.72 |

Probe-error training recovers part of the gain over uncertainty. At the same quota with Gemma, probe error improves on uncertainty by 2.59 AUROC points and DV improves on uncertainty by 7.10 points. With Llama, probe error improves on uncertainty by 8.24 accuracy points and DV improves on uncertainty by 10.34 points. The DV advantage over probe error is positive at all 18 archived fixed-quota points within the nominal 5–95% range for Gemma AUROC and Llama accuracy.

The archived Figure 3 comparison also retains a strong-expert AUROC gap under the existing common merge rules. These gaps use the 35% CTD target and the nearest archived top-$k$ point.

| Archived score merging | CTD minus uncertainty top-$k$ | DV top-$k$ minus uncertainty top-$k$ |
| --- | ---: | ---: |
| Method-specific rules | +4.03 | +3.76 |
| Common overwrite | +7.37 | +7.10 |
| Common averaging | +4.32 | +4.40 |

The three probe-error routers are new fits. Each seed uses identical probe-error scores for both experts. The original DV predictions and merge-control results come from the archived paper runs. Verified manifests match the original rows and splits, and the existing evaluator reproduced the archived common-overwrite uncertainty and oracle curves. Training used cached activations and the frozen safety probe’s saved predictions.

[Full sweep](../../results/rebuttal/probe_error/probe_error_sweep.png), [per-seed results](../../results/rebuttal/probe_error/representative_budget_by_seed.csv), [paired curves](../../results/rebuttal/probe_error/paired_curves.json).

## Run entry point

Use [the probe-error runner](../../experiments/rebuttal_probe_error.py) with the archived scores and cached activations.

```bash
python experiments/rebuttal_probe_error.py \
  --reference-root results/probe_ablation/cuda_run \
  --output-dir results/rebuttal/probe_error \
  fit --data-dir /path/to/data --cache-root /path/to/cache

python experiments/rebuttal_probe_error.py \
  --reference-root results/probe_ablation/cuda_run \
  --output-dir results/rebuttal/probe_error \
  evaluate
```
