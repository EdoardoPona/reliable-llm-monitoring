# Experiment 01A. Compare routers with a shared in-domain safety probe

**Status** — Completed on 20 November 2026. Three paired seeds for each expert.

## Question

KZGo Q1 asks whether CTD retains its advantage when the safety probe and delegation-value (DV) probe get the same in-domain supervision. Train one safety probe from scratch on the in-domain development pool and share it across CTD and the uncertainty baselines. Train DV on the same development pool using this safety probe, then calibrate the threshold-based routers on the existing in-domain calibration split. This is a new comparison alongside the paper’s original synthetic-trained safety-probe results.

## Data and reference runs

Use the learned-attention setup in [the paper’s experiment configuration](../../experiments/configs/probe_ablation.yaml) and the saved `attention_attention` scores and metrics under `results/probe_ablation/cuda_run/{strong,weak}/attention_attention/seed_{42,43,44}/`. The safety probe uses layer-11 token activations from Llama-3.2-1B-Instruct. The experts are Gemma-3-27B-IT and Llama-3.2-1B-Instruct.

| Data | Count per seed | Role |
| --- | ---: | --- |
| In-domain development set | 1,380 | Train and select checkpoints for the shared safety probe and each expert’s DV probe |
| In-domain test pool | 1,586 | 793 for threshold selection and 793 for final evaluation |
| Threshold-selection pool | 793 | 237 for Pareto optimisation and 556 for Learn-then-Test (LTT), using the implementation’s rounding |

Reconstruct the original rows and order per seed with the configured source files and per-source cap of 500. The dev counts are 500 Anthropic HH, 278 MTSamples, 274 MTS-Dialog, and 328 ToolACE. The test counts are 500, 500, 86, and 500, respectively. Reuse the seed-specific calibration, evaluation, and LTT indices. Save the source file and row identifiers alongside the new scores and check alignment with the saved labels, source tags, and expert scores.

## In-domain probe training

1. For each paper seed (42, 43, 44), initialise fresh weights for the learned-attention safety probe and train it with binary cross-entropy on the in-domain dev labels. Train the attention pooling and classification head on the frozen Llama activations. Use the existing safety-probe hyperparameters and its seeded 10% internal validation split (1,242 examples for fitting, 138 for early stopping). Share this exact fitted probe across all routers and both experts for that seed.
2. Score the dev examples with the shared safety probe. For each expert separately, compute the original DV target, $p_{\mathrm{expert}}(y\mid x)-p_{\mathrm{probe}}(y\mid x)$, using the cached expert prediction and the **new in-domain probe’s** prediction for the labelled class. Train the existing learned-attention DV regressor on these targets with squared loss, using its original configuration and seeded internal dev validation split.
3. Score the original test pool with the shared safety probe and each expert’s fitted DV probe. Save the new scores alongside the matching archived expert scores and split indices. Use [the existing trainers and score-generation code](../../experiments/probe_ablation.py).

In this first pass, some DV training targets use safety scores from examples that also fitted the safety probe. If the safety probe overfits those examples, the targets can understate how often delegation helps on fresh inputs. The calibration and evaluation rows are held out from both probe fits. An out-of-fold target check would be a separate follow-up if needed.

[Experiment 01B](01b-split-dev-label-budget.md) proposes a disjoint allocation of the same dev label budget.

## Cascade evaluation

Every arm below uses the same in-domain safety scores. Use common expert overwrite for the main comparison, following the supplement’s existing control. Compare methods with the same routing mechanism to measure the effect of the routing signal.

| Comparison | Arms |
| --- | --- |
| Calibrated thresholds | CTD (in-domain DV) vs calibrated uncertainty |
| Batched fixed quotas | DV top-$k$ vs uncertainty top-$k$ |
| Standalone performance | Shared in-domain safety probe and expert-only scores |

Use the [saved-score evaluator](../../experiments/probe_ablation_analysis.py) and the [existing calibration and batching code](../../experiments/dv_cascade_comparison.py). Compute uncertainty from the shared probe’s scores and select fresh CTD and uncertainty thresholds on the same calibration rows for each seed and expert. Use the paper’s 100-point threshold construction, Pareto filtering, fixed-sequence LTT at 90% confidence for the expected delegation rate, and separate AUROC and accuracy optimisation panels. Reuse the archived 20-point LTT sweep from 0.05 through 1.00 and the top-$k$ sweep with batches of 128, including the original batch order and final-batch handling.

Record two dependencies of the archived evaluator when presenting this empirical comparison. The uncertainty CDF uses the whole calibration half, including the LTT subset, as raised in 99u2 Q1. The continuous DV grid uses the range of unlabelled scores across the full test pool. Any change to those conventions belongs in a separately approved comparison.

## Results to record

- For each expert and seed, report AUROC, accuracy at score $\ge 0.5$, and realised delegation rate. Show the full curves and a compact table at the paper’s representative budget of 0.35. The calibrated curve has an exact 0.35 point. The nearest archived top-$k$ point is $k=44$ of 128 (34.375% nominal), so label its nominal budget and report its measured rate.
- At that budget, report CTD’s gap over each uncertainty baseline, and also report DV top-$k$ minus uncertainty top-$k$ to match the routing mechanism. Give AUROC and accuracy differences as paired means and standard deviations over the three seeds. Include the shared probe’s standalone performance and use the archived common-overwrite results as context for how the gaps compare with the original training setup.
- Record the training configuration, seeds, row manifests, selected thresholds, and output locations. Label the archived paper results and the new in-domain comparison by provenance.

## Run entry point

Use [the 01A runner](../../experiments/rebuttal_01a.py) from the repository root. Set the paths to the original data, activation and expert-score caches, archived attention run, and a new output directory.

```bash
python experiments/rebuttal_01a.py \
  --data-dir /path/to/data \
  --cache-root /path/to/cache \
  --reference-root results/probe_ablation/cuda_run \
  --output-dir results/rebuttal/01a

python experiments/probe_ablation_analysis.py results/rebuttal/01a --merge-strategy replace
```

The runner validates the original row order, reuses cached expert scores, and verifies those scores against the archive before saving each cell. Add `--check-only` to validate the dataset and archived score alignment before submitting a training job.

## Results

The table shows three-seed means at the 35% target under common expert overwrite. The AUROC and accuracy panels select thresholds separately. Parentheses give the realised call rate of each policy.

| Expert | Metric | Shared probe only | CTD | Calibrated uncertainty | Paired CTD gap, points (mean ± SD) |
| --- | --- | ---: | ---: | ---: | ---: |
| Strong | AUROC | 96.39% | 96.24% (3.91%) | 96.19% (0.21%) | +0.05 ± 0.31 |
| Strong | Accuracy | 89.66% | 89.74% (13.62%) | 89.53% (7.27%) | +0.21 ± 1.00 |
| Weak | AUROC | 96.39% | 96.36% (0.71%) | 96.26% (2.65%) | +0.09 ± 0.07 |
| Weak | Accuracy | 89.66% | 89.49% (9.12%) | 89.83% (2.19%) | −0.34 ± 0.24 |

At the archived top-$k$ point of 44 calls per full batch, both routers call the expert on 289 of 793 examples (36.44%). DV minus uncertainty is +7.91 ± 0.47 AUROC points and +1.26 ± 0.98 accuracy points with the strong expert, and −0.28 ± 0.42 AUROC points and +6.14 ± 1.31 accuracy points with the weak expert. All four fixed-quota cascades score below the shared probe alone on both metrics at this budget. The main comparison is between the calibrated routers, whose results are close to each other and to the standalone probe.

The shared in-domain probe reaches 96.39% AUROC and 89.66% accuracy. The archived synthetic-trained probe reached 84.77% and 72.80%. The strong expert reaches 93.75% and 84.83% on the same rows, so it trails the shared probe on both aggregate metrics in 01A.

The safety and DV probes are new 01A fits. The run reused the original layer-11 activations, expert predictions, data rows, and split rules. The two expert runs used identical safety probe scores per seed. The existing saved-score evaluator produced the curves from the new scores. Its output also matched the archived common-overwrite calibration and top-$k$ results on a reference check with seed 42 for both experts and both objectives.

[Per-seed results](../../results/rebuttal/01a/representative_budget_by_seed.csv), [paired gaps](../../results/rebuttal/01a/representative_budget_paired_gaps.csv), [strong expert curves](../../results/rebuttal/01a/merge_replace/paper_figures/attention_strong_B128.pdf), [weak expert curves](../../results/rebuttal/01a/merge_replace/paper_figures/attention_weak_B128.pdf).
