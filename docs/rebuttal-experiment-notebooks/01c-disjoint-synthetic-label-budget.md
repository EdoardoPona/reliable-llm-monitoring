# Experiment 01C. Train both probes on disjoint synthetic data

**Status** — Completed with the 5,000-example design. Three paired seeds for each expert.

## Question

Compare CTD with calibrated and batched uncertainty routing when all probe training uses synthetic supervision. Each method gets the same 5,000 labelled synthetic rows. CTD spends 1,000 of those labels on learning when the expert helps. Calibration and evaluation use the paper’s in-domain data.

## Synthetic allocation

| Method | Safety-probe training pool | DV training pool | Total synthetic rows |
| --- | ---: | ---: | ---: |
| CTD and DV top-$k$ | 4,000 | 1,000 | 5,000 |
| Calibrated uncertainty and uncertainty top-$k$ | 5,000 | 0 | 5,000 |

Draw 4,000 rows from the released 8,000-row `training/prompts_4x/train.jsonl` and 1,000 rows from the separate 2,000-row `training/prompts_4x/test.jsonl`. Stratify by label with selection seed 42 and retain source order. The two files share zero input texts, example IDs, or paired-scenario IDs. Use the same selected rows in all three training seeds and both expert conditions. The uncertainty probe trains on the union. The smaller selection keeps both attention-probe training arrays within the lab GPU’s memory budget.

1. Use the [paper’s learned-attention configuration](../../experiments/configs/probe_ablation.yaml). Fit CTD’s safety probe on the 4,000-row pool and uncertainty’s on the union, with their original internal validation and early stopping. Keep the Llama-3.2-1B-Instruct backbone and layer-11 token activations. Reuse the original 8,000-row synthetic activation cache for the selected safety rows and extract matching activations for the selected DV rows.
2. Score the 1,000 DV rows with the fitted CTD safety probe. Generate Gemma-3-27B-IT and Llama-3.2-1B-Instruct expert scores using the original continuation prompts. For Gemma use the NF4 settings in the historical score precompute and spot-check against archived in-domain dev predictions. Fit one learned-attention DV probe per expert and seed to the original continuous target, $p_{\mathrm{expert}}(y\mid x)-p_{\mathrm{probe}}(y\mid x)$. The DV training and internal validation rows are held out from the CTD safety-probe fit.
3. Score the original in-domain test pool with both safety probes and both DV probes. Reuse the archived expert scores for calibration and evaluation.

## Evaluation

Use seeds 42, 43, and 44, with the original 793 calibration and 793 evaluation rows in each seed and the original 237/556 Pareto optimisation and LTT split. Use common expert overwrite, the original threshold construction and sweeps, AUROC and accuracy optimisation considered separately, and the archived top-$k$ quotas with batches of 128. Apply the synthetically trained routers to the in-domain calibration rows and select thresholds there. As in 01A and 01B, the archived uncertainty CDF includes the LTT rows and the continuous DV grid spans the unlabelled score range of the test pool. Report these as empirical comparisons.

Report the standalone scores of both safety probes and the two experts. At the 35% target report the paired CTD-minus-calibrated-uncertainty gap, its standard deviation across seeds, and realised delegation rates. Use the archived quota of 44 calls per full batch for the fixed-quota comparison. Label these as new synthetic-only matched-budget results. The submission’s original results use in-domain DV training.

## Run entry points

Use [the 01C runner](../../experiments/rebuttal_01c.py) with the original data, caches, and archived reference scores. Use `--check-only` to validate the selection and reference rows before training.

```bash
python experiments/rebuttal_01c.py \
  --data-dir /path/to/data \
  --cache-root /path/to/cache \
  --reference-root results/probe_ablation/cuda_run \
  --output-dir results/rebuttal/01c

python experiments/rebuttal_01c_analysis.py results/rebuttal/01c
```

[The pairing analysis](../../experiments/rebuttal_01c_analysis.py) uses scores from the correct safety probe for each method and writes the primary `results_*_matched_labels.json` artifacts.

## Results

Three-seed means at the 35% target under common expert overwrite. The AUROC and accuracy panels select thresholds separately. Parentheses give the realised expert-call rate for each policy.

| Expert | Metric | CTD probe only (4,000) | Uncertainty probe only (5,000) | CTD | Calibrated uncertainty | Paired CTD gap, points (mean ± SD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Strong | AUROC | 82.76% | 82.29% | 84.66% (29.55%) | 82.47% (8.87%) | +2.19 ± 0.84 |
| Strong | Accuracy | 72.34% | 71.00% | 72.59% (10.51%) | 77.76% (30.60%) | −5.17 ± 1.96 |
| Weak | AUROC | 82.76% | 82.29% | 82.76% (0.00%) | 81.84% (10.80%) | +0.92 ± 0.28 |
| Weak | Accuracy | 72.34% | 71.00% | 70.37% (11.01%) | 70.83% (16.39%) | −0.46 ± 1.26 |

With the strong expert, CTD gains 1.90 AUROC points over its own safety probe. Gemma alone reaches 93.75% AUROC and 84.83% accuracy on the held-out rows. With the weak expert, CTD’s AUROC result at the representative budget comes entirely from its safety probe. Across the 19 targets from 5% through 95%, CTD leads calibrated uncertainty on strong-expert AUROC at 15 targets and on accuracy at one. With the weak expert, the counts are 19 for AUROC and four for accuracy.

At 44 calls per full batch, both fixed-quota routers call the expert on 289 of 793 examples (36.44%). DV top-$k$ minus uncertainty top-$k$ is +1.33 ± 0.48 AUROC points and −4.37 ± 2.01 accuracy points with the strong expert, and −3.29 ± 1.67 AUROC points and −3.07 ± 2.24 accuracy points with the weak expert.

The safety and DV probes are new 01C fits. The in-domain evaluation arrays match the archived expert scores and the 01A row manifests. The synthetic DV expert predictions and layer-11 activations were generated for the selected synthetic rows. The Gemma rerun used the historical NF4 recipe. Its 32-row archived-score check had a mean absolute difference of 0.00972 and a maximum difference of 0.18466 on the probability scale.

[Per-seed results](../../results/rebuttal/01c/representative_budget_by_seed.csv), [paired gaps](../../results/rebuttal/01c/representative_budget_paired_gaps.csv), [all evaluated budget points](../../results/rebuttal/01c).

## Budget sweep

The plots use the saved held-out results from all three seeds. The vertical guide marks the 35% target. The performance plot shows both calibrated and fixed-quota routers. The call-rate plot shows how often the calibrated policies actually delegated. Shading shows one standard deviation across seeds.

[Performance by budget](../../results/rebuttal/01c/budget_sweep.png) and [realised expert-call rates](../../results/rebuttal/01c/budget_utilisation.png).
