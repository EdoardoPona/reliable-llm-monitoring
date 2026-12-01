# Experiment 03. Signed accuracy gain in the paper’s attention setup

**Status** — Completed on 22 November 2026. Three paired seeds for each expert.

## Question

Does learning the net change in correctness improve accuracy at a given expert-call budget? This tests the classification-loss alternative raised by KZGo Q2, Rcv4 Q2, and 99u2 Q2 in the paper’s learned-attention setting.

## Training and evaluation

For each expert and each paper seed (42, 43, 44), reuse the archived safety scores, expert scores, and labels on the 1,380 in-domain DV training rows. Define the target as the expert’s hard-prediction correctness minus the probe’s correctness, both at score 0.5. This gives +1 for a correction, 0 for unchanged correctness, and −1 for a broken prediction.

Fit only the DV regressor. Use the paper’s learned-attention architecture, initialisation, squared loss, training and validation split, and early stopping. Its continuous output estimates the expected signed gain. Use the cached layer-11 activations on the original development and test rows.

Use the existing accuracy-optimised budget sweep and common expert overwrite. Keep the same 793 calibration and 793 evaluation rows, 237/556 optimisation and testing split, original threshold-grid construction and LTT procedure, and batch size of 128 for fixed-quota routing. Compare with the archived expert-overwrite results for probability-gain DV. Keep the archived uncertainty and oracle results as checks on the comparison. Score AUROC as a secondary metric on the same accuracy-selected policies.

At a 35% target, report held-out accuracy and realised calls for each calibrated DV policy, with paired accuracy differences across seeds. Report the fixed-quota difference at the nearest archived point, 44 of 128 calls per full batch. The signed target is a new training arm. The saved probability-gain fits and their archived results are the reference.

## Run

Use [the DV-only runner](../../experiments/rebuttal_signed_dv.py). It verifies the original calibration and evaluation row order and the cached expert predictions before fitting.

```bash
python experiments/rebuttal_signed_dv.py \
  --reference-root results/probe_ablation/cuda_run \
  --output-dir results/rebuttal/signed_dv \
  fit --data-dir /path/to/data --cache-root /path/to/cache

python experiments/rebuttal_signed_dv.py \
  --reference-root results/probe_ablation/cuda_run \
  --output-dir results/rebuttal/signed_dv \
  evaluate
```

## Results

The calibrated results use a 35% target budget. Means are over three paired seeds, and the reported gaps are signed minus archived probability gain. The fixed-quota comparison makes 289 expert calls per 793 evaluation examples (36.44%) for both DV targets.

| Expert | Calibrated accuracy, probability → signed | Realised calls, probability → signed | Calibrated accuracy gap, points (mean ± SD) | Fixed-quota accuracy gap, points (mean ± SD) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-3-27B-IT | 82.77% → 83.06% | 32.33% → 32.33% | +0.29 ± 0.46 | +0.34 ± 0.42 |
| Llama-3.2-1B-Instruct | 82.35% → 82.14% | 33.50% → 29.38% | −0.21 ± 0.83 | −0.21 ± 1.01 |

At the same 35% target, signed DV leads calibrated uncertainty by 3.36 accuracy points with Gemma and 9.33 points with Llama. The accuracy-selected policies change AUROC by +0.01 and −0.42 points, respectively, against probability-gain DV. Across the archived fixed quotas with nominal fractions of 5–95%, signed DV improves mean accuracy at 16 of 18 points with Gemma and seven with Llama.

The six signed DV fits are new. The reference curves come from the archived probability-gain runs. Verified manifests match the original evaluation rows and calibration splits, and the evaluator reproduced the archived uncertainty and oracle comparators. The run used cached activations and archived safety and expert scores.

[Accuracy sweep](../../results/rebuttal/signed_dv/signed_accuracy_sweep.png), [representative budget by seed](../../results/rebuttal/signed_dv/representative_budget_by_seed.csv), [paired curves](../../results/rebuttal/signed_dv/paired_accuracy_curves.json).

## Follow-up: AUROC-based calibration, 25 November 2026

The user approved calibrating the existing signed-router scores with the AUROC objective to match the paper's AUROC comparisons. This analysis reuses all six fitted signed routers and their original saved inputs; it adds no training, model inference, or changed data splits. Accuracy results above remain unchanged. The new results concern AUROC-selected policies, whereas the earlier secondary AUROC values used accuracy-selected policies.

The [new analysis driver](../../experiments/rebuttal_signed_auroc.py) calls the original evaluator from paper commit `960093fb739e678eb1d1e968f4433076a6e4e5c5`. It verifies seven source files against that commit, reproduces the complete archived AUROC-calibrated and top-k reference curves for all six runs, and checks that the calibrated uncertainty and uncertainty/oracle top-k controls are unchanged. It verifies the signed targets, identical non-router score arrays, original split manifests, and configuration. All evaluation is performed in temporary copies; hashes confirm the original input artifacts and existing signed-accuracy analysis remain unchanged.

The original evaluation protocol is retained: expert overwrite, 793 calibration and 793 evaluation examples, 237/556 optimisation/testing allocation, 100 original thresholds, Pareto filtering and fixed-sequence testing at 90% confidence, and the original 20 budget targets. This uses the original threshold-grid and uncertainty-reference conventions; the independent-reference calibration change is a separate comparison. Only the CTD signed-router curve is newly recalibrated here.

At the 35% target budget, AUROC is on a 0–100 scale. Entries are three-seed mean ± SD (divisor 3), and the delta is signed minus probability-gain DV with paired SD. Call rates are mean percentages.

| Expert | Probability-gain AUROC | Signed-target AUROC | Paired difference | Calls, probability → signed |
|---|---:|---:|---:|---:|
| Gemma | 91.03 ± 1.67 | 90.92 ± 2.26 | −0.11 ± 0.85 | 26.57% → 23.67% |
| Llama | 89.11 ± 1.63 | 88.81 ± 0.93 | −0.30 ± 0.78 | 32.45% → 29.38% |

Across the 20 budgets, probability-gain DV has higher mean AUROC at 16 targets with Gemma and all 20 with Llama. At 35%, the signed-target differences are small compared with their paired across-seed variation. These observations do not establish statistical significance.

Using the same local MUP configuration environment as the existing score analysis:

```sh
.venv/bin/python experiments/rebuttal_signed_auroc.py --paper-root /path/to/paper-checkout
```

[Full AUROC budget summary](../../results/rebuttal/signed_dv_auroc/budget_sweep_summary.csv) · [Per-seed scores, calls and thresholds](../../results/rebuttal/signed_dv_auroc/budget_sweep_by_seed.csv) · [Paired curves](../../results/rebuttal/signed_dv_auroc/paired_auroc_curves.json) · [Provenance and verification](../../results/rebuttal/signed_dv_auroc/metadata.json)
