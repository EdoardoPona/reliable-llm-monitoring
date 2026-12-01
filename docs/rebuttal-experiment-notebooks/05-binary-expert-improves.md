# Experiment 05. Binary expert-improves target

Rcv4 Q2 asks how CTD's probability-gain target compares with a target that only records whether an expert call fixes a prediction.

## Protocol

Use the paper's learned-attention setting with Gemma-3-27B-IT and Llama-3.2-1B-Instruct as experts, each over seeds 42, 43, and 44. Reuse the synthetic-trained safety probe scores, expert scores, cached layer-11 activations, and the original 1,380 in-domain development examples per seed.

The new target is 1 when the probe is wrong and the expert is right and 0 otherwise. Hard predictions use the paper's score threshold of 0.5. Fit the new target with the original architecture, squared loss, training and validation split, optimisation settings, and early stopping. The output remains a continuous routing score, so the experiment changes the training target alone.

Use the original 793/793 calibration and evaluation split and the original 237/556 optimisation and hypothesis-testing split for each seed. Both routers use expert overwrite and the paper's budget-control procedure, with thresholds selected separately for AUROC and accuracy. Evaluate the same archived budget grid and report paired differences in held-out scores and the realised call rates.

## Implementation

Use `fit --target binary_expert_improves` with the [correctness-target runner](../../experiments/rebuttal_signed_dv.py). The fit verifies the archived row order, expert caches, and training configuration. Only the six binary routers are trained.

Run the [comparison script](../../experiments/rebuttal_binary_dv_analysis.py) against the paper evaluator from commit `960093f`. It reproduces the saved reference curves before scoring the new policies, checks that the other comparators match the archive, and generates the summary CSV and budget-sweep figure.

## Results

Six new binary fits completed on 23 November 2026. The reference is the archived probability-gain DV fit in each seed. Evaluation reproduced all six archived reference runs for both objectives and verified the same inputs, splits, and unchanged comparator curves.

At the 35% target budget, the deltas are binary minus probability-gain DV. Scores and realised calls are means across seeds. Deltas are paired mean ± SD in points.

| Expert | Objective | DV → binary score | Paired delta | DV → binary realised calls |
| --- | --- | ---: | ---: | ---: |
| Gemma | AUROC | 91.03 → 89.39 | −1.64 ± 0.80 | 26.57% → 18.07% |
| Gemma | Accuracy | 82.77% → 82.30% | −0.46 ± 1.15 | 32.32% → 27.36% |
| Llama | AUROC | 89.11 → 86.76 | −2.35 ± 0.63 | 32.45% → 18.62% |
| Llama | Accuracy | 82.35% → 80.08% | −2.27 ± 0.94 | 33.50% → 28.25% |

The binary router improves Gemma accuracy at the 20%, 25%, 30%, and 40% targets. With Llama, it trails on both metrics at every target from 20% onward. At the nearest matched top-$k$ quota (44/128 per full batch, 36.44% realised), the accuracy deltas are +0.59 ± 0.48 points with Gemma and −3.24 ± 0.70 with Llama. AUROC deltas are −0.89 ± 0.42 and −2.70 ± 0.58 points, respectively.

With Llama at the 35% accuracy-selected target, the binary router fixes an average of 111.7 predictions and breaks 54.0 per 793 evaluation examples. Probability-gain DV fixes 103.7 and breaks 28.0. The binary router's additional fixes come with more than three times as many additional breaks.

[Budget sweep with ±1 SD bands](../../results/rebuttal/binary_dv/binary_dv_budget_sweep.png), [summary CSV](../../results/rebuttal/binary_dv/budget_sweep_summary.csv), [per-seed curves](../../results/rebuttal/binary_dv/paired_budget_curves.json).
