# Experiment 11. Calibrated uncertainty with a development-set CDF

99u2 W3/Q1 raises the use of calibration examples to define the uncertainty score. The user approved using the existing in-domain development examples as the CDF reference on 24 November 2026.

## Protocol

Reuse the paper's saved attention safety and attention DV scores for Gemma-3-27B-IT and Llama-3.2-1B-Instruct, seeds 42, 43, and 44. Safety probes were trained on synthetic data. Each seed has 1,380 development examples used for DV training. No models are fitted and no expert inference is rerun.

For calibrated uncertainty, construct the empirical CDF from those 1,380 development safety scores, using the existing left-percentile convention. Define uncertainty as minus the absolute distance of that percentile from 0.5. Freeze this CDF and reuse it on optimization, hypothesis-testing, and evaluation examples. Labels and DV predictions do not enter the CDF.

Preserve each seed's original 793 calibration and 793 evaluation examples. Within calibration, preserve the original 237 optimization and 556 hypothesis-testing examples. Use the existing updated calibration entry point, including its 100-point uncertainty threshold grid constructed from the development-reference uncertainty range with the original +/- 0.01 margins. The optimization split performs Pareto selection; the independent hypothesis-testing split supplies the original binomial budget tests. Confidence remains 90% per budget target, and the original 20 targets run from 5% to 100%. Select policies separately for the AUROC and accuracy panels using the original objectives.

The primary figures use averaging for uncertainty with both experts, while CTD uses expert overwrite. Also reproduce the main weak-expert overwrite stress figure with overwrite for uncertainty. Preserve these merge rules. Keep the original CTD and top-k results as archived references; updated CTD grids are outside this comparison.

This is a **new comparison** against the archived published uncertainty baseline. The published baseline constructed its uncertainty CDF and uncertainty threshold grid using the full calibration set. The revised baseline constructs both using development data. No claim of failure of the original guarantee is made here; the revised construction permits the usual argument conditional on a fixed score and candidates independent of the hypothesis-testing sample.

## Implementation and verification

The [experiment driver](../../experiments/rebuttal_uncertainty_cdf.py) adds orchestration, provenance checks, summaries, and figures. It calls the existing updated calibration implementation for the revised uncertainty baseline and retains only its uncertainty output. It does not change any existing comparator implementation.

Before running the revised baseline, the driver checks that seven original evaluator source files match paper commit `960093fb739e678eb1d1e968f4433076a6e4e5c5`. It imports that snapshot in a separate process, replays the archived main comparisons and weak-expert overwrite control, and checks exact agreement for the complete calibrated and top-k curves and standalone metrics. Original artifacts are never overwritten.

The revised run records score hashes, source hashes, the complete split indices, and the uncertainty threshold grids. It checks that the development CDF produces the documented percentiles and scores each evaluation example independently of other evaluation inputs. Report means and population SD across the original three seeds, and paired SD for updated-minus-published differences.

## Results

Completed locally on 24 November 2026 using cached scores. All 18 original comparisons (three figure settings, three seeds, two objectives) exactly reproduced the archived full LTT and top-k curves and standalone scores. The revised uncertainty baseline returned a certified policy at every one of the original 20 budget targets in all 18 runs. This is a report of policy selection, not a repeated-trial coverage estimate. Original scores and result files retained their original hashes.

At the representative 35% target budget, the main figures' uncertainty baseline uses averaging. Scores are on a 0–100 scale. Entries are mean ± SD over three seeds, with divisor 3. The last column is the paired updated-minus-published difference in points.

| Expert | Metric | Published uncertainty | Development-CDF uncertainty | Paired difference |
| --- | --- | ---: | ---: | ---: |
| Gemma | AUROC | 86.96 ± 1.46 | 86.98 ± 1.45 | +0.02 ± 0.02 |
| Gemma | Accuracy | 79.78 ± 1.79 | 79.49 ± 1.81 | −0.29 ± 0.43 |
| Llama | AUROC | 84.73 ± 1.87 | 84.38 ± 1.66 | −0.35 ± 0.29 |
| Llama | Accuracy | 75.41 ± 2.47 | 75.07 ± 2.34 | −0.34 ± 0.16 |

At the same target, Gemma's realized uncertainty call rates change from 31.99% to 31.57% for the AUROC objective and from 32.49% to 31.57% for accuracy. Llama's rates change from 10.59% to 5.00% and from 32.91% to 30.85%, respectively. The small score changes can therefore accompany more noticeable changes in calls, particularly when the weak-expert AUROC curve is nearly flat.

In the weak-expert overwrite stress figure, AUROC changes from 84.69 ± 1.99 to 84.53 ± 1.97 (paired difference −0.16 ± 0.22), and accuracy from 72.80 ± 2.30 to 72.51 ± 2.08 (−0.29 ± 0.21). Realized calls change from 0.71% to 1.85% and from 11.52% to 10.42%, respectively.

Across the complete main-figure budget sweep, changes in Gemma's mean AUROC range from −0.16 to +0.29 points, and changes in accuracy from −0.97 to +0.13. Llama's corresponding ranges are −0.40 to +0.13 and −0.50 to +0.17 points. The largest absolute main-figure change is Gemma accuracy at the 30% budget (−0.97 points). CTD's original curve remains ahead of the revised uncertainty curve for both experts and both metrics throughout the 20–50% budget range. At high budgets, Gemma uncertainty can still exceed CTD in AUROC, as it already did with the published CDF. These three paired seeds do not establish a statistically significant difference between CDF constructions.

The reanalysis supports that the main comparison is not materially driven by constructing the uncertainty CDF on the full calibration sample. The independent development reference gives broadly similar empirical curves and permits the standard fixed-score certification argument.

[Budget sweep, mean ± 1 SD](../../results/rebuttal/development_cdf/development_cdf_budget_sweep.png) · [Realized call rates, mean ± 1 SD](../../results/rebuttal/development_cdf/development_cdf_call_rate_sweep.png) · [All mean scores and paired differences](../../results/rebuttal/development_cdf/budget_sweep_summary.csv) · [All per-seed results](../../results/rebuttal/development_cdf/budget_sweep_by_seed.csv) · [Original replay verification](../../results/rebuttal/development_cdf/paper_replay_verification.json) · [Split and threshold manifests](../../results/rebuttal/development_cdf/split_and_threshold_manifests.json)

## Reproduction

From the code repository, set `MUP_PROJECT_ROOT` and `MUP_CONFIG_DIR` to the existing local models-under-pressure checkout and configuration directory, and set `MPLBACKEND=Agg`. Use an original checkout at the paper commit above for the first command.

```sh
.venv/bin/python experiments/rebuttal_uncertainty_cdf.py verify --paper-root /path/to/paper-checkout
.venv/bin/python experiments/rebuttal_uncertainty_cdf.py run
```
