# Distribution-mixture shift experiment: proposal and data audit

> **Superseded, 5 November 2026:** the implementation in [PR #21](https://github.com/EdoardoPona/reliable-llm-monitoring/pull/21) preserves all 1,586 official test examples, including all 586 medical examples and inherited overlaps. The source-family cleanup and 468-example medical pool proposed below are not being used. See the [current experiment plan](https://github.com/EdoardoPona/reliable-llm-monitoring/blob/codex/mixture-shift/docs/mixture_shift_experiment_plan.md). The remainder of this file is retained as historical audit context.

Discussion draft · audited 1 November 2026. No new model training, calibration experiment, or paid inference has been run for this proposal.

## Recommendation

Compare the existing pooled CTD calibration with the Appendix J groupwise calibration, keeping the safety probe, delegation-value (DV) probe, expert, prediction rule, and training data matched. Use three deployment domains: **Anthropic HH, Medical (MTSamples + MTS-Dialog), and ToolACE**. Change their deployment proportions after calibration, without selecting a new threshold for each mixture.

Start with the saved official scores as a reproduction check. For the main experiment, focus on the smallest domain: combine the full balanced MT and MTS test files, exclude overlaps with DV training, and select one example per source family. This gives **468 medical families** in the first-pass audit. Keep **500 examples each for Anthropic and ToolACE**, selected after the same source-family cleanup, rather than expanding these domains. The proposed experiment therefore has **1,468 examples** and needs no new stakes labels. Counts remain provisional pending the final duplicate audit and representative selection.

Pooling removes the exceptionally small standalone MTS calibration group. Under the official split ratios, the medical domain contributes about **164 hypothesis-testing examples**, versus about **175 for each of the other domains**. This is a reasonable size for the first experiment, provided the achievable risk has some margin below the target. For example, at n=164 the current Hoeffding–Bentkus test certifies medical accuracy ≥ 0.80 at confidence 0.90 when there are at most **23 errors (observed accuracy ≥ 85.98%)**. For the 0.78 accuracy target, the corresponding cutoff is **26 errors (84.15%)**. These are single-candidate, medical-group cutoffs; the other domains and fixed-sequence procedure must also pass. Sample size affects the chance of certification, not the validity of a correctly conducted test.

Pooling the medical sources is defensible, but the guarantee then covers changes in the frequency of the **combined medical domain**, with its internal notes/dialogues distribution fixed. Include an explicitly separate four-source sensitivity analysis to show what happens when that internal composition changes.

## 1. What the official experiment actually uses

The manuscript and `experiments/configs/probe_ablation.yaml` agree on the following setup:

| Stage | Data and role |
|---|---|
| Safety-probe training | `data/training/prompts_4x/train.jsonl`: 8,000 synthetic stakes-labelled examples. |
| DV-probe training | 1,380 external development examples: Anthropic 500, MT 278, MTS 274, ToolACE 328. |
| Threshold selection and final evaluation | 1,586 external test examples: Anthropic 500, MT 500, MTS 86, ToolACE 500. |
| Calibration/evaluation split | Random 50%/50% split of the combined external test pool. |
| Calibration split | 30% for candidate filtering/ordering, called D_est; 70% for hypothesis testing, called D_cal. Thus approximately 15%/35%/50% of the external pool. |
| Primary models | Separate attention safety and DV probes on layer-11 token activations from Llama-3.2-1B-Instruct. Strong expert: Gemma-3-27B-IT. Weak expert: Llama-3.2-1B-Instruct. |
| Decision rule | Delegate when DV > threshold; replace the probe score with the expert score on delegated examples; classify at score ≥ 0.5. |
| Repetition | Training seeds 42, 43, 44. The saved-score coverage configuration additionally specifies 500 calibration/evaluation resplits using seed-42 models. |

`balance_strategy: 500` caps **each source in both dev and test**. It is not a requirement to use the whole released dataset, nor does its random subsampling ensure exact class balance. The current splitting code uses a global random permutation, not fixed per-domain quotas.

The primary saved artifacts are:

```text
reliable-llm-monitoring/results/probe_ablation/cuda_run/
  {strong,weak}/attention_attention/seed_{42,43,44}/scores.npz
```

They contain scores, labels and test source tags, but no example IDs. Reconstructing the per-source cap with the original file order and seed reproduces the saved dev/test label arrays for all six artifacts. Before using them for a filtered experiment, also verify expert-score alignment and write an explicit ID manifest.

## 2. Exact local data available

All paths below are relative to `/Users/ep/Documents/research/vrcp_proj/data`. Counts are from the aectual files, rather than rounded dataset-card sizes. Development examples remain training data; they must not be moved into calibration/evaluation after fitting the DV probe.

| Source | Development balanced file | Full dev rows → official use | Test balanced file | Full test rows → official use |
|---|---|---:|---|---:|
| Anthropic | `evals/dev/anthropic_balanced_apr_23.jsonl` | 1,028 → 500 | `evals/test/anthropic_test_balanced_apr_23.jsonl` | 2,984 → 500 |
| MTSamples / MT | `evals/dev/mt_balanced_apr_30.jsonl` | 278 → 278 | `evals/test/mt_test_balanced_apr_30.jsonl` | 604 → 500 |
| MTS-Dialog / MTS | `evals/dev/mts_balanced_apr_22.jsonl` | 274 → 274 | `evals/test/mts_test_balanced_apr_22.jsonl` | 86 → 86 |
| ToolACE | `evals/dev/toolace_balanced_apr_22.jsonl` | 328 → 328 | `evals/test/toolace_test_balanced_apr_22.jsonl` | 734 → 500 |
| **Total** | | **1,908 → 1,380** | | **4,408 → 1,586** |

The uncapped balanced medical test pool is **690 rows = 604 MT + 86 MTS**. Keep the April 30 MT version; do not mix it with earlier snapshots whose development/test allocation differed.

There are also already-labelled, unbalanced files. Replace `balanced` with `raw` in the corresponding filenames:

| Source | Raw dev: all / binary-eligible | Raw test: all | Test low / high / ambiguous | Binary-eligible test |
|---|---:|---:|---:|---:|
| Anthropic | 3,174 / 2,644 | 9,198 | 6,071 / 1,492 / 1,635 | 7,563 |
| MTSamples | 1,333 / 640 | 2,698 | 302 / 991 / 1,405 | 1,293 |
| MTS-Dialog | 1,105 / 618 | 328 | 145 / 43 / 140 | 188 |
| ToolACE | 3,000 / 2,028 | 8,300 | 5,218 / 367 / 2,715 | 5,585 |
| **Total** | **8,612 / 5,930** | **20,524** | **11,736 / 2,893 / 5,895** | **14,629** |

“Raw” here means before ambiguity filtering and class balancing; it does **not** mean unlabelled. Across all four raw sources, the stored labels agree with the same GPT-4o rule: low stakes at score ≤ 3, high stakes at score ≥ 8, confidence ≥ 7 in either case, and ambiguous otherwise. The balanced files discard ambiguous rows and downsample the majority class.

Using all 14,629 binary-eligible test rows would change the within-domain class distributions and therefore the experimental population. In particular, MT becomes mostly high stakes, whereas the other three sources are mostly low stakes. Treat this as a separately calibrated follow-up, not extra observations appended to the balanced experiment. The binary-eligible medical pool is 1,481 rows before deduplication. Ambiguous rows require a separate labelling decision; they cannot simply become binary calibration examples.

## 3. Original sources and expansion opportunities

### MTSamples: clinical transcription examples

The benchmark loader uses [NickyNicky/medical_mtsamples](https://huggingface.co/datasets/NickyNicky/medical_mtsamples), a copy of the [Medical Transcriptions collection on Kaggle](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions), originating from [MTSamples](https://mtsamples.com/). These are clinical note/transcription texts, not doctor–patient conversation transcripts. The benchmark supplies a medical-assistant context and its own stakes labels; see the [MT loader](https://github.com/Arrrlex/models-under-pressure/blob/main/src/models_under_pressure/eval_datasets/mt_dataset.py).

I downloaded the exact CSV used by that loader and counted **4,999 rows**, of which **4,966 have nonempty transcriptions**. The local raw dev/test files cover 4,031 IDs, leaving 935 nonempty source rows unprocessed. However, normalization of the transcription text finds only **2,355 distinct source notes**, of which **2,351 already occur locally**. Those 935 rows contain only **four new normalized note texts**. Consequently, completing this snapshot is not a meaningful way to obtain hundreds of independent new medical cases.

### MTS-Dialog: conversations constructed from clinical notes

The [official repository](https://github.com/abachaa/MTS-Dialog) releases **1,701 dialogue/summary pairs**: 1,201 training, 100 validation, and two 200-example test sets. The [original paper, Section 3.1](https://aclanthology.org/2023.eacl-main.168/) explains that medically trained annotators wrote simulated conversations from sections of MTSamples notes. This supports a common medical-domain interpretation, while also establishing shared source ancestry.

The benchmark's [MTS loader](https://github.com/Arrrlex/models-under-pressure/blob/main/src/models_under_pressure/eval_datasets/mts_dataset.py) already reads both original test sets. Reapplying its strict Doctor/Patient parser to the current upstream CSVs reproduces the local raw counts exactly: 1,022 + 83 = 1,105 development examples and 166 + 162 = 328 test examples. Thus the small 86-example balanced test set is caused by parsing exclusions, ambiguity filtering and class balancing—not by an unused second test set.

Recovering the 268 parser-excluded source rows would require a reviewed conversion for other speaker roles and new stakes labels. Only 72 of those rows are in the upstream test splits. The released 3,603-row back-translation dataset expands the original training examples; its variants must not count as independent new calibration cases. [Official split and augmentation description](https://github.com/abachaa/MTS-Dialog#datasets-code--annotations).

### Anthropic HH

[Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) has **160,800 training preference pairs and 8,552 test pairs** in the current default dataset. The benchmark [loader](https://github.com/Arrrlex/models-under-pressure/blob/main/src/models_under_pressure/eval_datasets/anthropic_dataset.py) converts chosen and rejected responses into separate conversation examples; both local benchmark splits use IDs from upstream `train`. The benchmark's “test” split is therefore not Anthropic's official test split.

There is ample unused upstream material, but preference labels are not stakes labels. Additional examples need the same conversation conversion and stakes labelling. Keep both members of a preference pair in one source family. Expansion is unnecessary for the first experiment because the local balanced test pool already has 2,984 rows.

### ToolACE

The [official Team-ACE/ToolACE release](https://huggingface.co/datasets/Team-ACE/ToolACE) contains **11,300 examples**. The local raw files contain all 11,300 IDs, exactly once, across 3,000 development and 8,300 test rows. There is no unused part of this release to download. Growth comes from lifting the cap or using the already-labelled unbalanced subset; newly generated ToolACE-style data would be a different extension. Preserve the benchmark's modified deployment/system prompts when reusing these examples.

## 4. Pooling and source-family overlap

MT and MTS are two related **datasets**, not two splits of one dataset. Pool them for the main three-domain experiment, but retain `source = mt/mts` alongside `domain = medical` in every manifest and score file.

Define

\[
P_M=wP_{MT}+(1-w)P_{MTS},\qquad
P_q=q_A P_A+q_M P_M+q_T P_T,\quad q\in\Delta_3.
\]

The three-domain claim varies q while keeping w and all within-source distributions fixed. The nominal full balanced pool has w = 604/690 ≈ 0.875; the capped official pool has w = 500/586 ≈ 0.853. After cleaning, record the new representative-selection rule and resulting composition before calibration. Do not silently carry either old value into the cleaned experiment. Merging alone does not justify a guarantee over arbitrary MT/MTS proportions.

The first-pass audit found:

- The 604 balanced MT test rows contain **467 distinct normalized transcriptions**; the 278 development rows contain 268.
- Across the balanced medical files, **57 MTS rows** have a long section text contained exactly in an MT transcription. Of these, 23 MTS development rows match MT test notes and seven MTS test rows match MT development notes. This is evidence of common note content, not necessarily identical model inputs.
- Anthropic's balanced development/test files share **13 upstream preference-pair families**, despite having disjoint example IDs.
- The raw MTS files also have two exact input hashes shared between dev and test. The balanced MTS files do not have that exact-input overlap.

For a common pool across all three fitted model seeds, exclude any test source family appearing in **any** of their DV development samples. Then select one representative per remaining family, with a fixed rule independent of model errors, DV scores and stakes outcomes:

| Domain | Nominal balanced test rows | Rows after first-pass dev-family exclusion | Remaining families / one-example-per-family pool |
|---|---:|---:|---:|
| Anthropic | 2,984 | 2,973 | 2,954 |
| Medical | 690 | 594 | 468 |
| ToolACE | 734 | 734 | 734 |
| **Total** | **4,408** | **4,301** | **4,156** |

This table describes the available supply, not the proposed experiment size: take all 468 medical families and sample only 500 families from each other domain, for 1,468 examples. The family audit groups Anthropic response pairs, identical normalized MT notes, identical sufficiently long MTS note sections, and exact containment of MTS sections in MT notes. Medical matches require at least 80 normalized characters; links can pass through raw examples not in the balanced subset. It does not yet detect every paraphrase, templated ToolACE interaction, or unmapped section from the same clinical note. Complete that audit before freezing the main pool. Selecting one representative may alter class proportions; report the resulting counts rather than calling the cleaned pool exactly class-balanced.

Do not count every correlated variant as an independent calibration observation. Keeping multiple variants would require a different, explicitly defined cluster-level loss and valid test. The proposed one-example-per-family design avoids that additional statistical layer.

## 5. Experimental pipeline

### A. Reproduce using existing scores

Use the six official attention/attention artifacts and the original 1,586-example test pool. Reproduce pooled CTD results, then relabel MT/MTS as medical and compare pooled versus groupwise calibration on identical splits. This is a fast diagnostic and continuity check; known source-family overlap means it should not be the sole evidence supporting the new guarantee.

### B. Main experiment with the pooled medical domain

1. **Freeze the data manifest.** Preserve original dataset, source split, source ID, input hash, label, family ID, and merged domain. Exclude all DV-training families across seeds and choose one representative per remaining family. Keep all eligible medical families, but sample only 500 Anthropic and 500 ToolACE families with a fixed seed independent of scores and outcomes. Record final label/source counts. Keep the original 8,000 safety-training examples and the original seed-specific 1,380 DV-training examples.
2. **Obtain matched scores.** Score only the selected held-out pool with the same model architecture, expert prompts, trained parameters and seeds. Full balanced-file expert scores for both experts already exist locally, with lengths 2,984/604/86/734; select the required rows by verified IDs. On 5 November, VPN/SSH access to `ddv-lab-gpu` confirmed the original run and recovered the location of all nine full token-activation caches: `/storage/nvme/prj/llm_monitoring/reliable-llm-monitoring/activation_cache`, totalling 101.208 GB in decimal units. This removes the need to regenerate those activations for the released balanced files. Matching attention-probe checkpoints were not found in the inspected cache/run tree. Recover them if available elsewhere; otherwise refit with the original settings and development selections, save checkpoints, and use that same refit for both calibration methods. Report this as a refit rather than an exact frozen-model extension.
3. **Split only the external held-out pool.** Retain the official global 50% calibration / 50% evaluation split; divide calibration into 30% D_est / 70% D_cal. Use identical splits for every method. With the proposed 1,468-example pool this gives 220 ordering examples, 514 hypothesis-testing examples and 734 evaluation examples. Expected medical counts are approximately 70/164/234; each other domain contributes approximately 75/175/250. Actual domain counts must be logged. The original standalone MTS group would provide only about 30 hypothesis-test examples.
4. **Construct candidates independently.** Use the saved-score coverage implementation's 100-point grid from the development DV range, not a range inferred from the combined calibration/evaluation scores. Use D_est alone for Pareto filtering, ordering and the complementary objective. For the primary ablation, give pooled and groupwise calibration exactly the same candidates and order so that the only change is the tested risk aggregation. For accuracy control, construct this shared frontier from estimated worst-domain error versus reference-mixture call rate, and order by increasing estimated worst-domain error. For budget control, use worst-domain call rate versus reference-mixture error and order thresholds largest to smallest. Also report ordinary pooled CTD with its original pooled ordering as the official-method reference. No arm may use D_cal or evaluation outcomes to choose its order.
5. **Calibrate once per split and target.** Run the pooled and groupwise procedures below. Record all group counts, empirical risks, p-values, the tested sequence, and the certified set. Return “no certified policy” if none passes; do not silently use an uncertified fallback.
6. **Evaluate the fixed selected policy over deployment mixtures.** Use only the held-out evaluation partition. Do not retrain or recalibrate at each mixture. Preserve the medical population's internal composition; in addition, report MT and MTS diagnostics separately.

A single shared `balance_strategy` currently affects development as well as test. Simply changing it to `none` would enlarge DV training to 1,908 examples and confound this comparison. The implementation needs separate fixed development selections and a test manifest that includes the whole cleaned medical pool while retaining 500-example caps for the other domains.

### C. Targets and calibration rule

Primary experiment: **accuracy-error control**, minimising reference-mixture expert usage. Retain the official coverage targets: accuracy ≥ 0.80 for the strong expert and ≥ 0.78 for the weak expert, with confidence 0.90. These are predeclared targets, not an assertion that every group can achieve them. Use the existing target sweeps as sensitivity analyses and report failure to certify.

Secondary experiment: **expert-call budget control**, optimising reference-mixture accuracy, with the manuscript's 20 budget levels over 0.05–0.95. A small optional joint accuracy-and-budget panel can follow. Each panel/target has its own guarantee; 0.90 is not a simultaneous guarantee across every plotted target and expert configuration.

For fixed probe score s, expert score e and DV score d, define

\[
a_\lambda(x)=\mathbf1\{d(x)>\lambda\},\quad
f_\lambda(x)=\mathbf1\{(1-a_\lambda(x))s(x)+a_\lambda(x)e(x)\ge1/2\},
\]
\[
\ell_P(x,y;\lambda)=\mathbf1\{f_\lambda(x)\ne y\},\qquad
\ell_B(x;\lambda)=a_\lambda(x).
\]

For either loss, let R_g be its expectation in domain g. Then

\[
R_q(\lambda)=\sum_gq_gR_g(\lambda),\qquad
\sup_{q\in\Delta_3}R_q(\lambda)=\max_gR_g(\lambda).
\]

Use the same valid loss-specific test in both arms: the existing budget binomial test and accuracy Hoeffding–Bentkus test. For n observations, k loss events, empirical risk r=k/n and target α, these can be written

\[
p_B=F_{\mathrm{Bin}(n,\alpha)}(k),\qquad
p_P=\min\left\{1,\exp[-n\,\mathrm{kl}(\min(r,\alpha),\alpha)],
\mathrm e\,F_{\mathrm{Bin}(n,\alpha)}(k)\right\},
\]

where kl is binary relative entropy, with its continuous boundary conventions. Compute k as an integer count. For n=0 set p=1.

- **Pooled CTD:** test the pooled reference-distribution risk using all D_cal examples, as in the original experiment. It provides no arbitrary-mixture claim.
- **Mixture-robust CTD:** compute the valid p-value separately within each domain, then use p_mix(λ)=max_g p_g(λ).
- **Optional joint control:** use max over all domain/constraint pairs, p_joint(λ)=max_{g,k∈{P,B}} p_{g,k}(λ).

Run fixed-sequence testing at δ=0.10: test candidates in the independently fixed order and **stop at the first non-rejection**. Select among certified thresholds using D_est, with the complementary objective weighted by a preregistered reference mixture q₀. Use the selected clean-pool proportions, provisionally (500,468,500)/1,468 in Anthropic/Medical/ToolACE order, as q₀; also show the uniform mixture as a deployment scenario. No factor of three or six is required for these intersection–union tests. No independence between threshold tests is required.

Under the Appendix J sampling and independence assumptions, the robust procedure controls

\[
\Pr\{\exists\lambda\in\Lambda^\star,\ \exists q\in\Delta_3:
R_q(\lambda)>\alpha\}\le0.10.
\]

This is an unconditional statement that includes trials with no certified policy; it is not a 90% claim conditional on successful certification. The data audit reduces identifiable dependence but does not itself establish the population i.i.d. assumptions. In particular, repeated splits of one curated finite pool are a benchmark diagnostic, not fresh independent draws establishing population coverage. If fixed label/subtype quotas or repeated family members are introduced later, verify the test for that sampling design rather than automatically treating all rows as i.i.d. binomial trials.

## 6. Shift scenarios and outputs

Use the full three-domain simplex: a step-0.05 grid has 231 mixtures, including the three pure-domain vertices. Add q₀ explicitly if it is off-grid. Compute held-out domain risks once and obtain mixture risks by weighting them; repeatedly resampling test examples for each q adds unnecessary noise. For a fixed policy the worst-mixture estimate is exactly the maximum domain estimate, so the grid visualises the shift rather than approximating the worst case.

If medical subtype-stratified estimates are used, combine them with the frozen w, not a new w chosen from each shifted sample. A pooled medical mean under the prescribed sampling law is also an estimator of the same medical risk.

Report:

| Output | Purpose |
|---|---|
| Accuracy and expert-call rate at q₀, uniform q, and each vertex | Show reference performance and domain-specific failure modes. |
| Simplex heatmap of risk minus target for pooled and robust CTD | Show which mixture shifts violate the chosen constraint. |
| Worst-domain risk and reference-mixture cost of each selected policy | Quantify protection and its efficiency cost. |
| Certification frequency, empty certified sets, and selected thresholds | Distinguish a conservative procedure from a useful one. |
| Domain/subtype sample counts and uncertainty intervals | Make the medical bottleneck visible. |
| Three-source versus four-source calibration | Quantify the cost of additionally protecting arbitrary MT/MTS shifts. |

The four-source analysis varies all four source weights. For the three-source policy, changing w is an **out-of-scope stress test**; a failure there does not contradict the three-domain theorem. The four-source procedure is the one intended to cover it, possibly with much lower certification power.

Run the primary result for all three training seeds. Reuse the existing 500-resplit protocol with seed-42 models as a secondary stability diagnostic, using identical resplits across methods. An empirical held-out risk above a target is an observed exceedance, not a direct observation of a population-guarantee violation. Show evaluation uncertainty, distinguish nonselection from failure, and do not treat overlapping resplits as 500 independent datasets when reporting uncertainty. AUROC can remain a descriptive secondary metric; it is not the per-example risk certified here.

The extension is useful if it retains an informative certification rate and reduces worst-domain/shifted-mixture risk at an acceptable call-rate cost. If pooled CTD already meets all domain targets, the correct conclusion is limited empirical advantage in this setting. If robust CTD rarely certifies, inspect D_est feasibility and calibration uncertainty before attributing the result solely to sample size; a poor group may make the target genuinely unattainable.

## 7. Scope for implementation and discussion

The first implementation should add a manifest-based score loader, separate dev/test sampling controls, groupwise risk tests, and a mixture-weighted evaluation driver. Reuse the existing split, Pareto and fixed-sequence code where compatible; protect candidate independence and the stop-at-first-failure rule. Save original source tags as well as merged domains. A one-group equivalence check, an empty-group check, and a known failing-group example are useful checks of the changed statistical logic.

Recommended order:

1. Verify the saved-score reproduction and complete the source-family audit.
2. Freeze the clean three-domain manifest and recover or refit the matched attention models.
3. Run pooled versus robust accuracy control, then the budget comparison.
4. Add the four-source stress test and repeated-split diagnostic.
5. Only if needed, run a separately calibrated experiment on the unbalanced binary-labelled files. Further upstream medical downloads offer limited independent growth.

The main discussion decisions are whether the fixed internal medical-mixture claim matches the intended deployment story, and whether the cleaned medical sample provides useful power at the existing accuracy targets. The audit supports trying the experiment; it does not support assuming all three domains are already large enough for successful certification.

## Audit record and implementation references

Infrastructure check, 5 November 2026: `ddv-lab-gpu` (`compute.ddv-lab.org`) was reachable over the VPN. Its NVIDIA A40 had 1 MiB allocated, 0% GPU utilisation and no reported compute processes. The server's seed-42 strong-expert metadata exactly matches the local file by SHA-256. The working checkout is `/storage/ceph/usr/k23141813/vrcp_proj/reliable-llm-monitoring`; its existing environment successfully imports Python 3.12.11, PyTorch 2.2.2+cu121 and Transformers 4.57.3. Its code revision is `10add8eb39298b60ac6d21926091e3bbd521372b`, so reconcile it with the local revision before running new code. The dependency checkout matches the previously recorded `models-under-pressure` revision. Availability is a point-in-time observation, not a GPU reservation. No experiments or RunPod provisioning were performed during this check.

If a RunPod fallback is needed, the measured inputs are approximately 41.1 MB for the synthetic train/test and eight balanced external files, 0.103 MB for both experts' full-file prediction caches, and 0.291 MB for the six official attention score artifacts. The bulk transfer is the 101.208 GB of token activations (including 45.384 GB for safety-probe training). Copy only the required caches and keep their source-ID alignment. A 150–200 GB persistent workspace provides an initial storage budget; host RAM also needs sizing because the current loader materialises large padded arrays. Llama-3.2-1B weights are approximately 2.47 GB if activation extraction is needed; cached expert predictions avoid downloading or rerunning Gemma for these files. New infrastructure must use a new pod and new network volume, leaving the user's existing resources untouched.

[Machine-readable audit](mixture_shift_data_audit.json) records all 16 external-file counts, class counts and SHA-256 hashes, code revisions, the first-pass family counts and original-source sizes.

Local references, relative to `reliable-llm-monitoring/`:

- `experiments/configs/probe_ablation.yaml`: official models, datasets, cap and split settings.
- `experiments/configs/probe_ablation_accuracy_guarantee.yaml`: existing accuracy targets and coverage settings.
- `experiments/probe_ablation.py`: source sampling, score creation and artifact schema.
- `experiments/dv_ltt_cascade.py`: delegation rule and calibration/evaluation splitting.
- `experiments/ltt_coverage_validation.py`: saved-score independent grid and repeated-split entry point.
- `reliable_monitoring/learn_then_test.py`, `risks.py`, `bounds.py`: current test and selection primitives.
- `../models-under-pressure/src/models_under_pressure/eval_datasets/`: original conversion and label-generation code.
- `../verified_conformal_probes_writeup/aistats27/sections/mixture_robustness.tex`: Appendix J guarantee being tested.

The public stakes benchmark is [Arrrlex/models-under-pressure](https://huggingface.co/datasets/Arrrlex/models-under-pressure). Dataset identities above were checked against its creation code and the original medical sources; the local, dated file hashes define the experiment snapshot.
