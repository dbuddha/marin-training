# Seed-noise results

Author: Deepak Buddha. November 18, 2026.

- Forecasts committed in `16de03c` (21:38 UTC) under [protocol.md](protocol.md).
- DataDecide held-out sizes scored afterward with `score.py datadecide` (`results/datadecide.json`).
- Delphi GSM8K held-out budgets scored November 19 with `score.py delphi_gsm8k` (`results/delphi_gsm8k.json`).
- Uncheatable BPB has two definitions here, set by each part's source. Values read from `mariner-data` (`bpb__uncheatable`, for example Parts 3, 9, 9C-L, 24, 25.3, 27 and 28) are Calvin's byte-weighted aggregate of the 7 corpora (weights `aggregate_weight`). Values read from Marin's W&B key `eval/uncheatable_eval/macro_bpb` (the Delphi rows and Parts 18, 20, 23, 25.1 and 25.2) are the unweighted mean of the 7 corpora, which this file calls the macro. Part 29 and the Part 27 seed grid apply the byte weights to the W&B per-corpus values.

## DataDecide, committed analysis

Setup:

- Five recipes, three seeds each, fit on 150M, 300M and 530M at their shared steps.
- Scored at 1B (primary) and 750M (secondary).
- Log-likelihood is summed over the five recipes; higher is better.
- "Best baseline" is the best of B1 to B3 in that row.
- The pooled oracle assumes one σ for all five recipes, so per-recipe methods can exceed it.

Primary groups at 1B:

| Task / score | Seed SD (pooled) | Item SE | F1 forecast | F1 - best baseline | F2 - best baseline | Oracle - best baseline | F1 90% coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| ARC-Easy accuracy | 0.0120 | 0.0096 | 0.0198 | -1.87 | +0.38 | -0.01 | 0.8 |
| ARC-Easy gold log-prob per char | 0.0617 | 0.0077 | 0.124 | -3.20 | +6.49 | +0.01 | 0.2 |
| HellaSwag accuracy | 0.0029 | 0.0049 | 0.0044 | -1.22 | +0.05 | +0.03 | 0.6 |
| HellaSwag gold log-prob per char | 0.0017 | 0.0013 | 0.0013 | -0.92 | +0.43 | -0.21 | 0.8 |
| MMLU accuracy | 0.0011 | 0.0040 | 0.0021 | +0.48 | -0.28 | +3.04 | 0.8 |
| MMLU gold log-prob per char | 0.0101 | 0.0047 | 0.0563 | -9.67 | -2.50 | +2.67 | 0.2 |

All 20 task-and-score groups:

| Held-out size | F1 beats best baseline | F2 beats best baseline | Oracle within 1 of best baseline | Summed log-likelihood |
|---|---:|---:|---:|---|
| 1B | 4 of 20 | 11 of 20 | 13 of 20 | F1 -242.1, F2 765.5, B1 -3921.8, B2 486.3, B3 684.0, oracle 760.3 |
| 750M | 5 of 20 | 5 of 20 | 19 of 20 | F1 640.9, F2 677.3, B1 -20437.8, B2 628.8, B3 676.9, oracle 690.6 |

What the committed analysis shows:

1. **No usable compute law.** The power law in compute (F1) does not beat the baselines at 1B. Its 90% intervals miss the observed spread for log-probability scores. The preregistered kill criterion for a compute law is met, so no compute law is claimed for DataDecide or for Delphi.
2. **Item SE is a poor stand-in for seed noise.** Treating the item-sampling SE as the seed-noise level (B1, the assumption behind unpaired tie rules) has by far the worst score. The failure is concentrated in log-probability scores, where seed noise far exceeds item SE.
3. **One ratio from smaller runs works best.** A single ratio of seed variance to item variance, learned on smaller runs (F2), has the highest summed score at 1B and beats the best baseline in 11 of 20 groups. The margins are small.
4. **Little headroom.** The best simple baseline is within 1 log-likelihood unit of the pooled oracle in 13 of 20 groups at 1B. Five recipes with three seeds each leave little room to tell forecasting methods apart.

## Exploratory observations (not part of the committed test)

- **Seed noise depends on training phase.** Seed SD is largest where the shared checkpoint sits before the end of the learning-rate schedule: 530M at 89% of its schedule and 750M at 43%. It is smaller at 150M and 300M (98%) and at 1B (100%). For ARC-Easy log-probability the pooled seed SD runs 0.044, 0.016, 0.099, 0.076 and 0.062 from 150M to 1B. A law in compute alone cannot represent this. Checkpoints must be compared at the same schedule phase.
- **The ratio depends on the metric.** For accuracy on large benchmarks (HellaSwag, MMLU) seed SD is 0.29 to 0.75 times the item SE, so an item-SE tie rule is conservative there. For gold log-probability it is 1.1 to 12 times the item SE, so an item-SE rule would call many seed differences real.
- **The same holds on Delphi fitting rungs.** On hinted GSM8K (logit mixing at 0.7, fitting rungs only), seed SD ran 0.6 to 5.1 points, against item SEs of 1.0 to 2.0 points and rollout SDs of 0.3 to 0.4 points. The gain in the 3-seed mean between neighboring rungs is 0.7 to 7.3 points (November 22, from `forecasts/delphi_gsm8k.json`). The hinted-scaling-laws paper fits seed means; it reports a mean forecast error of 10.2 points with the original seed alone, against 3.3 with seed means.

## Delphi GSM8K, committed analysis

Scored November 19 with `score.py delphi_gsm8k`, after commit `16de03c`. Each held-out budget is one three-seed observation. All values are fractions of problems solved.

| Metric | Budget | Observed seed SD | F1 forecast | F1 - best baseline | F2 - best baseline | F1 90% interval covers |
|---|---|---:|---:|---:|---:|---|
| Logit mixing 0.7 (primary) | 1e21 | 0.0280 | 0.0510 | -0.49 | -0.05 | yes |
| Logit mixing 0.7 (primary) | 1e22 | 0.0026 | 0.0858 | -2.73 | -0.98 | no |
| Masking 0.5 | 1e21 | 0.0406 | 0.0673 | -0.18 | -0.58 | yes |
| Masking 0.5 | 1e22 | 0.0425 | 0.0761 | -0.32 | -0.56 | yes |
| Logit mixing 0.5 | 1e21 | 0.0329 | 0.0469 | -0.16 | -0.07 | yes |
| Logit mixing 0.5 | 1e22 | 0.0130 | 0.1173 | -3.13 | -0.78 | no |
| Logit mixing 1.0 | 1e21 | 0.0226 | 0.0254 | -0.01 | -0.01 | yes |
| Logit mixing 1.0 | 1e22 | 0.0076 | 0.0257 | -0.48 | -0.39 | yes |
| Unhinted | 1e21 | 0.0005 | 0.0025 | -0.80 | -0.55 | yes |
| Unhinted | 1e22 | 0.0000 | 0.0029 | -0.87 | -1.77 | yes |

Neither F1 nor F2 beats the best baseline at any held-out budget. F1 forecast rising noise. On the primary metric, observed seed SD instead fell from 2.8 points at 1e21 to 0.26 points at 1e22. As on DataDecide, no compute law is claimed. The ratio rule (F2) helps on DataDecide but not on Delphi GSM8K, which has nine rungs and one task.

## Part 2: eval selection under seed noise (committed analysis)

Protocol Part 2 and amendments were committed in `281ece5`, `440ad46` and `0ab0474` before any outcome. The run used 24 DataDecide recipes (276 pairs). The ten tasks have equal weight. MMLU is one task pooled over items across subjects (`extract.py`), so the released aggregate alone cannot reproduce this target. One-seed scores average the three same-index comparisons. Truth is the sign of the 3-seed mean macro accuracy at 1B. Decisions were made at 300M (step 45000, primary) and at 150M (step 37500). SNR was computed at 150M. Script: `select_evals.py`. Output: `results/eval_selection.json`.

Decision accuracy over recipe pairs:

| Decide at | Seeds per recipe | Aggregate of 10 tasks | SNR-selected single eval (HellaSwag gold log-prob, SNR 8.83) | Hindsight-best single eval | Selected - aggregate, 95% bootstrap CI |
|---|---:|---:|---:|---|---|
| 300M | 1 | 0.822 | 0.570 | CSQA accuracy, 0.819 | -0.447 to -0.048 |
| 300M | 3 | 0.848 | 0.569 | CSQA accuracy, 0.848 | -0.472 to -0.072 |
| 150M | 1 | 0.797 | 0.600 | OpenBookQA gold log-prob, 0.786 | -0.398 to +0.030 |
| 150M | 3 | 0.808 | 0.605 | CSQA accuracy, 0.815 | -0.410 to +0.019 |

Post hoc: when the highest-SNR eval is picked again inside each bootstrap draw, the one-seed 300M interval is -0.394 to +0.012 (`claim_checks.py`, `results/claim_checks.json` key `q1_datadecide_repicked_ci95`).

Gate thresholds, aggregate at 300M with one seed per recipe:

| Rule | Share of pairs called | Accuracy when called |
|---|---:|---:|
| Unpaired item-SE rule | 0.75 | 0.886 |
| Fixed 1% relative band | 0.89 | 0.852 |
| F2 ratio rule (seed variance = 2.69 x item variance, calibrated at 150M only) | 0.61 | 0.919 |

What the committed analysis shows:

1. **Selecting one eval by SNR fails.** The highest-SNR eval separates recipes reliably, but it ranks them differently from the target, and it picks the 1B winner only 57% of the time. At 300M the interval excludes zero.
2. **At 300M the average beats the SNR rule.** CSQA, chosen in hindsight, trails the average with one seed and ties it with three. At 150M with three seeds the best hindsight score exceeds the average (0.815 against 0.808).
3. **Item SE understates seed noise for the aggregate.** For the 10-task aggregate, seed variance is 2.7 times item variance at 150M. A gate calibrated with that ratio calls fewer pairs, and is right more often, than the item-SE rule.

Exploratory, from the same runs:

- Decision accuracy at 300M by single eval ranges from 0.82 (CSQA accuracy) down to 0.44 (PIQA accuracy, which ranks recipes against the 1B macro winner).
- SNR at 150M does not order the evals by accuracy. ARC-Easy accuracy has SNR 8.05 and accuracy 0.78, while HellaSwag accuracy has SNR 2.88 and accuracy 0.71.

Exploratory, November 21: does the target explain the SNR failure? [#5247](https://github.com/marin-community/marin/issues/5247) ended on "accuracy is itself noise; just use the smooth proxy with the highest SNR". Same runs and functions as `select_evals.py`, decisions at 300M with one seed per recipe, 276 pairs. "Macro log-prob" is the mean gold log-prob per character over the 10 tasks.

| Picker at 300M | 1B macro accuracy (primary truth) | 1B macro log-prob | 1B HellaSwag log-prob | 1B HellaSwag accuracy |
|---|---:|---:|---:|---:|
| Macro accuracy | 0.822 | 0.779 | 0.435 | 0.537 |
| Macro log-prob | 0.844 | 0.844 | 0.466 | 0.542 |
| HellaSwag log-prob (highest SNR) | 0.570 | 0.510 | 0.941 | 0.833 |
| CSQA accuracy | 0.819 | 0.798 | 0.603 | 0.679 |

- The 1B macro accuracy and macro log-prob rankings agree on 0.899 of pairs. A smooth target does not rescue the SNR pick (0.510).
- HellaSwag log-prob tracks HellaSwag itself across scale (0.941). The failure is breadth, not smoothness.
- The average of the smooth proxies is the best picker for both broad targets.
- Target noise does not explain the gap. Single-seed 1B macro-accuracy rankings agree with each other on 0.89 to 0.91 of pairs. On the 184 pairs where the 1B macro-accuracy gap exceeds 3 standard errors of the 3-seed mean difference, HellaSwag log-prob gets 0.611 and macro accuracy gets 0.893. Against macro log-prob on its 96 such pairs, HellaSwag log-prob gets 0.399.
- The 0.899 agreement between the two 1B targets is weak evidence on its own, because both come from the same seeds.

What this means for Calvin's point: in these pretraining ladders, every eval reuses the same training runs. So an aggregate adds evaluation compute but no training runs. Where an eval needs its own repeated samples, such as generation-based evals, the cost argument differs and should be measured separately.

## Part 3: eval selection on Marin swarms (committed analysis)

Protocol Part 3 was committed in `050610e` and amended in `4105486`, before any swarm metric was read. The script was committed in `bbb25a0` and run once on November 22. Data: `Calvin-Xu/mariner-data` revision `836a894`. Script: `swarm_select.py`. Output: `results/swarm_selection.json`. Every score is BPB.

**3A.** Decisions on Llama 160M/1.2B tokens (1.1e18 FLOPs); truth on Llama 200M/6B tokens (7.2e18 FLOPs). One run per mixture, 238 sampled mixtures, 28,203 pairs. SNR at the small rung uses its 10 proportional repeats. No mixture was dropped.

| Truth at 200M/6B | Aggregate (R1) | Highest-SNR single task (R2) | Top-5 SNR mean (R3) | Hindsight-best single task (R4) | R2 - R1, 95% CI |
|---|---:|---:|---:|---|---|
| T1: OBE Easy mean BPB | 0.811 | 0.520 (SciQ, SNR 22.8) | 0.599 | MT-MBPP R, 0.784 | -0.338 to -0.243 |
| T2: Uncheatable BPB | 0.822 | 0.513 (BBC News, SNR 24.0) | not run | GitHub Python, 0.771 | -0.354 to -0.265 |
| T3: half B at large, rules see half A | 0.776 | 0.529 (SciQ) | 0.665 | MT-MBPP JavaScript, 0.747 | -0.295 to -0.197 |

- R3 - R1: -0.252 to -0.172 on T1, and -0.143 to -0.080 on T3.
- All 280 shared mixtures (adding 3 baselines and 39 single-bucket removals): T1 0.780 against 0.439 (CI -0.385 to -0.299), T2 0.800 against 0.538, T3 0.764 against 0.446. On this expanded set the best single task chosen in hindsight beats the average on T1 (MT-MBPP R, 0.796 against 0.780, `swarm_selection.json`, `3A_all_shared.T1`).
- Target noise: the repeat SD of OBE Easy BPB at 200M/6B is 0.0035. On the 20,929 clear pairs, the aggregate gets 0.883, SciQ 0.523, the top-5 mean 0.625 and the hindsight-best task 0.856. The approximate noise ceiling is 0.965.

What the committed analysis shows:

1. **Part 2 replicates on Marin's mixtures.** Every fixed reading is "replicates Part 2". The SNR-selected single task is worse than the aggregate on all three targets and both mixture sets, and every interval excludes zero. On T1 it is near chance.
2. **On the 238 sampled mixtures, the average beats the best single task in hindsight** on all three targets. T3 separates task IDs but both halves include MBPP problems.
3. **Five high-SNR tasks beat one**, but stay well short of the aggregate.
4. **Target noise does not explain the gap.** On clear pairs the aggregate rises to 0.883 and SciQ stays at 0.523.

**3B, the ladder (descriptive).** Decisions at 3e18 (Qwen3 358M, 1.58B tokens); truth at 1e21 (3.38B parameters, 46.3B tokens). SNR from the Qwen3 swarm. Correct pairs:

| Truth at 1e21 | Aggregate | Highest-SNR single task | Top-5 SNR mean | Hindsight-best |
|---|---:|---:|---:|---:|
| OBE Easy BPB, seed-0 run at 3e18 | 15 of 15 | 7 of 15 (SciQ) | 12 of 15 | 15 of 15 |
| OBE Easy BPB, mean of 3e18 runs | 15 of 15 | 9 of 15 | 13 of 15 | 15 of 15 |
| Mean accuracy over 51 tasks, 4 runs, seed-0 run | 6 of 6 | 2 of 6 | 5 of 6 | 6 of 6 |
| Uncheatable BPB, seed-0 run | 15 of 15 | 4 of 15 (Wikipedia) | not run | 13 of 15 |

The MARINER and Olmix proposals were optimized for the small-scale aggregates, so the aggregate is favored at 3e18. Six mixtures cannot separate the rules on their own.

Exploratory, November 22, from the same runs (not in the plan):

- **SNR does not predict transfer.** Across the 51 OBE Easy tasks, the Spearman correlation of small-rung SNR with T1 decision accuracy is 0.06 (p 0.67). Per-task accuracy runs from 0.47 to 0.78.
- **SciQ does not track itself.** SciQ at 160M picks the SciQ winner at 200M/6B in 0.571 of pairs. HellaSwag on DataDecide tracked itself at 0.941. BBC News does track itself (0.831) but not the Uncheatable aggregate (0.513). So here the failure is rung-to-rung instability as well as breadth. The larger rung repeats small buckets more, which may move single tasks.
- **The aggregate has a lower SNR than the pick.** OBE Easy SNR is 8.1 at 160M, against 22.8 for SciQ.
- **Repeat SD.** OBE Easy BPB: 0.0054 at Llama 160M/1.2B, 0.0035 at Llama 200M/6B, 0.0038 at Qwen3 360M/1.6B. Uncheatable BPB: 0.0011, 0.0012, 0.0009. Median task SNR: 6.4, 5.4, 7.2.

Limits of Part 3: one run per mixture; noise from the repeats of one mixture; Llama repeats vary the trainer seed with the data seed unset, while the Llama mixtures fix trainer seed 0 and vary the data seed, so the Llama SNRs compare different kinds of noise (Part 9.2 E); a 6.4x compute step in 3A; 6 mixtures in 3B.

**Verification, November 22** (`check_swarm.py`, separate code from `swarm_select.py`):

- Run counts are 291, 290 and 290, each with 238 sampled designs and 10 repeats. `bpb__obe_easy` equals the mean of its 51 tasks to 1e-15. `bpb__uncheatable` equals the `aggregate_weight` mean of its 7 corpora to 3e-8.
- Calvin Xu's Spearman correlations in his #11953 comment are reproduced exactly: 0.92 and 0.85 (160M with Qwen3 360M) and 0.62 and 0.55 (200M with Qwen3 360M), for Uncheatable and OBE Easy.
- Decision accuracy from Kendall's tau, (1 + τ) / 2, gives 0.811 and 0.520 again. Bootstrap seeds 1 and 2 give R2 - R1 intervals of -0.337 to -0.244 and -0.341 to -0.243.
- The Qwen3 swarm has the same 290 run labels. Its weights differ from the Llama swarms by at most 5e-4, so its `mixture_id` hashes differ. Part 3 matched only the two Llama swarms and is not affected.

Exploratory, November 22, after the verification:

- **Other rung pairs.** Matched by run label, 238 mixtures. Llama 160M to Qwen3 360M: aggregate 0.837, SciQ 0.612. Qwen3 360M to Llama 200M/6B: aggregate 0.697, SciQ 0.494.
- **Calvin's own SNRs** (`fits_reliability`, Qwen3 swarm) use the same repeat SDs as ours, but a different design panel. Their top OBE Easy task is HellaSwag (SNR 16.3). As the single pick from 160M to 200M/6B, HellaSwag gets 0.518 (46th of 51 tasks); SciQ is 45th. The median single task gets 0.692.
- **Best-mixture view, November 26.** For each rule, take the mixture it ranks best at 160M (238 sampled mixtures). OBE Easy target: the aggregate's pick is 12th of 238 at 200M/6B (regret 0.018 BPB, 5 of its top 10 in the true top 10); SciQ's pick is 59th (regret 0.053, 1 of 10); HellaSwag's is 44th (0 of 10). Uncheatable target: the aggregate's pick is 2nd (regret 0.006, 7 of 10); BBC News's is 109th (regret 0.044, 3 of 10). Decision accuracy within the true top quarter: aggregate 0.692 against SciQ 0.456 (OBE Easy), 0.778 against 0.623 for BBC News (Uncheatable).
- **SciQ's instability is not target noise.** SciQ's SNR is 9.1 at 200M/6B. On pairs clearly apart in SciQ at 200M/6B, SciQ at 160M agrees on 0.581, against a noise ceiling of 0.916. BBC News agrees with itself on 0.883 of its clear pairs.
- **Audit, November 26** (separate recomputation of both public texts, then checked by hand):
  - #5247 chose, for each task, the smooth proxy with the highest SNR. It did not adopt a single eval. The issue body and the progress report described it wrongly.
  - Calvin's SNR-threshold subsets (from `fits_reliability`, Qwen3 swarm, 280 fit runs), decided at 160M against OBE Easy at 200M/6B: SNR≥2 (49 tasks) 0.809, SNR≥5 (32) 0.799, SNR≥8 (17) 0.773. The full aggregate gets 0.811. These thresholds use a different ranking from the 160M top five and top one.
  - Breadth sets a ceiling. At the same rung, SciQ orders 0.601 (160M), 0.593 (200M/6B) and 0.664 (Qwen3) of pairs like the OBE Easy aggregate; HellaSwag 0.553, 0.571 and 0.643.
  - SNR at 160M against each task's own 200M/6B ranking gives Spearman 0.28 over 51 tasks (median self-agreement 0.79). Against the aggregate it is 0.06. The nominal p = 0.049 for the first coefficient assumes independent tasks. After dropping the 17 translations that share problems with MBPP the first coefficient is 0.16 (post hoc, `swarm_select.py` scores over all 238 mixtures).
  - Ladder: 14 of 15 pairs are more than 2 SDs of a two-run difference apart at 3e18. HellaSwag at 3e18 gets 1 of 15.
  - DataDecide: CSQA accuracy, the best hindsight score at 300M with one seed (0.819), gets 0.728 at 150M.
  - With 3 seeds, the Delphi MMLU 0-shot log-prob ratio change (4.1 to 1.0) has p about 0.12, and the MMLU accuracy ratio of 1.28 is within noise of 1 (p about 0.19). SciQ's SNR of 22.8 has a 95% range of about 12.5 to 33 from 10 repeats.
- **GDsuite** (`WillHeld/gdsuite-delphi-result`, revision `23a2556`, task summaries only; `gdsuite_noise.py`). On the same Delphi seed triples, two-choice `hard_acc` seed SD is a median 9.8 times the binomial item SE at 1e21 (17 tasks) and 9.1 times at 1e22 (21 tasks). Items are templated, so the binomial SE understates item noise and these ratios run high.

## Delphi on Marin's suite (GPU, complete)

All 13 runs finished on November 19 between 13:24 and 17:45 UTC: seven first-pass runs including the A/A repeat, and six 5-shot runs. The numbers are in `results/delphi_suite.json`.

**Fidelity, averaged per subject as Marin does:** MMLU `choice_logprob` matches Marin's published values within 0.0006 at both scales and both shot counts, and accuracy within 0.33 points. GSM8K matches within 0.0008 bits per byte. HumanEval does not match, at 0.615 vs 0.519 (1e21) and 0.482 vs 0.414 (1e22).

**Seed SD / item SE** (micro averages; item SE from the default seed):

| Metric | 1e21 | 1e22 |
|---|---:|---:|
| MMLU 0-shot accuracy | 1.28 | 1.35 |
| MMLU 0-shot gold-choice log-prob | 4.10 | 1.03 |
| MMLU 5-shot accuracy | 0.71 | 0.69 |
| MMLU 5-shot gold-choice log-prob | 1.99 | 1.83 |
| GSM8K bits per byte | 2.61 | 0.56 |
| HumanEval bits per byte | 0.05 | 1.02 |

The ratio is not stable across scale for soft metrics. That matches the F2 result on Delphi GSM8K: a ratio calibrated at one scale may not transfer to another.

**MMLU answers between seeds:** 39% to 65% of answers change. Correctness flips on 24% to 34% of questions.

**Exploratory, all subjects, not the preregistered split:**

- **The November 13 score-gap test.** The default seed's top-two gap catches 19% to 25% of the seed 42 versus 62746 correctness changes at a 20% review budget, against 20% for random review. That is -0.9 to +5.5 extra changes per 100 reviews against uniform random. So at Delphi scale the margin barely predicts seed flips at 0-shot and only modestly at 5-shot.
- **Flip transfer across scale.** A question that flips among seeds at 1e21 flips at 1e22 with probability 0.49, against 0.40 for one that is stable at 1e21 (phi 0.10). Whether a question flips is mostly not a stable property of the question across scale.

## Delphi on Marin's suite (GPU, first report)

Pod `wp0tx1trbm5bjv`, H100 SXM, `stanford-crfm/lm-evaluation-harness@d5e3391f` with the HF backend in BF16, using Marin's task definitions.

**Fidelity on the 1e21 default seed:**

| Metric | This run | Marin published |
|---|---:|---:|
| MMLU 0-shot accuracy | 0.2700 (micro; group value) | 0.2710 |
| MMLU 0-shot `choice_logprob` | -1.51430 (macro over subjects, the fork's group aggregation) | -1.51440 |
| GSM8K 5-shot bits per byte | 0.5637 | 0.5631 |
| HumanEval 10-shot bits per byte | 0.6147 | 0.5195 |

- **HumanEval does not match** and is reported as this harness only. The cause is not truncation: the longest context is 2,669 tokens, under the 4,096 limit.
- **A/A check:** scoring the 1e21 default weights twice gave zero difference on every per-question value.

**1e21 seed triple** (default, 42, 62746), on this harness:

| Metric | Seed means | Seed SD | Item SE (default seed) | Seed SD / item SE |
|---|---|---:|---:|---:|
| MMLU 0-shot accuracy | 0.2700, 0.2762, 0.2667 | 0.0048 | 0.0037 | 1.3 |
| MMLU 0-shot gold-choice log-prob (micro) | -1.555, -1.574, -1.620 | 0.0334 | 0.0081 | 4.1 |
| GSM8K 5-shot bits per byte | 0.5637, 0.5786, 0.5896 | 0.0130 | 0.0050 | 2.6 |
| HumanEval 10-shot bits per byte | 0.6147, 0.6167, 0.6146 | 0.0012 | 0.0214 | 0.05 |

- **Answers move a lot.** Between seed pairs, the MMLU answer changes on 55% to 60% of questions, and correctness flips on 28% to 31%. The model is near chance.
- **Soft metrics are under-covered by item SE.** For the soft metrics Delphi uses to forecast, seed SD is 2.6 to 4.1 times the item SE. This matches the DataDecide pattern. The 1e22 triple and the 5-shot pass are still running.

## Option C: 11-rung Delphi W&B loss vs hinted GSM8K, and error analysis (December 1, CPU, audited)

Note, December 8: a code difference between seed 0 and the other seeds is recorded only at 1e21. Read "same-codebase" below as "seeds 42 and 62746, run together": September at nine budgets, March at 1e21 and 1e22.

All 20 previously blocked Delphi seed checkpoints from [#10555](https://github.com/marin-community/marin/pull/10555) and [#10758](https://github.com/marin-community/marin/issues/10758) were found public under `rohithck/delphi-*` (Apache-2.0, uploaded October 29), and all 35 training runs (22 `#10555` repeats/controls, 7 original `isoflop-*`, 6 `1e21`/`1e22` optimal runs) were pulled from public W&B `marin-community/marin`. Scripts: `delphi_wandb.py`, `error_analysis.py` (fixed after a separate recheck). Outputs: `results/delphi_wandb.json`, `results/error_analysis.json`.

### 1. Delphi 11-rung Paloma and Uncheatable seed noise (3e18 to 1e22)

- **Seed semantics confirmed at all 11 rungs:** `data_seed` is `None` on every run, including all three `1e22` runs (`trainer.seed` 0, 42, 62746).
- **Delphi launches (7 mixed budgets, 3e18 to 3e20).** The February seed-0 runs have lower loss than the mean of the September runs on 7 of 7 mixed rungs for Paloma-14 (sign-test two-sided p = 0.016), 7 of 7 for Uncheatable (p = 0.016) and 6 of 7 for Paloma-16 (p = 0.125). Comparing seed 0 with both runs individually instead gives 6, 5 and 5 budgets (post hoc, `delphi_wandb.json`, `rungs`). Same-seed control reruns at 3e18 and 9e18 shift Paloma-16 by +0.00268 and +0.00480 and Uncheatable macro BPB by −0.00077 and +0.00150. Excluding seed 0 from all seven reduces pooled Paloma-16 variance by 50.6% (`0.00343` mixed vs `0.00241` for seeds 42 and 62746). Seed and launch both change, so `drift_share_of_mixed_variance` does not identify a launch effect. Same-codebase `42 vs 62746` pairs (plus clean 3-seed rungs `5e19`, `6e20`, `1e22`, and `3e18`/`9e18` control reruns) are therefore the primary estimator (designated in commit `303fb4f` before Part 5 blind forecasts).
- **Paloma subset variance.** The [October 13 comment](https://github.com/marin-community/marin/issues/9514#issuecomment-6148216908) gives the SD of a two-seed paired difference on d512, 0.0016 on Paloma-16 and 0.0013 on Paloma-14. `noise_table.py` now keeps those as source values only. They do not identify per-run SDs without assumptions about pairing. The Delphi calculation below is separate.
  - Across all 11 rungs (same-codebase `42 vs 62746`, raw pooled): `ptb` carries 53.2% of Paloma-16 variance (`ptb + wikitext_103` = 49.4%), and removing both cuts pooled SD from `0.00213` to `0.00158` (-25.7%). Per-rung normalized: `ptb` = 62.6% (`ptb + wikitext_103` = 67.7%, -28.4% SD). Clean 5-rung 3-seed same-codebase: `ptb + wikitext_103` = 45.4% (`0.00242` to `0.00185`, -23.6%). Individual per-rung shares vary widely with 2 df (from -0.16 at `5e19` to +1.00 at `3e19`; +0.11 at `1e22`).
- **Scale trends on same-codebase `42 vs 62746`:** Paloma-16 SD vs log compute gives Spearman `-0.318` (p = 0.340) and Paloma-14 gives `0.000` (p = 1.000); Uncheatable gives Spearman `-0.600` (p = 0.051, Pearson `-0.603`, p = 0.050). Including seed 0 gives a steeper Paloma-16 correlation (`-0.600`). It changes both seed and launch at the small budgets.
- **Pretraining loss noise vs hinted GSM8K noise across 11 rungs (underpowered):** There are only 11 budgets and one or two degrees of freedom for each SD. Detectability depends on how far apart the true SDs are across budgets. On primary `logit_mix@0.7` (before multiplicity correction across 10+ tests): same-codebase Paloma-16 gives Spearman `-0.582` (p = 0.060, CI `[-0.88, +0.03]`), Paloma-14 `-0.682` (p = 0.021), Uncheatable `-0.636` (p = 0.035); on `mask@0.5`, Paloma-16 gives `+0.082` (p = 0.811). Hinted GSM8K seed SD (up to 0.051) is an order of magnitude larger relative to rung gains than Paloma loss SD (`~0.002`).

### 2. Noise vs transfer split and task weighting (exploratory, exact U-stat + empirical MC)

- **Swarm repeat seed semantics:** Llama `160M/1.2B` and `200M/6B` repeats vary `trainer_seed` (`10000..10009`) with `data_seed` unset (init + data order); Qwen3 `360M/1.6B` repeats fix `trainer_seed = 0` and vary `data_seed` only (`669400..669409`).
- **Swarm disagreement against a noise model** (exploratory, `error_analysis.py`, 238 mixtures, 28,203 pairs). The simulation treats the observed target scores as truth and adds independent Gaussian noise at both sizes using repeat SDs. The excess is descriptive. Size, schedule and repetition change together.
  - `160M/1.2B -> 200M/6B` OBE Easy. Observed error `18.9%` versus `5.3%` in the simulation, a difference of `13.6` points (observed correlation `0.768`, corrected for attenuation `0.778`, target-clear error `11.7%`).
  - `160M/1.2B -> 200M/6B` Uncheatable: observed error `17.8%` = `2.8%` noise + `+15.0%` excess over the model (target-clear error `12.4%`).
  - `160M/1.2B -> Qwen3 360M/1.6B` OBE Easy: observed error `16.3%` = `5.4%` noise + `+10.9%` excess over the model (target-clear `10.2%`).
  - `Qwen3 360M/1.6B -> Llama 200M/6B` OBE Easy (5x token repetition jump): observed error `30.3%` = `4.2%` noise + `+26.0%` excess over the model (target-clear `25.1%`).
- **Per-task macro variance concentration on DataDecide (300M, 24 recipes):** `boolq` carries 67.7% of 10-task macro accuracy seed variance (`openbookqa` adds 12.0%; 2 of 10 tasks = 79.6%).
- **Task weighting with 2,000-draw bootstrap 95% CIs (mixed across transitions):**
  - DataDecide (300M k=1 -> 1B): equal acc `0.822`, inv-SD raw `0.832` (CI `[-0.039, +0.053]`), z-score SNR acc `0.832` (CI `[-0.039, +0.053]`), equal gold log-prob `0.844`, while raw inv-var log-prob collapses to `0.638` (CI `[-0.377, -0.043]`, putting 84.3% weight on HellaSwag).
  - Marin swarms (`160M -> 200M/6B`): equal-51 `0.811`, z-score equal `0.831` (+2.0 pp, CI `[+0.012, +0.030]`), inv-SD raw `0.819` (+0.9 pp, CI `[+0.0002, +0.0175]`), inv-var raw `0.825` (CI `[-0.001, +0.028]`, 46% weight in 5 tasks), SNR-weighted raw `0.768` (CI `[-0.060, -0.027]`).
  - Cross-architecture check (`160M -> Qwen3 360M`): equal-51 `0.837` beats raw inv-var (`0.798`, CI `[-0.054, -0.024]`) and inv-SD (`0.828`, CI `[-0.018, -0.001]`), while z-score equal is `0.828` (CI `[-0.017, +0.000]`) and SNR-weighted raw is `0.836` (CI `[-0.018, +0.015]`).

### 3. Crossed random-effects decomposition and paired vs unpaired FPR (`random_effects.py`, DataDecide, exploratory)

Model within each task $t$: $y_{s,i} = \mu + u_{s,t} + v_i + e_{s,i}$ (per-task seed shift $u_{s,t}$, item difficulty $v_i$, seed x item interaction $e_{s,i}$). Mean squares are pooled across the 24 recipes before truncating $\hat\sigma_{\text{seed}}^2$ at zero (avoiding per-recipe upward truncation bias). Output: `results/random_effects.json`.

- **Per-task seed shift dominates soft metrics within a task, while tasks are nearly uncorrelated across the suite:** At 300M across all 10 tasks (24 recipes), pooled per-task seed share $\sigma_{\text{seed}}^2 / (\sigma_{\text{seed}}^2 + \sigma_{\text{inter}}^2 / N)$ is **0.892 to 1.000** on gold log-probability (`lpc`: `0.998` on `mmlu`, `1.000` on `boolq`, `0.982` on `hellaswag`) and **0.000 to 0.981** on accuracy (`0.000` on `winogrande`, `0.065` on `piqa`, `0.317` on `mmlu`, `0.675` on `hellaswag`, `0.981` on `boolq`). Across tasks, mean off-diagonal seed-shift correlation is only `0.076` (acc, `var/indep = 1.04x`) and `0.248` (`lpc`, `var/indep = 1.86x`), so adding more *tasks* averages down seed shifts while adding more *items inside one task* cannot.
- **When item-SE tie rules (such as Marin [#10197](https://github.com/marin-community/marin/issues/10197), designed for fixed checkpoints; omitting its $1/\sqrt{0.9}$ factor) are reused for recipe comparisons, pairing makes false promotions much worse (72 same-recipe pairs per scale, nominal 5%):**
  - 150M 10-task macro: `acc` unpaired `27.8%` -> paired **`41.7%`**; `lpc` unpaired `45.8%` -> paired **`90.3%`**.
  - 300M 10-task macro: `acc` unpaired `30.6%` -> paired **`47.2%`**; `lpc` unpaired `27.8%` -> paired **`81.9%`**.
  - 1B 10-task macro: `acc` unpaired `15.3%` -> paired **`25.0%`**; `lpc` unpaired `27.8%` -> paired **`69.4%`**.

### 4. Bayesian optimal-stopping MDP (`stopping_mdp.py`, DataDecide 300M -> 1B, exploratory)

Grid backward DP (401-point grid) over Normal-Normal posterior `(k, mu_k)` with prior gap SD and seed noise calibrated on `150M` only, evaluated across all 276 recipe pairs and all 6 seed orders at `300M -> 1B`. Output: `results/stopping_mdp.json`.

- **Calibrated threshold gate (separate from MDP, $c^2 = 2.69$ fit at 150M):** cuts 300M same-recipe FPR (72 pairs, nominal 5%) from `22/72 = 30.6%` (unpaired item SE) to `1/72 = 1.4%`.
- **Adaptive stopping Pareto curve vs fixed seed counts:**
  - Fixed `k = 1`: `1.00` seed pairs, `0.8225` 1B DA (`7.13%` 300M-mean error).
  - Fixed `k = 2`: `2.00` seed pairs, `0.8321` 1B DA (`3.99%` 300M-mean error).
  - Fixed `k = 3`: `3.00` seed pairs, `0.8478` 1B DA (`0.00%` 300M-mean error; `k=3 - k=1` 1B DA 95% CI `[-0.0076, +0.0579]`).
  - Stopping MDP ($\lambda = 0.02$): **`1.34` avg seed pairs per isolated A/B comparison** (-55% compute vs fixed `k = 3`) reduces disagreement with the mean of the same three 300M seed pairs over all six orders from `7.13%` to **`1.09%`** and achieves `0.8454` 1B DA. Recipe-bootstrap 95% CIs on 1B DA differences cross zero (`MDP - k=2`: `[-0.0038, +0.0312]`; `MDP - k=3`: `[-0.0187, +0.0109]`). For an all-pairs 24-recipe ranking, taking the maximum seeds needed per recipe across its 23 pairs requires `2.93` seeds/recipe (~2% saving), so the compute saving applies to isolated A/B screening.

## Part 4: 10-seed per-question evaluation on Marin swarms (committed, GPU complete)

Protocol Part 4 was committed in `29b7f30` and amended in `49bc6c5` before running. All 30 repeat checkpoints (`proportional_repeat_00`..`09` across `Llama 160M/1.2B`, `Llama 200M/6B`, and `Qwen3 360M/1.6B`) were evaluated on H100 pod `yxygdjz1y8mm7a` (now terminated) using exact `allenai/OLMo-Eval@b0cb464f` tasks, `encode_context_and_continuation`, and `BitsPerByteScorer` (`pod/score_calvin_fast.py`, 51/51 OBE Easy tasks, 88,592 gold continuations per checkpoint). Compact per-question outputs are archived at [dbuddha/marin-seed-noise-evals](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) (`part4_calvin_10seed`), and all 30 repeat checkpoints (`29.2 GB`, Apache-2.0) are mirrored at [dbuddha/mariner-swarm-repeats](https://huggingface.co/dbuddha/mariner-swarm-repeats). Script: `analyze_part4_calvin.py`. Output: `results/part4_calvin_10seed.json`.

- **Pilot Gate 1 (determinism):** A/A repeat on `llama_160m_1p2b/proportional_repeat_00` over all 88,592 ID-matched items gave `max_abs_diff = 0`.
- **Pilot Gate 2 (mean fidelity):** 51/51 tasks matched (`obe_easy` mean `1.249581` vs Calvin `1.249373`, diff `+0.000209`, Spearman `0.999910`, median abs error `0.000214`, max `0.001839`).
- **Post-sweep Gate 3 (10-seed SD fidelity vs `mariner-data`):** All 51 tasks match `mariner-data` means within `0.0016` BPB (`0.00158` Llama 160M, `0.00145` Llama 200M/6B, `0.00068` Qwen3 360M); median task SD ratio (ours/ref) is `0.9990` (`Llama 160M`, per-task range `0.981` to `1.020`), `0.9986` (`Llama 200M/6B`, range `0.962` to `1.049`), and `0.9987` (`Qwen3 360M`, range `0.983` to `1.017`).
- **MT-MBPP item clustering (post hoc, after the planned item comparison).** Because the 17 `mt_mbpp_*` tasks share the same 500 problems, aggregate item SEs cluster those 17 languages by problem ID first (accounting for their `8.4x` unpaired / `3.4x` paired item covariance). The original analysis fitted the planned variance components per task but omitted the planned aggregate decomposition. In a post hoc calculation for the fixed 51-task mean, I subtract half the mean squared paired SE over the 45 pairs from the variance across ten seed scores. Dividing the remainder by that variance gives shift shares of 98.7%, 97.5% and 97.5% in table order. With original MBPP in the cluster they are 98.7%, 97.4% and 97.3%. This assumes independent item samples across blocks and preserves the 51 original task weights. `results/p4_mbpp_sensitivity.json` gives the components under `aggregate`.

| Swarm (10 repeats = 9 df, 45 correlated pairs) | Repeat semantics | OBE Easy SD (ref) | Clustered item SE, repeat 00 | SD / SE | Med. task seed share | Task seed corr | Clustered Unpaired FPR | Clustered Paired FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Llama 160M/1.2B | `trainer_seed` (init+data) | 0.00537 (0.00540) | 0.00389 | 1.38x | 0.972 | 0.051 | 0.133 (6/45) | **0.844 (38/45)** |
| Llama 200M/6B | `trainer_seed` (init+data) | 0.00345 (0.00351) | 0.00349 | 0.99x | 0.965 | 0.018 | 0.044 (2/45) | **0.867 (39/45)** |
| Qwen3 360M/1.6B | `data_seed` only (trainer fixed) | 0.00376 (0.00377) | 0.00373 | 1.01x | 0.967 | 0.012 | 0.067 (3/45) | **0.756 (34/45)** |

What Part 4 shows:

1. **Pairing items misses shifts shared by a task.** The median share of within-task seed variance due to the task shift is 96.5% to 97.2%. Mean off-diagonal seed correlations of 0.012 to 0.051 can still matter. The variance of the mean is 1.08 to 2.60 times what independence predicts. Across 45 overlapping same-recipe pairs per swarm, the clustered paired rule calls 34 to 39 different (75.6% to 86.7%). The unpaired rule calls 2 to 6 (4.4% to 13.3%). Its agreement with 5% in some swarms need not transfer.
2. **`data_seed` alone (with identical weight initialization) produces the same trap:** On `Qwen3 360M/1.6B` (`trainer_seed = 0`, only `data_seed` varies), median per-task seed share is still **96.7%** and clustered aggregate paired FPR is **75.6%** (34/45 vs 3/45 unpaired).

## Part 5: Full 11-rung Delphi seed ladder + blind forecasts (committed, GPU complete)

Protocol Part 5 was committed in `29b7f30` and amended in `49bc6c5` before running. All 27 checkpoints from `3e18` to `6e20` (20 `rohithck/delphi-*` + 7 `marin-community/delphi-*`) were evaluated on H100 pod `b9u6v1r0twjxsa` (now terminated and confirmed `404` via `get-pod`) using `stanford-crfm/lm-evaluation-harness@d5e3391f` in BF16 with `--seed 0,0,0,0`. Blind forecasts for `hellaswag` (`acc_norm`, `gold_lpc`) and `arc_easy` (`acc_norm`, `gold_lpc`) were fitted strictly on `3e18`..`6e20` and committed in `20f96a8` (09:15:53 UTC) BEFORE evaluating `1e21` and `1e22` (first held-out output written at 09:20:19 UTC). All 33 compact per-question files are archived at [dbuddha/marin-seed-noise-evals](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) (`part5_delphi_11rung`). Script: `analyze_part5_delphi.py`. Output: `results/part5_delphi_11rung.json`.

- **Exact fidelity across all 9 published Marin default rungs (`3e18` to `1e22`):**
  - `gsm8k/bpb` (`--seed 0,0,0,0`): matches Marin's published values within `-0.00005` to `+0.00035` BPB at every single rung (`1e21`: `0.56323` vs `0.56312`, diff `+0.00011`; `1e22`: `0.43843` vs `0.43839`, diff `+0.00003`).
  - `mmlu0/choice_logprob` (`3e18`..`3e20`): matches within `-0.00061` to `+0.00053`; `mmlu0/acc` within `-0.00234` to `+0.00180`.
  - `humaneval/bpb`: retains known harness offset (`+0.07` to `+0.21` BPB across `3e18`..`1e22`: `+0.121` to `+0.214` on `3e18`..`3e20`, `+0.095` at `1e21`, `+0.068` at `1e22`) and is reported as this harness only.
- **Blind preregistered forecast results (`1e21` and `1e22`, committed `20f96a8`):**
  - **Same-codebase (`42 vs 62746`, designated primary in `303fb4f` before forecasting):** F1 beats best baseline in `2/8` cells (tiny gains `+0.09`, `+0.21`) and suffers catastrophic extrapolation on `arc_easy/gold_lpc` at `1e22` (predicting SD `0.00109` vs observed `0.03071`, `3.49x` item SE, LL `-389.09`); summed LL across all 8 cells: **F1 `-333.4`**, **F2 `+76.9`**, **B1 `+75.1`**, **B2 `-33.0`**, **B3 `+79.5`**, **Oracle `+85.3`**. Excluding that single catastrophic cell (7/8 cells), F1 still loses (**F1 `+55.7`** vs **F2 `+75.7`**, **B1 `+73.9`**, **B3 `+75.8`**, **Oracle `+79.7`**). Plug-in 90% coverage: F1 `5/8`, F2 `6/8`, B1 `7/8`, B2 `3/8`, B3 `6/8`.
  - **All 3-seed:** F1 beats best baseline in `1/8` cells, F2 in `2/8`; summed LL: **F1 `+71.0`**, **F2 `+77.8`**, **B1 `+72.5`**, **B2 `+62.7`**, **B3 `+78.5`**, **Oracle `+79.4`** (pooled constant B3 is `0.96` log-likelihood units below the oracle before rounding the totals). Plug-in 90% coverage: F1 `6/8`, F2 `8/8`, B3 `8/8`.
  - Item SE misses seed noise in both directions blindly at `1e21`/`1e22`: `hellaswag/acc_norm` `0.18x to 0.25x` (same-codebase) vs `arc_easy/gold_lpc` `1.83x to 3.49x`.
- **11-rung Delphi (`3e18`..`1e22`) crossed random effects and paired vs unpaired FPR (nominal 5%; note 11 one-df same-codebase pairs have wide CIs, e.g., `8/11` 95% CI `0.39` to `0.94`; pooled-MS share avoids 1-df $\chi^2_1$ median downward bias):**

| Task / metric (11 rungs, 3e18..1e22) | Pooled-MS share (med. 1-df) | Same-code Unpaired FPR (11p) | Same-code Paired FPR (11p) | 3-seed Unpaired FPR (33p) | 3-seed Paired FPR (33p) |
|---|---:|---:|---:|---:|---:|
| `gsm8k/bpb` | 0.990 (0.981) | 0.27 (3/11) | **0.73 (8/11)** | 0.45 (15/33) | **0.88 (29/33)** |
| `hellaswag/gold_lpc` | 0.938 (0.814) | 0.00 (0/11) | **0.64 (7/11)** | 0.00 (0/33) | **0.67 (22/33)** |
| `arc_easy/gold_lpc` | 0.972 (0.654) | 0.18 (2/11) | **0.45 (5/11)** | 0.36 (12/33) | **0.67 (22/33)** |
| `arc_easy/acc_norm` | 0.196 (0.000) | 0.00 (0/11) | 0.18 (2/11) | 0.00 (0/33) | 0.24 (8/33) |
| `hellaswag/acc_norm` | 0.000 (0.000) | 0.00 (0/11) | 0.00 (0/11) | 0.00 (0/33) | 0.03 (1/33) |

- **9-rung (`3e18`..`6e20`) MMLU 0-shot same-codebase random effects:** `mmlu0/choice_logprob` median task seed share **0.971** (median SD / item SE **3.74x**); `mmlu0/acc` median task seed share **0.426** (median SD / item SE **1.25x**).

## Part 6: Raw `allenai/paloma` Decomposition & 12-Seed Post-Training Generative Variance (committed `5183584`, GPU complete)

Scripts: `analyze_part6b_cpu_hinted.py`, `analyze_part6.py`. Outputs: `results/part6b_cpu_hinted_3way.json`, `results/part6_paloma_and_sft.json`. Raw per-item archives public at `dbuddha/marin-seed-noise-evals` (`part6a_paloma16` 45 files, `part6b_sft_gen` 12 files).

### Part 6A: Raw `allenai/paloma` on 30 Calvin repeats + 15 Delphi checkpoints (`3e18..1e22`)

- **Protocol deviation & Pilot Gate 6A fidelity audit (restricted to 4 verified long-document subsets):** Because Part 6A ran with `--no-reset-doc-attn`, 9 of 14 multi-document Paloma subsets fail Pilot Gate 6A's `<= 0.01` W&B threshold (`twitterAAE_HELM_fixed +1.23`, `gab +0.33`, `c4_en +0.066`, `subreddits +0.063`, and `delphi-1e22` `seed42-seed62746` diff is 4.8x inflated on multi-doc subsets, `r = 0.239` vs W&B; `calvin-llama_200m_6b` also shows cross-EOS bleed on `rep03`/`rep08`). All multi-document macro numbers are therefore discarded as scorer-contaminated. Only the **4 long-document subsets** pass BOTH level and `seed42 - seed62746` diff fidelity against Marin W&B (`1e22` level diffs: `m2d2_s2orc_unsplit +0.0002`, `m2d2_wikipedia_unsplit +0.0003`, `ptb +0.0007`, `wikitext_103 -0.0098` stable offset; `seed42 - seed62746` diff errors `<= 0.0015`), so Part 6A claims are restricted strictly to those 4 verified subsets.
- **Paired window-SE trap on the 4 verified long-document Paloma subsets (AR(1)-corrected 1,024-token windows, 45 correlated pairs/swarm):** Unpaired FPR is **2.2%** (`llama_160m_1p2b`, `long4_SD = 0.00856`), **0.0%** (`llama_200m_6b`, `long4_SD = 0.00325`), and **0.0%** (`qwen3_360m_1p6b`, `data_seed`-only, `long4_SD = 0.00402`), while paired window-SE FPR jumps to **84.4%**, **60.0%**, and **66.7%** (AR(1)-corrected `ptb` seed share `0.966–0.985`, `wikitext_103` `0.898–0.978`).
- **Token-class split on `ptb` and `wikitext_103` (negative-result finding on the artifact hypothesis):** Classifying all pure punctuation, markup, and whitespace tokens (`^[\s\W_]+$` plus `<unk>`/`N`/`@-@`; `18%–19%` of tokens, broader than `<unk>` alone) vs alphanumeric words refutes a simple "artifact-only variance" story: although punctuation/markup/whitespace SD is `4.5x–8.7x` larger on `ptb` (`1.7x–4.6x` on `wikitext_103`), the two token classes are strongly **anti-correlated across seeds** (`r = -0.53` to `-0.74` on `ptb`; `-0.36` to `-0.87` on `wikitext_103`, covariance terms `-0.32` to `-6.50` of subset variance). Consequently, **removing punctuation/markup tokens does NOT reduce variance**: on `wikitext_103`, alphanumeric-only SD is *higher* than all-token SD in all 3 swarms (`0.0171` vs `0.0129` on `160m`, `0.0185` vs `0.0140` on `200m_6b`, `0.0136` vs `0.0059` on `qwen3`), and on `ptb` it is higher on `200m_6b` (`0.0242` vs `0.0143`).

### Part 6B: Four-way generative variance decomposition (`$0` CPU hinted GSM8K + 12-seed `Qwen2.5-1.5B` SFT)

- **6B-CPU (`tatsu-lab/hinted-scaling-laws`, 256 GSM8K x 34 Delphi checkpoints on 12 rungs (corrected December 9 from 33); 64 unhinted and 32 hinted rollouts; the data is a GitHub repo, not a Hugging Face dataset):** Unhinted Delphi GSM8K sits at floor (`1.8%` at `6e20`, `2.1%` at `1e21`, `7.4%` at `1e22`, `sd_s = 0.0000`). On non-floor `logit_mix@0.7` / `mask@0.5` (3-seed pooled), raising `K = 1 -> 8` halves fixed-checkpoint paired MDE80 (`marin#12657`: `9.3 -> 4.4 pp` / `8.7 -> 4.8 pp`), while 3-seed recipe 1v1 MDE80 moves from `14.3 -> 11.7 pp` (`k=8` rollout share `7.0%`) / `23.6 -> 22.5 pp` (`1.5%`). On clean same-codebase `42 vs 62746` pairs (removing Feb/Sept drift), `logit_mix@0.7` `sd_s` halves (`0.0275 -> 0.0140`), so `K = 1 -> 8` cuts 1v1 recipe MDE80 from `10.6 -> 6.7 pp`, while `mask@0.5` remains seed-dominated (`sd_s = 0.0410`, `18.2 -> 16.7 pp`).
- **6B-GPU (`12` independent full SFT seeds of `Qwen/Qwen2.5-1.5B` on GSM8K + MATH; FP32 master weights + BF16 autocast, saved as BF16; `dropout=0`, so seed varies data order + non-det kernels; vLLM sampler `seed=42` fixed across checkpoints, inducing ~`11%` same-index rollout covariance that shifts `avg@16` SD by ~`+2%`; `11 df`, `66` pairs):**
  - **GSM8K (`1,319` items):** greedy (`T=0`) `57.94% +- 1.02%` (vLLM shuffled-batch A/A flips `0–2 / 1,319`, serving SD `0.00035`) vs **`avg@16` (`T=0.6`) `55.16% +- 0.46%`** (**2.19x lower across-seed SD**, seed-bootstrap 95% CI `[1.72, 4.46]`, **4.8x variance reduction**; trade-off `-2.78 pp` mean); 66-pair FPR: greedy `0.00 -> 0.09`, `avg@16` `0.00 -> 0.15`.
  - **MATH-500 (`500` items):** greedy `26.17% +- 1.47%` (vLLM shuffled-batch A/A flips `1–7 / 500`, `0.75%` item flip rate, serving SD `0.00108`, replicating `marin#10740`) vs **`avg@16` `24.74% +- 0.53%`** (**2.79x lower across-seed SD**, CI `[1.67, 4.81]`, **7.8x variance reduction**; trade-off `-1.42 pp` mean); 66-pair FPR: greedy `0.00 -> 0.08`, `avg@16` `0.00 -> 0.11`.
  - **Mechanism:** 2-way ANOVA on greedy shows `sd_si / sqrt(N) = 0.0091` (GSM8K) / `0.0133` (MATH-500), matching a single noisy binary rollout (`K=1` stochastic SD `0.0095` / `0.0139`); `avg@16` smooths per-item argmax bifurcations down to `sd_si / sqrt(N) = 0.0026`, leaving `sd_seed_global = 0.0030`.

## Part 7: Controlled Multi-GPU Pretraining (`202` H100 runs + `167` public BF16 checkpoints + `162` true 51-task OBE Easy BPB evals)

Committed protocol: `5183584` (Part 7B amended in `53db5d7` before run 1 of Part 7B started, after inspecting early Part 7C `slot9010` means). Script: `analyze_part7.py` (uses Calvin's exact 51-task OBE Easy grouping: 4 micro-averaged MMLU groups + 47 non-MMLU tasks). Output: `results/part7_controlled_pretrain.json`. Zero runs triggered the pre-registered `> 0.15` divergence exclusion (`0 / 202`). All 202 JSONs at `dbuddha/marin-seed-noise-evals/part7_pretrain/`; 167 BF16 `.safetensors` checkpoints at `dbuddha/marin-seed-noise-part7-ckpts`. Note: PyTorch dense Llama + AdamW on H100 (different framework/optimizer from Marin's JAX `grug` MoE + `MuonH`); report as controlled mechanistic evidence, not drop-in Belay thresholds. VRF is defined as `(Var(B) + Var(V)) / Var(V - B)` (differs slightly from `1/(1-r)` when `Var(B) != Var(V)`). Slot coupling (`122/128` slots) is verified from `train_part7.py` code (`batch_token_hash` fingerprints 16 tokens on steps `1..5` and final). CountSketch JL weight distances are omitted due to a period-8192 hash cancellation bug in `train_part7.py`.

### Part 7A: 5-Component Causal Decomposition (`72` `d512` runs on 100% FineWeb-Edu, deterministic 100-step SHA-256 verified)

- **Deviation.** The deterministic pilot checked 100 steps rather than the planned 200 (`pod/run_pilots_6a_7a.sh`). Only 9 of 36 grid cells have OBE Easy scores (`ledger/runs_part7.csv`). The planned OBE grid bootstrap was unavailable. The 27% to 98% interval for Paloma-16 is a post hoc parametric simulation (`claim_checks.py`).
- **Initialization by data-order interaction (`36/36` crossed `6 x 6` `(init, data)` deterministic grid):**
  - Interaction accounts for 57.0% on Paloma-16, 49.0% in-domain and about 66% at the median across 16 subsets. It is the largest component for 14 of 16 subsets. Data order is larger on RedPajama and Dolma programming (post hoc check of `ledger/runs_part7.csv`).
  - **Paloma-16 (`mean = 4.90245`, `total SD = 0.01035`):** `init` main effect = `6.5%` (`F = 1.68, p = 0.176`), `data` main effect = `36.5%` (`F = 4.84, p = 0.0031`), `init x data` = `57.0%`. Note `MS_data / MS_init = 2.88` (`F(5,5) p = 0.14`) and on in-domain Paloma (`mean = 4.37152`, `SD = 0.00880`) the point estimates reverse (`init 31.0%`, `data 20.0%`, `inter 49.0%`; pooled 16-subset medians `14% / 19% / 66%`), so `init` vs `data` dominance is not separated; the interaction has the largest point estimate on the aggregate scores.
- **Deterministic Mathematical No-Op Null A/B (`12` fresh pairs `s50..s61`, fused QKV vs split Q,K,V; bit-identical step-0 weights and data):** `mean_diff = -0.00075`, `diff_SD = 0.01161`, **`r = +0.435`** (Fisher-z CI `[-0.18, +0.81]`, `VRF = 1.76x`). If the main effects persist while the interaction varies independently, the grid predicts `r = share_init + share_data = 0.430`. The interval also includes zero. On this high-variance FWE-only `d512` setting, `7/12` (`58.3%`) cross `+-0.005` two-sided (`4/12` one-sided false wins); the `1.3%` two-sided rate for Belay assumes centered normal differences with SD `0.00202` after excluding five trials. All 387 trials give `0.00387`. Neither estimate measures a null rate. On true 51-task OBE Easy (`n=12`), `r = +0.322, VRF = 1.47x [0.69, 3.64]`.
- **Standard Non-Deterministic BF16 Single-GPU Hardware Noise (`12` runs across 6 diagonal cells, `6 df`; also toggles `AdamW(fused=True)` vs `fused=False`, mean shift vs det anchor `+0.00155`, `p > 0.5`):** `pooled_hw_SD = 0.00879` (6-df chi-square 95% CI `[0.00567, 0.01936]`, `55%–187%` of total SD; adding the deterministic diagonal run as a 3rd replicate gives `0.00741` with `12 df`, right on top of the `init x data` interaction SD `0.00782`). The similar SDs do not establish that numerical perturbations independently redraw the interaction.

### Part 7B50: Common Random Numbers & Slot-Replacement Coupling (`90` `d512` runs on realistic `50/50` FWE+DCLM vs subtle `45/55`, fresh seeds `100..119`, all `90/90` scored on Paloma-16 & exact 51-task OBE Easy BPB)

| Variant vs `50/50` Baseline | `n` pairs | Paloma-16 diff (SD) | Paloma-16 `r` (Fz CI) / VRF [boot CI] | True 51-task OBE Easy diff (SD) | True 51-task OBE `r` (Fz CI) / VRF [boot CI] |
|---|---:|---:|---:|---:|---:|
| **Slot-Coupled `45/55`** (`122/128` slots identical) | 20 | `-0.00450` (`0.01207`) | **`+0.514`** `[0.09, 0.78]` / **`2.03x`** `[1.08, 4.32]` | `-0.00594` (`0.01321`) | **`+0.666`** `[0.32, 0.86]` / **`2.94x`** `[1.59, 5.54]` |
| **Slot-Coupled `45/55` (`s100..109` / `s110..119`)** | 10 / 10 | `-0.00671` / `-0.00229` | `+0.764` (`4.13x`) / `+0.114` (`1.12x`) | `-0.00835` / `-0.00353` | `+0.831` (`5.21x`) / `+0.208` (`1.25x`) |
| **Naive Uncoupled `45/55` (`s100..109`, shared init)** | 10 | `-0.00746` (`0.01508`) | `+0.435` `[-0.27, 0.84]` / `1.75x` `[0.68, 5.00]` | `-0.00463` (`0.01816`) | `+0.397` `[-0.31, 0.82]` / `1.65x` `[0.80, 7.83]` |
| **AdamW `beta2 = 0.99` vs `0.95`** | 20 | `-0.03659` (`0.01156`) | `+0.475` `[0.04, 0.76]` / `1.90x` `[0.95, 3.49]` | `-0.04434` (`0.01257`) | `+0.589` `[0.20, 0.82]` / `2.37x` `[0.99, 5.92]` |
| **QK-Norm (`strict=False` bit-identical init)** | 20 | `-0.04711` (`0.01298`) | `+0.189` `[-0.28, 0.58]` / `1.23x` `[0.72, 2.74]` | `-0.03996` (`0.01375`) | `+0.446` `[0.00, 0.74]` / `1.70x` `[0.99, 3.16]` |

- **Slot coupling against shared initialization.** The correlations of +0.514 for 20 slot pairs and +0.435 for ten naive pairs reuse ten baseline runs. The earlier independent Fisher comparison (p = 0.82) is inappropriate. On matched `s100..109`, Pitman-Morgan `Var(naive) / Var(slot)` is `2.44x` (`p = 0.205`) on Paloma-16, `1.19x` (`p = 0.798`) on in-domain Paloma, and `2.16x` (`p = 0.254`) on true 51-task OBE Easy (with large split-half volatility across `s100..109` vs `s110..119`). Thus CRN as a whole (`r ~ 0.5–0.67`, `~2x–3x` VRF) works over fully unpaired seeds, while proving extra gain of slot coupling over shared init alone remains underpowered at `n = 10`.
- **Prospective stopping demo (calibrated strictly from Part 7A `sigma = 0.01035`, `k_max = 3`):** Clear variants (`qknorm`, `beta2=0.99`) stop in `1.00–1.05` seed pairs (`0%` sign error under CRN gate); subtle `slot4555` (`-0.0045` diff) spends `2.57` pairs to reduce sign error from `35.0%` (`k=1`) to `24.7%`.

### Part 7C: Larger-Scale + Lower-LR Regime (`160m` preset, 183.5M parameters / 1.2B tokens / `lr_max=6e-4`, `40` runs, `n = 10` pairs; matches Calvin's token & batch budget `128 x 2048`)

- **Stronger CRN at the `160m` preset / 1.2B tokens / `lr=6e-4` setting on Paloma (note: model size, tokens, steps, and `40%` lower peak LR all change together, so do not attribute to model scale alone; `slot9010` also uses the large `0%->10%` DCLM shift):**
  - **Deterministic No-Op (`n=10`, only like-for-like arm vs 7A; Fisher-z vs 7A `r=0.435` gives `p = 0.032`):** Paloma-16 `mean_diff = +0.00146`, `diff_SD = 0.00501`, **`r = +0.913` (`VRF = 9.23x`, `1/(1-r) = 11.5x`, CI `[2.46, 37.16]`)**; in-domain Paloma **`r = +0.966`, `VRF = 28.43x` (`diff_SD = 0.00173`)**.
  - **Slot-Coupled `90/10` (`n=10`):** Paloma-16 **`r = +0.660` (`VRF = 2.85x`, CI `[1.11, 10.32]`)**; in-domain Paloma **`r = +0.919`, `VRF = 10.02x` (`diff_SD = 0.00334`)**.
  - **QK-Norm (`n=10`):** Paloma-16 `r = +0.644` (`VRF = 2.81x`, CI `[0.97, 8.62]`); in-domain Paloma `r = +0.585` (`VRF = 2.41x`).
- **True 51-task OBE Easy BPB (`27/40` checkpoints scored; `s200`, `s201` predated checkpoint hot-deploy; `s209`, `qknorm_s208` finished after Pod 0 terminated):** **`slot9010` (`n=7`) `r = +0.582, VRF = 2.37x` (CI `[1.09, 8.02]`)**; `noop` (`n=7`) `r = +0.481, VRF = 1.86x` (CI `[0.86, 5.34]`); `qknorm` (`n=6`) `r = -0.425, VRF = 0.70x` (CI `[0.55, 4.43]`).

## Belay v1 Registry Audit (`$0` CPU, 311 YAMLs on `marin_belay_v1_registry@898b3c02`)

Script: `audit_belay_registry.py`. Output: `results/belay_registry_audit.json` (refreshed December 20, 2026 against the December 7 registry tip `898b3c02`, 311 YAMLs; earlier December 1 snapshot `cbdb40d7` had 290 YAMLs and 23 adopted ideas vs 25 here, including newly adopted `X0250` and `X0281`).
- **Multi-seed `d512` CRN-paired delta SD** (Belay `delta` lists compare `variant[s] - baseline[s]` on matched seeds, so the SD of a difference is $\sqrt{2(1-\rho)}\sigma$ if both arms have SD $\sigma$ and correlation $\rho$): unfiltered across all `387` trials (`393 df`) pools to **`0.00387`** (median trial SD **`0.00120`**, p90 **`0.00342`**); trimming the 5 outlier trials with `SD >= 0.01` (`X0045`, `X0085`, `X0126` x2, `X0173`) gives **`0.00202`** (`382` trials, `388 df`). Unchanged from `cbdb40d7` because the 21 added YAMLs (`X0291` to `X0311`) are single-seed speedrun or `competitive-*` entries.
- **`d512 -> d768` win retention (26 multi-stage ideas; note multiple unmatched trials per idea):** per-idea **median** across trials retains **6 / 10 (`60.0%`)** of `<= -0.005` wins (`9/10` keep sign, attenuation `0.95x`); best-of-trials (`min()`, subject to winner's-curse selection) retains **12 / 19 (`63.2%`)** (`17/19` keep sign, `0.62x` attenuation).
- **Competitive 4-rung ladders (`d512 -> d1280`, `n = 19`):** **10 / 17 (`58.8%`)** of `<= -0.005` wins at `d512` retain `<= -0.005` at `d1280` (`13/17` keep negative sign, attenuation `0.41x`; adds `X0287` and `X0295`, both fading near `0` at `d1280`; earlier `cbdb40d7` snapshot was 10/15, `66.7%`).

## Part 9: Corpus perplexity versus downstream accuracy (protocol `a0dd74d`; CPU parts run Dec 5)

### Part 9.0: DataDecide (`ppl_vs_downstream.py`, `results/ppl_vs_downstream.json`; second pass Dec 5: no P0, wording fixes applied)

Inputs: `DataDecide-ppl-results` (11 corpora), the Part 2 extract, 24 recipes, 276 pairs. Seeds were mapped by exact match of per-recipe HellaSwag `acc_per_char` against `DataDecide-eval-results` (mean absolute difference 0 for all 9 size-seed cells). All 216 runs have perplexity at the decision steps.

| Decide at | Ten-task accuracy | Ten-task log-prob | Mean log-perplexity (11 corpora) | Accuracy minus perplexity, 95% CI (sign reversed from JSON) |
|---|---:|---:|---:|---|
| 300M, 1 seed (primary) | 0.822 | 0.844 | **0.370** | +0.453 [+0.208, +0.657] |
| 300M, 3 seeds | 0.848 | 0.841 | 0.366 | +0.482 [+0.231, +0.693] |
| 150M, 1 seed | 0.797 | 0.792 | 0.372 | +0.425 [+0.153, +0.640] |
| 150M, 3 seeds | 0.808 | 0.801 | 0.370 | +0.438 [+0.165, +0.657] |

- Single corpora at 300M with one seed: 0.239 (C4) to 0.500 (Dolma Books); every corpus is at or below chance.
- Same scale (1B, three-seed means): the perplexity ranking agrees with the accuracy ranking on 0.351 of pairs (recipe-bootstrap CI 0.208 to 0.509; Kendall tau -0.30, p = 0.044 assuming independent recipes; single corpora 0.246 to 0.500). This is weakly negative, more pairs reversed than agreed, and uses the same 24 recipes, so it is not independent of the decision result. The ten-task log-prob ranking agrees on 0.899.
- At 1B the C4 recipe has the lowest perplexity on C4 itself (13.9, against 26.1 for DCLM top 3% by the FineWeb classifier). Across the 11 corpora the C4 recipe has the highest geometric mean perplexity (25.6). The eight recipes containing Dolma occupy the eight lowest spots. Spearman of 1B accuracy with mean log-perplexity across recipes is +0.42 (p = 0.04, nominal). Kendall above uses negative log-perplexity so a better score ranks higher.
- Noise: perplexity is far less noisy than accuracy (SNR at 150M: mean log-perplexity 20.9, corpora 9.3 to 37.4; ten-task accuracy 3.2, log-prob 2.9). High SNR measures something reliably, but here it is not downstream accuracy.
- Seed coupling at 300M (within-recipe deviations, 48 df): no detectable coupling, r = +0.20 [-0.08, +0.45] between lower perplexity and higher accuracy; r = +0.01 with ten-task log-prob. The link from the perplexity file to these runs rests on shared seed labels, which the data cannot confirm; relabelling seeds gives r from -0.26 to +0.18 (recheck, not preregistered).
- The gap varies with the recipes (post hoc). On the 15 recipes without Dolma or C4 (DCLM, Falcon, FineWeb) the two rules are close at 300M with one seed (perplexity 0.629, accuracy 0.667). Within the eight Dolma recipes they score 0.321 and 0.917. Averaging the five non-Dolma corpora gives 0.367 and the Pile alone 0.384. Dropping each corpus in turn gives 0.359 to 0.379. These comparisons do not isolate an effect of filtering or domain coverage.
- `datadecide_accuracy_check.py` checks all four accuracy-minus-perplexity contrasts and their bootstrap intervals against the original JSON, which uses the opposite sign. `results/datadecide_accuracy_check.json` also records the 1B rank tests and interval, all five other global seed permutations, the two recipe subsets and the corpus checks. I replaced an untraceable range for alternative weights with the leave-one-corpus-out check.
- Prior work: the DataDecide paper does not test corpus perplexity as a decision rule; Lourie et al. (2025, Section 3) show qualitatively that the validation corpus can reverse rankings. This part measures that question as decision accuracy; it is not a new phenomenon.

### Part 9.1: Delphi seed coupling (`delphi_ppl_coupling.py`, `results/delphi_ppl_coupling.json`, exploratory)

Same-code seeds 42 and 62746 at 11 budgets (9 for MMLU, which is missing at 1e21 and 1e22). Spearman of the seed difference in loss (sign flipped, so positive means lower loss goes with a higher score) against the seed difference in accuracy or normalized gold-choice log-prob (`choice_logprob`). The preregistered family is Paloma-16 against ARC-Easy, HellaSwag and MMLU (6 tests): smallest p = 0.19. Deviation: the script also ran Paloma-14, Uncheatable and HellaSwag `acc_norm` (21 tests in all); one has p = 0.011 (Paloma-14 vs MMLU, n = 9), which does not pass Bonferroni (0.0024). No detectable coupling; with 9 to 11 pairs only |rho| above about 0.6 could reach p < 0.05.

### Part 9.2: MARINER swarms (GPU)

- Pilot 1 (`kbqrw4z406tqs2`, 10:54 to 11:14 UTC, about $1.46): the spec check passed (81 leaf tasks, all log-likelihood requests). Running 3 vLLM engines per GPU at 0.25 memory each failed: one engine did not start, and the finished checkpoint had most instances fail (for example 96 of about 10,000 HellaSwag items scored). No accuracy from this pod is used. I stopped it.
- Pilot 2 (`bnryzb7swbccbf`, 11:14 to 11:45 UTC, about $2.25): one engine per GPU at 0.85 memory. It scored Llama 200M/6B `proportional_repeat_00` with all 68,830 instances and no errors, in 1,478 s. This run is the full official reference for the Llama family. At this speed the queue would cost about $1,900, so Amendment 9.4 switched to the batched scorer `pod/p9/p9_fast.py`.
- Pilot 3 (`b155axz99bxcxt`, about $1.93) produced no output and was stopped. Pilot 3b (`8zlbzpz4kbgwuz`, about $2.85) timed the fast scorer: Qwen3 360M took 139 s of model time for 84M tokens on one H100. Its reference runs failed on a CLI syntax error.
- Gate pods (Amendments 9.5 and 9.6). `d5eh9tm37hxvv1` (2 H100s, about $3.80) and `rujvzsy6j1yxw2` (1 H100, about $1.17); outputs in `dbuddha/marin-p9-work` under `outputs/gate*`. Scripts: `p9_fidelity.py`, `p9_bpb_gate.py`.

| Family | Matched | G1 tokens | G2 agree | G3 macro | Min sign p | Max BPB diff | Result |
|---|---|---|---|---|---|---|---|
| Delphi `3e18-default` (limit 100, RC+BPB51) | 18,100 | identical | 99.40% | +0.46 pt | 0.012 | 0.0032 | pass |
| Part 7 `p7a_grid_i4_d3` (limit 100) | 8,100 | identical | 99.35% | -0.16 pt | 0.375 | 0.0011 | pass |
| Qwen3 `proportional_repeat_00` (limit 100; reference `max_model_len` 4096) | 8,100 | identical | 99.59% | +0.47 pt | 0.375 | 0.0001 | pass |
| Llama 200M/6B `proportional_repeat_00` (full, against pilot 2) | 68,830 | identical | 98.42% | -0.04 pt | 1e-10 (LAMBADA) | none | fail, see 9.6 |

  - Part 7 conversion gate, BPB against the Part 7 OBE Easy files: `p7a_grid_i4_d3` differs by at most 0.0012 and `p7c_160m_base_s202` by at most 0.0002 (pass).
  - Llama 160M BPB gate against `mariner-data`: `run_00130` and `run_00211` differ by at most 0.0017 (pass).
  - Mean signed `sum_logits` difference (fast minus official) is between -0.0013 and +0.0034 nats in all four families.
  - The Llama failure has two parts. One is LAMBADA's greedy tie rule, now fixed. The other is near-tie flips on large tasks, such as Winogrande: 317 up and 275 down, p = 0.09.
  - Amendment 9.6 adds an official-versus-official agreement check on pod `2stl125bdlyniy`.
- Llama A/A check, Amendment 9.6 (pod `2stl125bdlyniy`, about $4.39):
  - Two official runs (chunk sizes 2048 and 512) agree on 100% of 68,830 instances.
  - The tie-fixed fast scorer agrees with each official run on 98.505%, with a macro difference of +0.01 points. That is below the 99.5% bar, so Llama fails, and Amendment 9.7 moves it to the official harness.
  - On the `limit=100` sample used by the other gates, Llama agreement is 99.04%. This is for disclosure only.
- Main pods:
  - Delphi and Part 7: `ghanv0q5y2y0av`, fast scorer, 4 H100s from 13:39 UTC.
  - Qwen3: fast scorer, 4 H100s. `gfzcyysy6ndx2i` (13:40 to 14:30 UTC) lost 121 fetches to Hugging Face rate limits and was stopped; `qb0i5t47n1cuwn` resumed at 14:31 and finished all 290 checkpoints at about 17:19 UTC. Full pod log: `pod/p9/pods_log.txt`.
  - Llama: official harness on 1-H100 pods sharing a claim queue (Amendment 9.7). After failed multi-GPU and two-process attempts (pod log in the protocol record), 7 pods ran: `rk9uswsuyzg14m`, `3y3put30w4tj6z`, `yhzgqlq6crkw7y`, `lpxuk65wofaghj` from 15:16 UTC, `m4e5kgqzrmqyvx` from 17:20 UTC, `y7nc15kgz8j8n2` and `shdyivz3zxn3df` from 19:33 UTC, all stopped at 00:00 UTC (Amendment 9.9).
- Part 9 GPU spend (rate x uptime from the pod log, second allocation): about $432 for about 98 H100-hours, under the $500 hard stop. All Part 9 pods confirmed gone (`pod: null`) at 00:02 UTC Dec 6.
- Completeness: every output used has all 68,830 instances (`p9_swarm.py` and `p9_family.py` drop any other; none dropped). Scorers: Llama official only; Qwen3, Delphi and Part 7 batched scorer only (asserted per swarm).

### Part 9.2 results (`p9_swarm.py` -> `results/p9_swarm.json`; sensitivity `results/p9_swarm_single_se.json`)

Task filter (preregistered): 20 of 25 units kept (mean over the ten Llama 200M/6B repeats at least 3 SE of the ten-repeat mean above chance). Dropped: Natural Questions, MedMCQA, MMLU humanities, MMLU STEM, basic-skills arithmetic. Sensitivity with the single-run SE also drops ARC-Challenge and DROP (18 units). Note (added December 24): the 10 repeats score the same test items, so item-sampling error does not shrink with repeats, and the preregistered SE (item SE / sqrt(10)) is too small by about sqrt(10). The single-run SE is the right test of "above chance on these items"; A holds under it (below).

Source notes (added December 24): `results/p9_units.json` was built by a wrapper around `p9_extract.py` that is not committed (it adds the `source` field); the raw outputs are in the private `dbuddha/marin-p9-work`. An independent rebuild from the public compact files matched all 609 entries. `p9_extract.py` strips a `_ref` suffix, so a key would be overwritten if both `X` and `X_ref` existed; no key repeats in these 609 entries.

Deviation (found December 24): protocol 9.2 names "Uncheatable macro BPB", but `p9_swarm.py` reads `mariner-data`'s `bpb__uncheatable`, which weights the 7 corpora by byte share (`aggregate_weight`). It differs from the unweighted mean of the 7 by up to 0.0047 BPB (Llama 160M), 0.0045 (Llama 200M/6B) and 0.0057 (Qwen3). With the unweighted mean (post hoc, `p9_unc_macro_check.py` -> `results/p9_unc_macro_check.json`): A decision accuracy 0.579 (against 0.571), contrast -0.135 [-0.229, -0.039]; B on the 48-mixture prefix 0.662 for Llama 200M/6B and 0.746 for Qwen3; Qwen3 C Spearman +0.03 (p = 0.85). No conclusion changes. "Uncheatable" in Parts 9.2 and 9C-L means the byte-weighted aggregate.

OBE Easy overlap (found December 24): `bpb__obe_easy` is the mean of 51 task BPBs, and 25 of them are the BPB versions of the 25 accuracy units (20 of which form the target macro); the other 26 are math and code. So the OBE Easy results in A to D below measure partly the same questions as the accuracy target. In A it is a 160M gold-answer BPB on the items of the 200M/6B target. Uncheatable shares no tasks with the target.

- A, decision across sizes (primary; Llama 160M/1.2B decides, Llama 200M/6B accuracy macro is the truth; official harness both sizes). Cut at 00:00 UTC Dec 6 (Amendment 9.9): the longest complete prefix of the fixed rng-221 order is **48 mixtures (1,128 pairs)**; the next mixture (`run_00181`) lacked its 160M output, and 3 more mixtures were scored beyond the prefix and are not used.

| Decide at 160M by | Decision accuracy | Minus accuracy macro, 95% bootstrap CI (2,000 mixture resamples, duplicate pairs dropped) |
|---|---:|---|
| Uncheatable BPB (`mariner-data` byte-weighted aggregate of 7) | 0.571 | -0.143 [-0.242, -0.040] |
| OBE Easy BPB (`mariner-data`) | 0.574 | -0.139 [-0.224, -0.057] |
| Accuracy macro (20 units) | 0.714 | |
| Highest-SNR single unit (CoQA) | 0.650 | |
| Single Uncheatable corpora | 0.444 (GitHub C++) to 0.702 (Wikipedia) | |

  - Sensitivity, single-run-SE filter (18 units): Uncheatable minus accuracy -0.165 [-0.268, -0.061]; OBE Easy -0.152 [-0.236, -0.071].
  - Interim values at 14, 28, 35 and 40 mixtures were -0.27, -0.19, -0.15 and -0.14 for Uncheatable; the gap narrowed as mixtures were added and stayed below zero.
  - Timing (disclosure, added December 24): the bootstrap change that drops duplicated-mixture pairs (protocol record of 20:50 UTC) was committed at 20:20 UTC (`8d7e5ad`), 15 minutes after the 14-mixture interim A was read (`568ce23`, 20:05 UTC). It widened that interim interval from [-0.473, -0.033] to [-0.524, -0.036], the conservative direction. The record's "no mixture comparison had been run" holds only as of 17:35 UTC.
- B, same scale on the same 48 mixtures: Uncheatable agrees with accuracy on 0.660 of pairs for Llama 200M/6B (Spearman 0.46), 0.692 for Llama 160M (exploratory: the protocol names 200M/6B only) and 0.737 for Qwen3 (Spearman 0.67). Llama 200M/6B over all 50 scored mixtures: 0.659, noise ceilings 0.871 (accuracy) and 0.976 (Uncheatable), with the observed gap treated as true, so optimistic. The ceilings use the 50-mixture set; the preregistered 48-mixture prefix has no ceiling.

- B, same scale (Qwen3, 238 mixtures, exploratory per the plan): Uncheatable agrees with the accuracy macro on 0.702 of 28,203 pairs (Spearman 0.572); OBE Easy BPB 0.733. Approximate noise ceilings from the ten repeats (observed gap treated as true, so optimistic): accuracy 0.894, Uncheatable 0.986, OBE Easy 0.972; treating gaps as noisy gives about 0.86 and 0.98 (no committed script produces these two).
- C, deletions (Qwen3 only; the Llama deletion test was dropped for cost, Amendment 9.7, and run later as Part 9C-L): 39 deletions against an 11-run reference (10 repeats and `baseline_proportional`). Uncheatable Spearman +0.04 (p = 0.82); OBE Easy BPB +0.31 (p = 0.057; not preregistered, since protocol C names only Uncheatable). Only 4 deletions moved accuracy by more than twice the SD of a difference from the 11-run mean (15 moved Uncheatable, 9 moved OBE Easy), so the test has little power. Of deletions big on both scores, 1 of 1 agreed in sign for Uncheatable (planned) and 2 of 2 for OBE Easy (exploratory). Split post hoc by task group (`p9cl_pooled_posthoc.py`), the OBE Easy Spearman is +0.29 (p = 0.075) on the 25 tasks matching candidate accuracy units and +0.05 (p = 0.74) on the 26 math and code tasks.
- D, seed coupling within the ten repeats (Pearson, Fisher 95% CI, higher-is-better signs): Llama 160M Uncheatable +0.29 [-0.42, 0.78], OBE +0.00 [-0.63, 0.63]; Llama 200M/6B -0.13 [-0.70, 0.55], +0.25 [-0.45, 0.76]; Qwen3 +0.11 [-0.56, 0.69], +0.51 [-0.18, 0.86]. All intervals include zero. The OBE values, including Qwen3's +0.51, carry the task overlap above.
- E, noise (seed SD, SNR = SD over mixtures / seed SD): accuracy macro 0.0025 (SNR 2.6) Llama 160M, 0.0033 (2.2) Llama 200M/6B, 0.0025 (2.9) Qwen3; Uncheatable 0.0011 (15.2), 0.0012 (12.9), 0.0009 (25.5); OBE Easy BPB 0.0054 (7.7), 0.0035 (7.8), 0.0038 (13.2). The Llama SNRs use the 49 and 50 mixtures scored by the cut.
  - Seed structure (disclosure, added December 24, from `mariner-data`): the Llama repeats vary `trainer_seed` (10000 to 10009) with `data_seed` unset, while all 238 Llama mixtures use `trainer_seed` 0 and vary `data_seed`. So the Llama seed SD includes initialization variance that the mixtures do not have, and the Llama SNRs and noise ceilings compare different kinds of noise. Qwen3 is consistent: its repeats and mixtures both vary `data_seed` with `trainer_seed` 0.

### Part 9.3 family results (`p9_family.py` -> `results/p9_family.json`, exploratory)

- Delphi (33 checkpoints, batched scorer). Seed 0 is from an earlier launch at 8 of 11 budgets (a code difference is recorded only at 1e21), so the estimator reported first is the pair 42 vs 62746, run together (11 budgets), with permutation p-values. It was chosen after the pooled three-seed result was seen (committed at 18:23 UTC, `5af424e`; the switch is a review fix in `8d7e5ad`, 20:20 UTC, protocol record of 20:50 UTC), while protocol 9.3 runs C to E within each family, which for Delphi is the pooled estimate. Pair results: Paloma-16 Spearman +0.31 (p = 0.35), Paloma-14 +0.38 (p = 0.25), Uncheatable +0.76 (p = 0.008, 9 of 11 signs agree), 51-task BPB +0.04 (p = 0.93). The Uncheatable result is one lead among many Part 9 tests and does not survive a correction over the whole family. Pooled over all three seeds (22 df, includes the drift): r from -0.09 to +0.24, all intervals across zero. Accuracy seed SD is 0.001 to 0.005 at every budget.
- Part 7 (all 167 BF16 checkpoints, batched scorer). These models are weak: accuracy macro 0.329 against 0.257 at chance; 16 of 20 units are 3 SE above chance (ARC-Challenge, basic-skills coding and string operations, and DROP are not). That SE divides by sqrt(167), but the checkpoints share test items; with the single-run SE 12 of 20 pass (Jeopardy, MMLU other, MMLU social sciences and Winogrande also fail; recheck, no committed script). Within arms, lower loss goes with higher accuracy: Paloma-16 r = +0.44 [0.31, 0.56] (154 df), 51-task OBE Easy BPB +0.48 [0.34, 0.59] (149 df; 25 of the 51 tasks are BPB versions of the accuracy units), and the mean of the 3 BPB tasks scored with accuracy +0.41 [0.27, 0.53] (154 df; a cluster bootstrap over seed clusters in the recheck gave [0.30, 0.58] for Paloma-16). Common random numbers help accuracy much less than loss: variance ratio for the accuracy difference 1.33 (slot4555, 20 pairs), 1.53 (beta2), 0.98 (qknorm), 0.91 (7A no-op, 12 pairs), 2.22 (7C no-op, 8 pairs); for Paloma-16 2.03, 1.90, 1.23, 1.76 and 7.46.
- Recheck: a second pass (Dec 5, 20:40 UTC) found two P0 wording errors (the pooled Delphi estimator and a general "positive at one size" claim) and several P1 items; all were fixed before the final numbers (protocol record of 20:50 UTC). The second Part 9 audit was done on December 24 (it also covers Part 9C-L): 12 findings, no wrong numbers; the labels and disclosures it asked for are added in Parts 9.0 to 9.3 and 9C-L.

## Limits

- DataDecide and Delphi provide 3 seeds per configuration (2 df per rung; 1 df for same-codebase `42 vs 62746`); Marin Part 4 provides 10 repeats per swarm (9 df); Part 6B provides 12 SFT seeds (11 df); Part 7 provides 6x6 grid + 10 to 20 pairs per arm.
- Delphi and Llama swarm repeats leave `data_seed` unset (confounding init + data order), while the Llama mixtures fix `trainer_seed` 0 and vary `data_seed` (Part 9.2 E). Qwen3 repeats vary `data_seed` only, and Part 7A isolates init, data order, and chaotic interaction.
- Parts 1 to 5 and 7 cover pretraining log-likelihood/BPB and hinted GSM8K; Part 6B adds generative SFT math (not full RLVR loops).
- Exploratory checks (DataDecide crossed random effects, DataDecide paired FPR, stopping MDP, noise-vs-transfer split, task weighting, and Belay noise table) are labeled separately from committed Parts 1 to 7.

## Part 10: hinted GSM8K on the Qwen3 swarm (pilot)

All 60 cells ran (10 repeats and 20 mixtures at two hint levels, 256 problems, 16 rollouts). Spend about $40. `analyze_p10.py`, `results/p10_hinted_pilot.json`.

| Hint level | Mean, mixtures | SD, mixtures | SD, repeats | Ratio (95% bootstrap) | Pass |
|---|---|---|---|---|---|
| 0.5 | 47.8% | 6.1 points | 4.7 points | 1.30 (0.86 to 2.53) | no |
| 0.7 | 76.2% | 4.5 points | 2.1 points | 2.13 (1.20 to 4.90) | yes |

The pilot passes its rule at 0.7, narrowly. The interval of the ratio reaches well below 2 (F interval 1.11 to 3.62), the median-absolute-deviation version is 1.93, and only one of two levels passes. The pass rests on two mixtures: without `run_00101` or `run_00196` the ratio is 1.86 or 1.89, and without both it is 1.49. The repeat mean (80.9%) is above 18 of the 20 mixtures. Split-half item reliability is 0.86 at 0.5 and 0.90 at 0.7. Up to 35% of generations (level 0.5) and 9% (level 0.7) hit the length limit.

Limits. The teacher is Tulu 3 8B, not the paper's, and our mixing gives 80.6% for the 3e18 Delphi model at level 1.0 against 29% in the released data, so scores do not compare with the paper. Accuracy this high at 360M means the teacher does much of the work. The repeats change only the data seed. One task.

## Part 12: is the hinted score given by math BPB?

`hinted_vs_math.py`, `results/p10_hinted_vs_math.json`. The protocol was written before the correlation was computed but not committed first. Over the 20 mixtures, accuracy at level 0.7 and math BPB have r = -0.07 (corrected for reliability -0.08, 95% interval -0.48 to 0.30). The preregistered reading is "distinct": math BPB does not stand in for the hinted score. This says the two differ. It does not say the hinted score is the better signal: nothing here tests whether either predicts a larger model. Spearman r is -0.11; r with the math data share is -0.16 for the hinted score and 0.29 for math BPB. The same rule on Uncheatable BPB (exploratory) gives a corrected r of 0.51 (-0.01 to 0.92), which is unresolved. Reliability from repeats that change only the data seed is an upper bound. The two hint levels agree with each other (r = 0.82, exploratory).

## Checks added December 8 (exploratory)

`transfer_checks.py`, `results/transfer_checks.json`. All use public downloads.

- Paired item SEs on swarm accuracy (20 task groups): 10, 15 and 9 false calls of 45, against 1, 5 and 1 unpaired.
- Q5 with the accuracy task groups split in random halves: accuracy at 160M orders 0.616 of pairs on the other half, Uncheatable perplexity 0.553 (difference +0.064, 95% interval -0.015 to 0.149). Wikipedia, AO3 and BBC perplexity alone reach 0.68, 0.63 and 0.62. The preregistered 0.71 against 0.57 used the same tasks as predictor and target.
- Q1 random task halves: the gap between the average and the highest-SNR task is 23 points with all 51 tasks and 13 without the 17 translated MBPP tasks.
- Tasks picked by agreement with the larger size, with the target's task family and the `basic_skills` tasks held out: three picks beat a z-scored average of the other families only for math (about 48 large-size mixtures or more, 0.59 against 0.49) and code (119 mixtures, 0.57 against 0.53), and not for question answering. The target family's own tasks at the small size do far better than any pick (0.70, 0.89 and 0.87).

## Part 13: initialization against data order on Marin's stack (exploratory)

`delphi_seed_grid.py`, `results/delphi_seed_grid.json`. Public W&B group `delphi_3e18_seed_replicates_20261023` (Calvin Xu, issue 6611): two mixtures, each run at 4 data seeds by 2 trainer seeds, one run per cell, Delphi 3e18. Exploratory: the protocol was written after the trainer effect was seen.

- Share of one run's variance, Paloma-16 macro loss: data seed 37% and 18%, trainer seed 47% and 64%, residual (interaction plus rerun noise, so the interaction is at most this) 16% and 18%. Across the four macros the residual ranges from 10% to 45% and is never the largest part in 8 of 8 arm-metric cells. Q6 (PyTorch, Part 7) put 49% to 66% in the interaction. This grid does not resolve the difference: Q6's bootstrap gives residual shares of 0.01 to 1.00 per arm here, leaving out one data seed gives 0.05 to 0.35, and both arms share the same two trainer seeds. A regime difference explains it as well as a stack difference.
- Trainer seed 1 has lower Paloma loss than trainer seed 0 at all four data seeds per arm (eight comparisons in total, differences about 0.004 and 0.003 by arm).
- Using the Part 31 convention, R is paired variance divided by the sum of the two arm variances. It is 0.99 for Paloma-16 (SD 0.00426 paired versus 0.00428 unpaired, data-seed effects correlated at −0.92) and 0.63 for Uncheatable macro BPB. The JSON reports the inverse, 1.01 and 1.59. Both estimates use the same eight cells.
- The mixture gap (`c` minus `b1`) is -0.0077 Paloma loss, the same sign in all 8 matched pairs, and above Belay's 0.005 band. A t test with power 0.8 needs 4 runs per arm, or 5 pairs. This checks noise, not Calvin's mixtures.
- Added December 9 (Part 27 check, post hoc): W&B tags show 15 of the 16 grid runs on v5p-8 TPUs with per-device parallelism 32 and one run (`sdrep_b1_d10230000_t0`) on v6e-8 with 16. A change of TPU type and code version moved five same-seed pairs by about 40% of a reseed (Part 27.6), so that one cell carries some hardware noise. On Uncheatable, dropping its data seed moves the full-seed to trainer-only variance factor from 1.6 to 1.4. Part 13's figures are on Paloma and were not recomputed.

## Part 14: hinted GSM8K on the Llama swarms (stage 1)

Protocol Part 14 and amendments 14.1 to 14.8. `analyze_p14.py`, `results/p14_stage1.json`. Spend about $25, plus about $10 for the 160M rerun.

Stage 1 failed at Llama 200M/6B. Over all 30 cells the SD of 20 mixtures was 4.2 points and the SD of 10 trainer-seed repeats was 3.9 points: ratio 1.08 (F interval 0.56 to 1.83, bootstrap 0.57 to 3.83) against a rule of 2. Split-half reliability was 0.91, so each model's score is stable. Stage 2 did not run, so nothing here tests transfer across sizes.

The fail rests on one repeat. `proportional_repeat_04` scored 71.1% because 15.5% of its generations gave no final number (1.5% to 2.8% for the other nine repeats). Without it the ratio is 2.03. This is post hoc; the gate result stands.

Scope: one task, one teacher (Tulu 3 8B), H = 0.7 and our mixing rule. It does not show that hinted scores carry no mixture signal. Part 10 (Qwen3 360M, ratio 2.13, F interval 1.11 to 3.62) used another model family and repeats that change only the data seed. The intervals overlap, so the two results do not conflict and do not show which seed adds more noise. Scores sit near 81% at all three sizes, so the teacher sets most of the score.

160M passed, narrowly: all 30 cells (17 rerun unchanged after a download failure), mixture SD 5.2 points, repeat SD 2.3 points, ratio 2.21 (F interval 1.15 to 3.75, bootstrap 1.05 to 3.88), split-half reliability 0.92. Without the one most influential mixture the ratio is 1.48. Stage 1 fails as a whole because 200M/6B fails, so stage 2 did not run.

Separate finding ($0, `results/p14_bpb_mirrors.json`, 100 stage 2 mixtures): same-skill BPB at 160M ranks the same BPB at 200M/6B at 0.85 to 0.91 decision accuracy; cross-skill BPB to math gives 0.54 and 0.65. Sampled runs share a data seed across sizes. This is not a comparison with hinted, which never reached the cross-size test.

## Part 15: which small-swarm score ranks another swarm (exploratory)

Protocol Part 15 and its correction. `size_transfer.py`, `results/size_transfer.json`. $0, CPU. 238 mixtures, one run each. Llama 160M/1.2B (S), Qwen3 358M/1.6B (M), Llama 201M/6B (L), ordered by FLOPs only. Seen before the protocol: both aggregates for all three steps; S to L math, QA and code. A separate recomputation matched 11 cells to 4 decimals.

- Same-family BPB decision accuracy: S to M 0.78 to 0.94, S to L 0.70 to 0.91, M to L 0.61 to 0.87 (ceilings 0.92 to 0.98, no interval).
- M to L, a family's own BPB beats the OBE Easy aggregate by 0.11 to 0.23 for math, code and the Uncheatable families. From M, every non-math score ranks L math at 0.43 to 0.53; math BPB gives 0.73. QA: +0.02 (-0.01 to 0.05) for the 25-task family; +0.08 and +0.07 for Calvin's 15 and 19 task sets (post hoc).
- QA BPB transfers worst (M to L 0.61).
- M ranks L worse than S does (-0.05 to -0.16). This is not a size effect: M differs from L in architecture, parameters and tokens. S and L share each mixture's data seed; if seed noise equals the repeat SD this explains at most 0.02.
- Accuracy (48 to 50 mixtures, descriptive): M accuracy ranks L accuracy at 0.63 (0.53 to 0.71); OBE Easy, Uncheatable, QA, math and code BPB at M give 0.42 to 0.56; broad-language BPB 0.61 (post hoc).
- Not tested: M to a larger model of its own family, which is the step Calvin's optimizer takes (Qwen3 swarm, then the Delphi ladder).

## Part 16: hinted GSM8K at 160M against BPB, ranking Qwen3 360M accuracy (stage 1)

Protocol Part 16 (`c3b20fe`, committed locally before launch). `analyze_p16.py`, `results/p16_look1.json` (`c5f2722`). Four H100 pods, about $60 from rate times uptime. Study total about $95.

Not supported; stopped for futility at look 1, as forecast. Stage 2 did not run.

- 100 fresh mixtures (ORDER[:100]), 4,950 pairs. All 100 cells complete, none excluded. The sentinel `proportional_repeat_00` scored 0.8420 on all four pods, identical hit for hit with Part 14.
- Primary: 160M hinted strict accuracy ranks the M accuracy macro (T) at 0.518 (0.442 to 0.588). The comparator, 160M OBE Easy BPB, gives 0.689 (0.626 to 0.752). D = -0.172 (-0.279 to -0.073).
- K1: QA BPB ranks T at 0.795 (0.746 to 0.836); D = -0.277 (-0.369 to -0.190).
- K2: conditional accuracy ranks T at 0.505 (0.433 to 0.576); D = -0.184 (-0.294 to -0.073).
- K3: against M arithmetic, strict gives 0.460 (0.392 to 0.530), conditional 0.361 (0.298 to 0.429, reversed), math BPB 0.863 (0.828 to 0.896).
- K4: partial tau of strict with T given OBE Easy BPB is 0.065 (-0.072 to 0.192); given QA BPB 0.076 (-0.039 to 0.182).
- Scores: strict mean 0.786, SD 0.049 (0.647 to 0.864); conditional 0.846, SD 0.056; answered share 0.85 to 0.98 (median 0.94, r with conditional -0.39); largest capped share 0.090. Ten repeats: mean 0.825, SD 0.023. Split-half r 0.93. Reliability: strict 0.77, T 0.90; ceiling for strict against T 0.81 (point values).
- Forecast (16.17): "not supported", a stop at look 1 with chance about 0.5. The outcome matches.

Recheck: every cell was rescored from the saved generations with the runner's rule and matched; the analysis rerun is byte-identical; joins are by run label (weights agree within 0.0004). No sign flip helps (1 - 0.518 = 0.482).

Exploratory, post hoc: the teacher prompt holds the gold solution. In 7.9% of correct generations the gold number never appears in the working before `####`. Problem identity explains 59% of per-problem accuracy variance, the run 3.3%. Strict accuracy ranks the synthetic math data share in reverse (0.362, 0.308 to 0.425). So this score mostly measures how little the student disturbs a teacher that holds the answer, not the student's math.

Scope (16.21): logit mixing with a teacher (Tulu 3 8B, H = 0.7, my implementation), one task, one level, a 160M Llama student, a 360M Qwen3 target at 3e18 FLOPs. It does not test Marin's no-teacher hinted evals (PR 11905), larger runs, or whether hinted evals carry signal in general. The failure belongs to this variant and this design: the score is set by the teacher, and the primary target is a QA macro, a different skill from the math hint (160M math BPB ranks it at only 0.563). Marin's reported signal (#11871) is a different use: detecting math-targeted SFT data changes at one size, with masking at H = 1 on OlympiadBench. In the paper's released Delphi rollouts, masking at H = 1 on GSM8K gives 1.4% at 3e18 FLOPs, so Marin's method is probably at the floor at these swarm sizes. This variant is closed: stage 2 is barred by 16.11 and another H, teacher or task by 16.19.

## Part 17: seed noise against mixture gaps on Calvin's ladder (descriptive)

Protocol Part 17 and its correction. `ladder_seed_signal.py`, `results/ladder_seed_signal.json`. $0, CPU. Calvin's mixing ladder, 6 mixtures at 3e18, 2e19, 3e20 and 1e21 FLOPs; three trainer seeds per mixture at 3e18 (one for proportional, whose 10 other 3e18 runs are the swarm's proportional repeats and vary the data seed); one run per mixture above 3e18. I saw the two objective columns before writing the protocol, so this part sizes what was seen; it is not a blind test.

- Seed noise at 3e18: pooled trainer-seed SD 0.0013 BPB on Uncheatable and 0.0042 on OBE Easy (10 df, data seed fixed). Proportional's data-seed SD: 0.0009 and 0.0036 (n = 11).
- Mixture gaps: the median pairwise gap is 0.014 to 0.020 BPB on Uncheatable and 0.036 to 0.060 on OBE Easy at every rung, about 8 to 15 seed SDs. Median gaps shrink by 29% and 40% from 3e18 to 1e21.
- Rank transfer: on Uncheatable, the 3e18 order of the 6 mixtures equals the order at 2e19, 3e20 and 1e21, with every single seed. On OBE Easy, the mean-of-seeds order equals 2e19 and 1e21 and misses one pair at 3e20 (0.93). This agreement is nearly forced: 14 of 15 pairs per objective are more than 3.4 SDs apart at every rung, so only one pair per objective tests the order (5 of 6 pair-by-rung agreements, chance 0.11 under a coin flip). With no change of order across scale, a simulated single seed recovers the full order 91% (Uncheatable) and 58% (OBE Easy) of the time; in the data, 135 of 243 one-seed combinations match 1e21 on OBE Easy.
- Seeds per arm for 80% power at two-sided 0.05, with the SD treated as known: a gap of 0.005 BPB needs 2 seeds on Uncheatable and 12 on OBE Easy; 0.002 needs 7 and 71; 0.001 needs 28 and 282. A t-test needs a few more (3 instead of 2 at 0.005 on Uncheatable, 8 instead of 7 at 0.002). If the data seed also varies and adds to the trainer seed, counts rise about 1.4 times (Uncheatable) and 1.7 times (OBE Easy). With 10 df, the 28 has an interval of about 14 to 85. The smallest gap at 2e19 and 1e21 needs 10 to 200 seeds.
- Delphi seeds 42 and 62746, Uncheatable macro BPB, another recipe: the seed SD estimate is 0.0025 at 3e18 and 0.0002 to 0.0012 from 9e18 to 1e22 (one pair per rung). Pooled at 2e19 and 3e19: 0.0010, 2 df, interval 0.0005 to 0.0065. The point estimates do not grow with scale, but one pair per rung cannot exclude a larger SD at 1e19 to 3e19.

For the suggested step: this part does not run it. The ladder has no repeats at 1e19 to 3e19, and the 3e18 trainer seeds keep the data seed fixed. If batch order moves BPB by 0.001 to 0.002, the table agrees that it is expensive: 7 to 28 seeds per arm on Uncheatable, 71 to 282 on OBE Easy. Calvin's six mixtures are an easier case: fitted at this 3e18 setting (the swarm and its validation runs, about 1.5e21 FLOPs in all), 0.014 BPB or more apart at the median, so one pair per objective tests the order. Among the 20 best swarm designs, 24% (Uncheatable) and 35% (OBE Easy) of pairs are within 2 SDs, so near-optimal mixtures need seeds. This covers BPB only, not downstream evals.

## Part 18: seed repeats already in Marin's public W&B (December 9, CPU, $0; corrected after a recheck)

Script `wandb_seed_groups.py`, output `results/wandb_seed_groups.json`, protocol Part 18 and Amendment 18.1. Groups are runs whose names differ only by a seed token. Descriptive.

**Correction.** The first version of this part said that public runs answer the suggested first step and that most of Will Held's mixtures sit within seed noise. A recheck showed both were wrong: it read the MoE eval that drops routed tokens instead of Marin's held-out dropless eval, and it missed that Will's repeats branch from one shared checkpoint. The text below replaces it.

- **Public runs hold part of the suggested first step (corrected December 9 after Part 25).** The earlier text said that public runs do not contain it. That was too strong: the name pattern of this scan missed runs named `-s0` to `-s2` and Calvin's `*_trainer_seed_*` groups. Full-seed repeats of fixed training data near that range are: (a) Calvin's Llama 200M/6B swarm recipe (8.6e18 FLOPs logged, 7.2e18 by the swarm's own count): 10 seeds of the proportional mixture (the repeat set of Parts 1 to 12) and 10 seeds of one RegMix mixture, run twice; Uncheatable SD 0.0007 to 0.0011, pooled 0.0009 (27 df). (b) Marin's MoE d512 at 1.0e19 (`h100-schedab-d512-{harrier,main0}-s0..s2`, asartran): 3 seeds of each of two mixture schedules; dropless Uncheatable SD 0.0019 and 0.0007, pooled 0.0014 (4 df, 0.0008 to 0.0040). (c) Michael Ryan's dense d1536 runs at 4.7e19: 3 seeds of each of six fixed corpora or two-stage curricula, not mixtures; pooled 0.0014 (10 df without one group; 12 df with it, 0.0010 to 0.0024). The two scanned projects (`marin`, `marin_moe`) still do not hold 3 or more seeds of one mixture at 2e19 to 3e19, or any such repeat scored on OBE Easy or a downstream task. A third project has a 4-seed group at 9.4e18 (25.1). Other data:
  - Will's d512 MoE study (`marin_moe`, about 1.0e19 FLOPs logged, about 0.9e19 computed per run): 10 runs of the proportional mixture that share init, trainer seed and the first 10% of training (all start from step 393 of one trunk run trained on the baseline mixture) and differ only in data order after it. Dropless Uncheatable seed SD 0.00045 (95% interval 0.0003 to 0.0008). This is a lower bound on seed noise, not a full-seed repeat.
  - Delphi dense (Rohith): two same-code full seeds per budget. Uncheatable SD on seeds 42 and 62746, pooled over 9e18 to 9e19: 0.0008.
  - One public MoE full-seed pair, `h100-mix25-20260912-d768` against David Lundgren's `h100-mix25-dup-seed1-d768`, about 5.5e19: dropless Uncheatable 0.7607 against 0.7638, SD 0.0022 (1 df; the runs are 3 months apart, so code drift is possible). This is about 5 times the d512 branch SD.
  - Michael Ryan's three full seeds at 1.8e19 (one corpus, `fineweb_edu_10k`, d512, 6 layers): SD 0.021. Their eval loss (4.0 to 4.2) is far above train loss (3.1), so this is not a normal regime; we do not use them.
- **On the dropless metric, Will's mixtures are well separated.** Pooled branch SD 0.0005 (20 df). The three prior-draw mixtures with repeats are 0.011 to 0.013 better than the baseline cluster. Baseline and the four `pre-swap` arms are one mixture in a different order. Because the branch SD understates full-seed noise, seed counts from it are lower bounds.
- **Calvin's groups.** `fiberrep` and `wsd80` (1.1e18, 4 seeds each) give pooled SD 0.0012 to 0.0015. His `prefix_*` runs stop at the learning-rate peak (step 2399 of 3007), so their SD (0.0033) is pre-decay. His `branch_*` triplets are finished 3e18 runs, each from a different prefix seed (SD 0.0017 to 0.0023); the script drops them because `initialize_from` differs.

Limits: few runs per group; Uncheatable is Calvin's byte-weighted aggregate in Part 17 and the W&B macro mean here.

## Part 19: OBE Easy seed spread on the Delphi seed checkpoints (December 9, CPU, $0; corrected after a recheck)

Script `delphi_obe_seed.py`, output `results/delphi_obe_seed.json`, protocol Part 19 and Amendment 19.1. Calvin's 51-task OBE Easy BPB, rebuilt from the Part 9 per-task BPB of the 33 Delphi seed checkpoints (the 51-task list and MMLU groups match Calvin's `tasks.csv`).

- Same-code seeds 42 and 62746, pooled over 9e18 to 9e19 (5 budgets, 5 df): OBE Easy SD 0.0043 (95% interval 0.0027 to 0.0106). This is the same size as Calvin's 3e18 ladder repeats (0.0042, Part 17). The 3e19 pair carries 77% of it, mostly from the 17 MT-MBPP tasks; without that pair the SD is 0.0024.
- On the same pairs Uncheatable SD is 0.0008. OBE Easy is 5.5 times noisier (95% interval 2.0 to 14.6), which implies about 30 times as many seeds asymptotically at the same absolute gap. The interval of 4 to 213 uses an independent-variance F approximation even though the same pairs enter both SDs. The SD ratios are 3.2 on the ladder and 3.6 in `validation_3e18` (Part 27).
- **Post hoc swarm comparison.** On Llama 160M, Llama 200M/6B and Qwen3 the repeat SD ratios are 4.73, 2.95 and 4.13. The ratios of SDs across sampled mixtures are 1.98, 1.84 and 2.13. For gaps of equal size in units of each metric's mixture SD, the squared ratios of inverse SNR give asymptotic seed ratios of 5.7, 2.6 and 3.8 (`results/seed_power.json`). Actual gaps for a particular pair can differ. This replaces a single SD ratio of 4.3 that does not describe the three swarms.
- From 2e20 to 1e22 both SDs fall about 2 times (OBE Easy 0.0021, Uncheatable 0.0004), with the same ratio near 5. The single-pair SDs are too noisy to say whether either falls inside 9e18 to 9e19.
- Seeds per arm for 80% power on OBE Easy at 9e18 to 9e19 (t-test): about 5 for a 0.01 gap, 13 for 0.005, 75 for 0.002, conditional on SD 0.00434. These are pooled t-test counts from `results/seed_power.json`. The normal approximation in `delphi_obe_seed.json` gives 3, 12 and 74.

Limits: one same-code pair per budget; our scorer, gated against Marin's harness on one Delphi checkpoint (max per-task difference 0.0032 on a 100-item sample; a constant offset cancels in an SD).

**What Parts 18, 19 and 25 measure.** Uncheatable macro BPB SD is 0.0009 to 0.0014 across three families at 8.6e18 to 4.7e19 FLOPs (Part 25.1). Delphi pairs span 9e18 to 9e19 and give 0.0008 pooled. Data order alone gives about 0.0005 on the MoE. The scan found no group with three or more full seeds of one mixture at 2e19 to 3e19. Four such runs would give just three degrees of freedom.

**Planning examples, corrected December 26.** `seed_power.py` writes `results/seed_power.json`. The table gives minimum integer counts for 80% power in a two-sided pooled t test at 0.05, assuming independent normal runs and equal SD in both arms. Uncheatable uses assumed SDs of 0.001 and 0.002. At the lower SD, five seeds for 0.002 give 79.05% power and two for 0.005 give 71.92%. Cost is for two arms at 1e19 FLOPs per run. At 3e19 per run multiply by three.

| Gap between the two recipes | Seeds per arm (source) | Cost of the comparison |
|---|---|---|
| Uncheatable, 0.014 | 2 | 4e19 |
| Uncheatable, 0.010 | 2 to 3 | 4e19 to 6e19 |
| Uncheatable, 0.005 | 3 to 4 | 6e19 to 8e19 |
| Uncheatable, 0.002 | 6 to 17 | 1.2e20 to 3.4e20 |
| OBE Easy, 0.005 | about 13 (Part 19, wide interval) | about 2.6e20 |
| OBE Easy, 0.002 | about 75 (Part 19, wide interval) | about 1.5e21 |

So signal is cheap for gaps the size of those between Calvin's six ladder mixtures (0.014 BPB or more at the median, Part 17) and expensive for small effects: a 0.002 gap on OBE Easy costs about as much as the whole swarm with its validation runs (about 1.5e21 FLOPs, Part 17). Where Part 31 finds a pairing gain (Paloma and Uncheatable on Belay's dense model: R 0.28 to 0.65 at d512 and d768, preregistered, and 0.09 and 0.33 at d1024, post hoc), matched seeds could change the count. The table assumes independent arms. Seed noise of downstream accuracy at these sizes is not measured in public, so the table says nothing about it.

## Part 20A: BPB two-stage baseline on Delphi GSM8K, with Paloma BPB (December 9, CPU, $0)

Script `two_stage_baseline.py` (imports Marin's `hinted_fit.py` at `608b301284` unchanged; fetches the paper data at run time), outputs `results/two_stage_baseline_gate.json` and `results/two_stage_baseline.json`, protocol Part 20. 20B (the Mix25 OlympiadBench gap that #11870 names) ran later (below), and Part 21 was dropped.

- **Gate passed.** Our call of Marin's code reproduces Marin's and the paper's Delphi numbers to 4 decimals (15 of 15): two-stage error at 1e23 of 0.1628 to 0.2364, sigmoid and ensemble errors as in `reproduce_paper.py`.
- **The BPB input does not matter.** With Paloma macro BPB (the input #11867 and #11870 name), c4_en BPB, Uncheatable BPB or the reference-solution BPB that Marin ran, the two-stage error at 1e23 differs by at most 0.02.
- **Primary result: the two-stage baseline is worse than the hinted ensemble.** On the 12-rung seed-mean ladder with rungs up to 6e20 fitted (Marin's headline row), error minus ensemble error = 0.21 (95% interval 0.17 to 0.22, 100 problem resamples). It is also worse at the other two preregistered rows (0.14 and 0.13), worse than the sigmoid baseline by 0.009, not separated from masking alone, and better than truncation alone by 0.02.
- **Where the error is.** The power law forecasts the 1e23 Paloma BPB almost exactly (0.8557 against 0.8549). Almost all of the error is in the link from BPB to accuracy, which is fitted on unhinted accuracies below 0.08 and so cannot see the rise to 0.26.

What this means for Marin: on Delphi, swapping the BPB input to Paloma does not change Marin's conclusion that the hinted ensemble beats the two-stage baseline. The baseline fails in its link, not its loss forecast, so the BPB source is not the problem. This was the forecast written before the data. It does not cover the Mix25 and Snowflake testbeds, where the baseline column is still missing.

**Addendum to Part 18 (December 9, found after the push).** The Part 18 scan missed Marin's Data Belay control runs, because their names end in `-s0`, `-s1` and so on, which the scan's name filter did not match. Data Belay (`experiments/data_belay`, W&B `marin_moe`, `dbelay-*`) is Marin's own loop for judging a data change against a control, with several full training seeds per arm. Its control arms are full-seed repeats of one fixed mixture on the dense fast-track model of November 2026 (`model.dense_mlp` is true in all 51 control runs' W&B configs):

| Control group | Runs | FLOPs | Uncheatable macro BPB SD | Paloma macro loss SD |
|---|---|---|---|---|
| `dbelay-main-d512-control` | 15 | 9.4e16 | 0.0027 | 0.0071 |
| `dbelay-main-d768-control` | 6 | 6.3e17 | 0.0017 | 0.0040 |
| `dbelay-main-d1024-control` | 3 | 3.9e18 | 0.0007 | 0.0055 |
| `dbelay-d1024-control` (earlier base mix) | 6 | 4.0e18 | 0.0025 | 0.0068 |

Scripted in `data_belay_seeds.py` (`results/data_belay_seeds.json`). For Data Belay the `eval/` keys drop no tokens: the control runs are dense (the 384-expert fields in their configs are unused), and `eval_dropless/` is never logged. Marin trunk at `317abff` (December 23) runs Data Belay with the same dense model (`launch.py --dense`). *Corrected December 24:* earlier versions of this addendum called these MoE controls, from the 384-expert fields in the configs; the seed SDs do not change. A second, vanilla family (`dbelay-d*`) has larger seed SDs (Uncheatable 0.0056, 0.0043 and 0.0025 at d512, d768 and d1024), and its d512 seeds 0 to 5 were each run twice with the same config in two regions: the same-seed rerun SD is 0.0037, about two thirds of the seed SD. These reruns cross two clusters, 3 days apart; in variance terms the share is 16% to 43%, by reference group (6 pairs, wide interval). On Calvin's TPU stack, 7 same-seed reruns in one region gave identical final metrics, so this is cross-cluster noise, not a general rerun floor. The largest rung is 4e18, below the suggested 1e19 to 3e19. Data Belay is where that step would fit most naturally: one more control rung with 3 to 4 seeds.

*Checked December 20, 2026:* open PR `#13423` (December 14) moves Data Belay to GB200 with hardware-matched controls and logs to W&B project `belay-data`. As of December 20, `belay-data` is not public on W&B (`belay_data_project_public: false` in `results/data_belay_seeds.json`), the same 17 public `marin-community` projects are visible, and `marin_moe` still holds exactly 3,025 finished `dbelay-*` runs (latest November 17), so control seed SDs are unchanged.

## Part 20B: the missing BPB baseline column of #11870, Mix25 OlympiadBench (December 9, CPU, $0)

Script `two_stage_baseline_20b.py` (Marin's `fit_two_stage_baseline` at `608b301284`, unchanged), outputs `results/two_stage_baseline_20b_gate.json` and `results/two_stage_baseline_20b.json`, protocol Part 20 with the four deviations I approved on December 9: the testbed change from Delphi GSM8K to Mix25 OlympiadBench, Marin's posted 3-decimal accuracies instead of per-problem records, bands instead of Marin's bootstrap, and Paloma macro BPB as the input Marin named but did not run.

- **Inputs check out.** Accuracies, FLOPs and Marin's posted forecasts match the logbook (`marin-logbooks@939b2ed8`) and #11870. Refitting Marin's sigmoid baseline from the posted numbers gives Marin's posted forecasts within the preregistered tolerance for Mix25 (0.0295 against 0.028 for d1536; 0.306 against 0.321 for Mochi).
- **Held-out d1536 (fit on d512 to d1024).** Two-stage forecast 0.026 against observed 0.035, error 0.009 (rounding band 0.007 to 0.011). By the preregistered rounding rule that is closer than the hinted ensemble (0.016) and not separated from masking or the sigmoid baseline (0.007 each). Under sampling noise it is not separated from the ensemble either: the gap equals one SE of the observed accuracy, and the band of the error is about 0.001 to 0.031.
- **Mochi base (fit on all four Mix25 rungs).** The two-stage forecast is 0.182 against an observed 0.377. The absolute error is 0.195, compared with 0.039 for the hinted ensemble, 0.044 for masking and 0.056 for the sigmoid baseline. Our sampling band does not separate it from them at the 95% level: it is farther than the ensemble in about 93% of draws and farther than the sigmoid in about 75% (recheck rerun). Inside the band the forecast moves from about 0.06 to 0.56, and the sigmoid baseline from 0.07 to 0.76, so a 4-rung ladder with accuracies of 0.006 to 0.035 cannot rank the two unhinted baselines. The primary key is the most favourable to the baseline: across keys the Mochi forecast is 0.11 to 0.18 (error 0.19 to 0.27), and the dropless key, the one with a public Mochi target, gives 0.11.
- Every other BPB key (dropless Paloma, c4_en, Uncheatable, Marin's `eval/macro_bpb`) gives the same point readings on Mochi (farther than all three) and "closer than the ensemble" on d1536. On d1536 the c4_en and Uncheatable keys also read "farther" than masking and the sigmoid, because the rule does not widen the posted 0.007 by its rounding.
- Snowflake rows did not run: no public W&B Paloma BPB exists for its rungs, and the protocol forbids a substitute. Its sigmoid refit also missed Marin's posted Snowball forecast by 0.026, which is inside the rounding band of the refit (0.31 to 0.49): the posted precision is too coarse, as Amendment 20.7 expected.

What this means for Marin: the BPB two-stage baseline does not change the reading of Marin's December 2 OlympiadBench table. On Mochi its point forecast is farther off than the hinted forecasts, as on Delphi (Part 20A), but our bands do not separate them. Post hoc check (from a recheck): public W&B run `mochi-tail-ab-390251-20261125` (`marin_moe`, group `moe-hero-ep-checkpoint-eval`) logs Mochi base dropless Paloma macro BPB 0.7266. The dropless power law forecasts 0.7478, and the link at the observed BPB gives 0.127 against 0.377, so 0.249 of the 0.266 error is the link from BPB to accuracy. On the held-out rung the split is the same. Marin can decide the ranking in minutes with its per-problem records and its paired bootstrap.

## Part 23: port gate on Calvin's 3e18 seed grid (December 10, GPU, $36.82; E1 fail, E1 pass after rescue, Gate R-C fail)

Protocol Part 23 with Amendments 23.A (Secure Cloud, $60 cap, unattended) 23.B (cuDNN fix, Gate E only) 23.C (E1 rescue with the RoPE keys fixed), and 23.D to 23.G (Gate R-C, which I approved; cache build, recheck fixes, a 1-GPU speed probe, network retries). Launcher `pod/p23/launch_p23.py`; outputs `results/p23_gate_e.json`, `results/p23_gate_r.json` and `pod/p23/pods_log.txt`.

**Gate R-C (Amendments 23.D to 23.G): FAIL.** Our run of Marin's October training code on 8 H100s, on our sample of the public data pool, ended 0.0074 BPB above the mean of Calvin's 8 arm-C runs. The fail band starts at 0.0021, and the 8 runs span 0.0034. Under 23.8 there is no rescue: Part 23 stops, and the Q6 extension of the seed grid on this port is not run.

| | Ours (data seed 10230000, trainer seed 0) | Arm C, 8 runs (W&B) | Ours minus mean |
|---|---|---|---|
| Uncheatable macro BPB, step 3,006 | 1.00615 | mean 0.99873, SD 0.00100, range 0.99679 to 1.00022 | +0.0074 (about 7 SDs) |
| Python set | | | +0.0175 (band 0.010) |
| Wikipedia set | | | +0.0138 (band 0.010) |
| Other 5 sets | | | -0.0039 to +0.0082 |
| Evals at steps 600 to 3,000 | inside the arm-C range widened by 0.010 | | |

- The run was complete and clean: 3,007 steps, 1,576,534,016 tokens (the same count as Calvin's run), tree `71147d1e935c`, setup checks passed, 18.7% MFU. Pod `heg6ydj3k6vmez`, 21:43:23 to 22:28:41 UTC, $26.52; the early-stop rule did not trigger.
- Before it: the cache pod (`nv971bwohh3g1i`, $6.50) passed E1 and E2 again (+0.0001 and +0.00008, the same as the rescue run), sampled all 364 partitions (140 caches, 1.83B tokens; 3 partition retries, 4 of the Stack-Edu blobs lost), and the 1-GPU probe ran Marin's October code at a median of 116,041 tokens per second (22% MFU) against the 70,000 go rule. Three earlier cache pods were stopped by us: two in setup for bugs in the probe changes that a second recheck found, one on a network error (together $1.52). Part 23 in total: $36.82, inside the $60 cap.
- Forecasts written before the run: cache pod finishes, 0.75 (came true); R pod finishes inside its hard stop, 0.65 (came true); R-C passes given a finished run, 0.7 (did not).

What the fail means, at its scope: our port does not reproduce Calvin's arm-C cell within seed noise. The eval side does reproduce (E1 and E2 within 0.00035 on every set), so the gap is on the training side: our data sample (N7: whole documents read from the start of seeded shards, not Marin's uniform window of the full caches; sizes from Marin's token-count tables), GPU in place of TPU (kernels and bf16 numerics), or both. This run cannot separate them.

Post hoc, $0, not used for the label: Calvin's logged final training loss for the same cell is 2.6724; ours is 2.6914, on a different document sample. Our Uncheatable macro loss is 3.1460 against his 3.1252. Both gaps are about 0.02 nats per token, so the whole model is slightly worse on our setup, not only on two eval sets. The two largest set gaps (Python and Wikipedia) point at the code and Wikipedia parts of our sample as the first places to check, but that is a hypothesis.

For Marin: the eval half of the port (Levanter `eval_lm` on public checkpoints) is reliable, with the RoPE note in this part. The H100 run differed from the arm-C mean by about 7 arm-C seed SDs. One run cannot establish a systematic bias.

**Label (registered): E1 fail.** Under 23.3 and 23.8 the part stopped there. **Post hoc diagnosis: the fail came from how Marin's June code reads the checkpoint's config, not from the eval data or tokenization,** which is what the protocol said an E1 fail would mean. **After a rescue that I approved (Amendment 23.C, an exception to 23.8): E1 pass.** With the RoPE keys set from the checkpoint's own `rope_parameters`, ours minus Calvin's value is +0.0001 macro BPB, and every set is within 0.00035 (bands 0.001 and 0.003). E2 gave the same values as before to every digit. So our eval port reproduces Calvin's 3e18 values on both checkpoints. Training on our port (Gate R) has not run; it needs my yes.

**Second pod (Amendment 23.B).** One H100, created 14:49:46 UTC, gone between 14:54 and 14:56 UTC, at most $0.50. Setup passed both new checks; `nvidia/cudnn/lib` held the 9.19.0.56 build; the training-cache build was off.

| Gate | Reference (W&B) | Ours minus reference, macro BPB | Range over the 7 sets | Verdict |
|---|---|---|---|---|
| E1 (gates the part) | `fit_000_baseline_proportional-90c474` | +0.117 | +0.086 to +0.170 | FAIL (band 0.001) |
| E2 (reported) | `proportional_noise_3e18_a_3e18-2ed485` | +0.00008 | all sets within 0.00014 | PASS |
| E1 after rescue (23.C, post hoc) | `fit_000_baseline_proportional-90c474` | +0.0001 | all sets within 0.00035 | PASS |
| E2 again (23.C control) | `proportional_noise_3e18_a_3e18-2ed485` | +0.00008 | identical to 23.B | PASS |

Diagnosis (post hoc, CPU, $0; `pod/p23/rope_check.py`, `results/p23_gate_e.json`):

- E1 and E2 read the same eval text: the two cache families have the same document and token counts on all 7 sets. E2 matches Calvin's values within 0.00014 on every set, so our eval data and tokenization reproduce Marin's.
- The E1 checkpoint (`baseline_proportional/` in `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b` at `978e52e5`) has a transformers 5.12.1 config that stores RoPE only under `rope_parameters`. Marin's June tree pins transformers 4.57.5, which reads only `rope_theta` and `rope_scaling`, and levanter's `eval_lm` takes the model config from the checkpoint. Read with 4.57.5, the config gives `rope_theta` 10000 and no scaling; the model was trained with 500,000 and llama3 scaling. The E2 checkpoint has the old keys, and its log shows the scaling was read.
- On 8,192 tokens of other English text, the wrong RoPE raises the loss of the E1 checkpoint by 0.44 nats per token on CPU. Between E1 and E2 our macro loss differs by 0.36 nats, while Calvin's two values differ by 0.0006 BPB.
- 280 of the 290 checkpoints in that repo have the new config format; only the 10 proportional repeats have the old keys. Parts 9, 24 and 28 are not affected: their pods score with vLLM 0.19.1 and transformers 5.7.0, which reads both formats as `rope_theta` 500,000 with llama3 scaling (checked on CPU).
- Rescue (Amendment 23.C, which I approved after the fail and the diagnosis): pod `dtbb06s2sprvnd`, 15:26:24 UTC to between 15:40 and 15:42 UTC, at most $1.14; outputs in `outputs/p23/E-23C/`. The pod logged `rope 500000` with llama3 scaling for both checkpoints. Both forecasts written before the run came true (E1 passes, 0.85; E2 repeats within 1e-4, 0.9). Part 23 spend in total: at most $2.52.


**First pod (Amendment 23.A): not run (setup).** Gates E1 and E2 produced no score.

- Pod E (1 H100, Secure Cloud, $4.39 an hour) installed Marin's tree `e68866d43` with its lockfile and `--extra gpu`, saw the GPU and built the Uncheatable caches. Both evals then stopped at trainer init with `JaxRuntimeError: INTERNAL: RET_CHECK failure ... dnn_support != nullptr`.
- Cause, from the logs: the lockfile installs two cuDNN wheels, `nvidia-cudnn-cu12` 9.10.2 (pulled in by torch 2.10.0) and `nvidia-cudnn-cu13` 9.19 (for the jax CUDA 13 plugin). Both ship `libcudnn.so.9`; the pod loaded 9.10.2, and jax 0.10.0 was built against 9.12. The mismatch line was already in the setup log, but the setup check only tested that jax sees a GPU.
- 23.8 allows a rerun only for a pod, download or storage failure with the scripts unchanged. Both cuDNN wheels write the same files, so the one unpacked last is loaded and the failure can repeat with the same lockfile; a fix is a code change, so Amendment 23.A ended the part there.
- Spend: at most $0.88 (pod created 09:45:01 UTC, gone by 09:57:03 UTC). All Part 23 pods are gone.
- I approved the fix on December 10 (Amendment 23.B): `nvidia-cudnn-cu12` 9.19.0.56 after `uv sync`, and a setup check that compiles on the GPU and fails on any cuDNN mismatch line.

## Part 24: Llama 160M accuracy against BPB, ranking Qwen3 360M accuracy (December 9 to 10, GPU, $349)

Protocol Part 24 with Amendments 24.A to 24.D, all committed before any accuracy was read. `p24_analysis.py` (unchanged since `1d44d6a`), `results/p24_units.json`, `results/p24_analysis.json` section `final` (`c663634`). 11 Secure Cloud H100 pods. This part tests question P1 (is corpus perplexity enough to choose mixtures for downstream accuracy?) for one step: Llama 160M/1.2B decides, Qwen3 360M/1.6B accuracy is the target, and predictor and target use task halves that share no problems.

**No difference outside the interval.** On 179 fresh mixtures (15,931 pairs), Llama 160M accuracy on one half of the tasks ranks Qwen3 360M accuracy on the other half at 0.615. Llama 160M Uncheatable BPB ranks the same target at 0.639. D = -0.024 (95% interval -0.066 to 0.014; full width 0.080, rule 0.1). The registered rule uses the upper end of this interval, +0.014. The interval allows either ranking.

| Predictor at Llama 160M | A (95% interval) | Accuracy half A minus this row | Label |
|---|---|---|---|
| Accuracy, half A (new) | 0.615 (0.579 to 0.651) | | |
| Uncheatable BPB (primary) | 0.639 (0.599 to 0.677) | -0.024 (-0.066 to 0.014) | no difference outside the interval |
| OBE Easy BPB (secondary; partly shares problems) | 0.651 (0.610 to 0.691) | -0.036 (-0.074 to 0.004) | no difference outside the interval |
| Same-skill BPB, half A tasks (secondary) | 0.670 (0.633 to 0.705) | -0.055 (-0.079 to -0.031) | BPB ranks better |
| Qwen3's own accuracy, half A (benchmark) | 0.672 (0.632 to 0.709) | | |

| Shares problems with the target | A (95% interval) | Accuracy half B minus this row | Label |
|---|---|---|---|
| Accuracy, half B (new; secondary) | 0.715 (0.686 to 0.744) | | |
| Uncheatable BPB | 0.639 (0.599 to 0.677) | +0.076 (0.037 to 0.116) | accuracy ranks better |
| Same-task BPB, half B | 0.762 (0.735 to 0.787) | -0.046 (-0.069 to -0.022) | BPB ranks better |
| QA BPB, 25 tasks (descriptive) | 0.735 (0.703 to 0.766) | | |
| Accuracy, all 20 units (descriptive) | 0.696 (0.661 to 0.731) | | |

- Wording field: "no unqualified claim". The BPB rows and the target were known before data; only the accuracy rows are new. The OBE Easy row's upper end is +0.004: it is not "BPB ranks better".
- Set: 184 of the 189 fresh mixtures have a complete official output (68,830 instances). The analysed prefix is 179: `run_00234` (position 180) is missing, so 5 later complete mixtures are not used. Missing: `run_00234`, `run_00123`, `run_00045`, `run_00111`, `run_00067`. Each was claimed by a pod and skipped by the runner's deadline rule. No item failed and none was excluded.
- No rerun. 24.12 allowed one rerun pod inside the cap, but the analysis has already run (Amendment 24.A2 puts the rerun first), so a rerun now would be a second look. In 500 simulated reruns the primary label never changes (`p24_posthoc/sens_b.py`). Decided December 10.
- Run: 198 items scored, 0 failed. All 198 harness logs show one run configuration. Sentinels: 11 of 11 pass 24.10 (`results/p24_sentinels_all.json`, a recheck from the pod outputs; `pod/p24/sentinel_log.jsonl` holds pods 6 to 10 only). Nine equal the Part 9 output on every instance and two differ on 1 of 68,830. A claim race scored `run_00187` twice and `run_00231` three times; the copies agree on every instance but one, `pull.py` uses the first path in sorted order, and the other choice moves D by 0.00002 (`results/p24_dup_alternates.json`).
- Forecast (24.A5, before data): width at most 0.1, "no difference", same-skill BPB at least as good, same-task accuracy above Uncheatable. All four came true.
- Noise ceilings (point values, upper bounds): accuracy half A 0.787, Uncheatable 0.875, OBE Easy 0.870, same-skill BPB 0.862. Over the 3,432 splits, D is below 0 in 65%; its 2.5 to 97.5% range is -0.108 to 0.064.
- Cost: 24 minutes of H100 per checkpoint, about $1.8 on Secure Cloud. Spend: $349.30, from each pod's create and delete times in the RunPod audit log (79.57 pod-hours at $4.39 an hour); the hard-stop bound was $388.

Recheck: a separate script reproduced every A, D and interval to 1e-15. Unit accuracy rebuilt from the harness log tables matches within rounding. All 11 sentinels were rechecked.

Post hoc, not registered (`p24_posthoc/`, outputs `results/p24_posthoc_a.json`, `_b.json`, `_c.json`):

- All 184 complete mixtures: D = -0.025 (-0.063 to 0.014); OBE Easy -0.037 (-0.077 to 0.000); same-skill -0.058 (-0.081 to -0.034). No label changes.
- Correction using repeat reliabilities (accuracy 0.72, Uncheatable 0.998): D = 0.000 (-0.051 to 0.049) against Uncheatable and -0.037 (-0.068 to -0.004) against same-skill BPB. Under this correction the point estimate against Uncheatable is zero. Its interval still allows an advantage for either score. The correction clips 23 splits for accuracy.
- Accuracy restricted to the 14 units whose 160M reliability is above 0.16 does not rank better (0.590).
- Prefix sizes 50, 75, 100 and 125 do not meet the width rule; 150 and 179 give the same primary label.
- A match to the target's tasks is worth about 0.10 for both score types: accuracy half B minus half A is +0.100, same-task BPB minus same-skill BPB is +0.091 (differences of the A values above; no interval computed).
- Task-group weighting and `basic_skills` sensitivity (`p24_p28_group_sensitivity.py`, `results/p24_p28_group_sensitivity.json`): the 20 kept units belong to 14 groups, where `basic` carries 5 units (`basic_skills_coding`, `common_knowledge`, `logical_reasoning`, `pattern`, `string_operations`), `arc` and `mmlu` carry 2 each, and 11 tasks carry 1 each. Every 7-vs-7 group split is unbalanced in unit count (7/13, 8/12, or 9/11; 0 of 3,432 splits are 10/10). Uncheatable BPB ranks `basic` at 0.705 (versus 0.481 to 0.603 on the other 13 groups) and `basic_skills_coding` has the largest target SD of all 20 units (0.0426), so splits with `basic` in predictor A give D = +0.015 while splits with `basic` in target B give D = -0.063. Weighting the 14 groups equally flips D against Uncheatable from -0.024 to +0.046 (0.001 to 0.088); dropping `basic_skills` (15 units, 13 groups) gives D = +0.074 (0.027 to 0.119) against Uncheatable and +0.075 (0.029 to 0.121) against OBE Easy. Same-skill BPB still beats accuracy under both changes: D = -0.047 (-0.069 to -0.023) equal-group-weighted and -0.047 (-0.070 to -0.024) without `basic_skills`. Resampling both mixtures and the 14 task groups (2,000 two-way draws) widens the primary 95% interval to -0.170 to +0.121 (width 0.291) and same-skill BPB to -0.137 to +0.018 (width 0.154). So the primary comparison with Uncheatable depends on how `basic_skills` is weighted, while same-skill BPB beating accuracy holds across both weighting choices for fixed tasks.

**For P1.** At swarm size, for a question answering target, a small model's accuracy on other tasks is not shown to be a better guide than corpus perplexity to which mixture wins at the next size. The interval for the gain runs from -0.066 to +0.014. Secondary: within a matched pair, the BPB of the tasks ranks better than their accuracy by about 0.05 (-0.055 on other tasks, -0.046 on the target's tasks).

**For Calvin.** Scoring downstream accuracy on the Llama 160M swarm cost about $1.8 per checkpoint and did not rank Qwen3 360M mixtures better than BPB that training already logs. This part does not test which BPB objective to fit, so it does not say his objectives are right (24.A5). Known before data, BPB of the target's own tasks ranks this target at 0.76 and QA BPB at 0.73, against 0.64 for Uncheatable and 0.65 for OBE Easy; those rows share problems with the target.

Limits:

- One step: Llama 160M/1.2B (1.1e18 FLOPs, archived swarm) to Qwen3 360M/1.6B (3e18). It changes family, parameters and tokens. It is not the swarm to Delphi step and says nothing above 3e18.
- The target is a 20-unit multiple-choice/cloze macro (15 QA/language units plus 5 `basic_skills` units including `basic_skills_coding`). No math or free-form generation task.
- One run per mixture on each side. The interval covers mixture sampling only; the 14 task groups are fixed.
- Scorers differ by family (official harness for Llama, the gated batched scorer for Qwen3), as in Part 9.
- "No difference" is not "equal": the interval allows BPB to be better by up to 0.066.
- Not tested: whether a mixture chosen by accuracy beats one chosen by BPB after optimization.

## Part 25: public seed data on full-seed noise, reruns, perplexity, hinted masking and post-training (December 9, CPU, $0; corrected after a recheck)

Scripts `p25_zero_cost.py` and `p25_seed_scan.py`; outputs `results/p25_asartran_1e19.json`, `p25_pooled_seed_sd.json`, `p25_seed_scan.json`, `p25_p1_same_size.json`, `p25_c1_masking.json`, `p25_post_training_noise.json`. Inputs are public W&B (`marin`, `marin_moe`), public GitHub and files in this repo. Descriptive: no protocol was written before the data, and I saw the asartran values before writing the table. A recheck recomputed every headline number from W&B and corrected the labels below; numbers marked "recheck" come from its scripts and are not yet in a repo script.

**25.1 Full-seed repeats near the suggested 1e19 to 3e19 (Uncheatable macro BPB).** Full seed means init and data order both change, from scratch.

| Source | FLOPs | Recipe | Runs | SD (df) | 95% interval |
|---|---|---|---|---|---|
| Calvin swarm recipe, `propvar_300m_6b_*` and two `regmix300m_6b*_trainer_seed_*` groups | 8.6e18 logged (7.2e18 swarm count) | Llama d768, 12 layers, 39 components | 3 x 10 | 0.0009 (27) | 0.0007 to 0.0012 |
| asartran `h100-schedab-d512-{harrier,main0}-s0..s2` | 1.0e19 | Marin MoE d512, two mixture schedules, dropless eval | 2 x 3 | 0.0014 (4) | 0.0008 to 0.0040 |
| Michael Ryan `curation-sysprompt30b_*` | 4.7e19 | dense d1536; fixed corpora or two-stage curricula, not mixtures | 5 x 3 | 0.0014 (10) | 0.0010 to 0.0025 |
| Delphi seeds 42 and 62746 (Rohith), pooled | 9e18 to 9e19 | Delphi dense | 5 x 2 | 0.0008 (5) | 0.0005 to 0.0019 |

- The `propvar` group is the repeat set this repo has used since Part 1; the two `regmix300m` groups are new. They train one mixture in March and in May; their means differ by 0.0012, about 4 standard errors (recheck), so a within-launch SD can understate the difference between launches.
- The asartran arms are Marin's own schedule A/B at 1.0e19. The arm gap is +0.0007, about half a pooled SD (Welch p = 0.61): the A/B sits inside seed noise with 3 seeds per arm. The arms share three seeds and their SDs differ by a factor of 2.7. The nominal degrees of freedom and chi-square intervals in the table assume independent normal runs with a common SD in each row. Neither the interval nor the Welch test accounts for the matching.
- Michael Ryan: with the sixth group included the Uncheatable SD is 0.0015 (12 df, recheck). Its Paloma macro loss SD is 0.016 with that group and 0.0050 without it, so a Paloma figure from these runs rests on a post hoc exclusion.
- Calvin's 137 groups at 6.5e18 (861 runs) are a two-phase StarCoder study on a d640, 7-layer model, not swarm mixtures. Most groups cap and resample one component, and the group variances are unequal (recheck: Bartlett p = 1e-27). Their SD depends on the config: about 0.0011 for the better configs, 0.0015 for the 14 uncapped groups and up to 0.0028 for the worst quarter (recheck). The pooled 0.0018 is not one SD and is not used.
- Calvin's `agentic-curriculum` groups at 1.0e19 to 1.2e19 (2 to 6 seeds of one schedule) log only train and eval loss, so they do not enter the table.

At assumed SDs of 0.001 to 0.002, a 0.002 Uncheatable gap needs 6 to 17 seeds per arm and a 0.005 gap needs 3 to 4 (Part 19 planning examples). Not in the two scanned projects (`marin`, `marin_moe`): 3 or more seeds of one mixture at 2e19 to 3e19, seed noise of OBE Easy or downstream scores above 3e18 (except the Delphi pairs), and whether mixture effects at 1e19 are larger than this noise. Added December 10 (recheck, not in a repo script): the public project `belay-wn` (#11785), which these scans did not read, holds 4 seeds (3 to 6) of one weight-normalized Belay config at d768, 9.4e18 FLOPs, equal in config except `trainer.seed`: Uncheatable macro BPB SD 0.0010 (3 df, 0.0005 to 0.0036) and Paloma macro loss SD 0.0018. It is inside the range above. Whether `trainer.seed` changes both init and data order there was not checked. The other public projects were checked by run name only. Whether the suggested step meant a larger or compute-optimal model is not known.

**25.2 Seed against rerun.** Data Belay vanilla d512 seeds 0 to 5 were each run with one config on two clusters, 3 days apart. The sample SD of the six paired differences divided by √2 is 0.0037 (5 df) against a full-seed SD of 0.0056; in variance terms the share is 16% to 43% by reference group, with a wide interval. On Calvin's Levanter TPU stack, 7 of 7 same-seed pairs in one region have identical final metrics, and one cross-region pair differs by 0.00025 (recheck). The seven identical pairs do not rule out rerun noise in that region. Part 7A's 72% is a ratio of two arms run with different optimizer kernels (interval about 0.26 to 3.6), not a split of one variance. Part 13's residual may therefore be mostly interaction on the TPU stack; that was not checked.

**25.3 Perplexity against accuracy at one size.** 238 Qwen3 360M/1.6B mixtures (3e18), 28,203 pairs, target = accuracy macro over the 20 kept Part 9 units, 2,000 mixture bootstraps.

| Predictor at Qwen3 | Decision accuracy (95% CI) |
|---|---|
| Uncheatable BPB | 0.702 (0.662 to 0.737) |
| OBE Easy BPB | 0.733 (0.696 to 0.767) |
| QA BPB (25 tasks) | 0.796 (0.767 to 0.823) |

- The noise ceiling is about 0.89, but it is uncertain (0.78 to 0.92 across the target's reliability interval), comes from repeats that change only the data seed, and assumes independent errors, while predictor and target come from one checkpoint. The gap to the ceiling is larger than data-seed noise explains; it is not shown to be all disagreement.
- Main statement: accuracy on 10 random units ranks accuracy on the other 10 at 0.688, and Uncheatable and OBE Easy BPB rank the same half at 0.678 and 0.701 (200 splits). On this swarm, broad BPB ranks a held-out accuracy half about as well as accuracy on other tasks does.
- Part 24 is the preregistered cross-size test of the same question (Llama 160M choosing, Qwen3 360M accuracy as target, fresh mixtures).

**25.4 Hinted masking at H = 1 on Delphi GSM8K** (paper rollouts, `tatsu-lab/hinted-scaling-laws@c0490e53`; percent of 256 problems).

| Rung | Unhinted | Masking by seed (42, 62746, original) | Mean |
|---|---|---|---|
| 3e18 | 0.5 | 1.0, 1.9, 1.2 | 1.4 |
| 9e18 | 0.9 | 8.6, 38.9, 23.6 | 23.7 |
| 2e19 | 1.7 | 42.6, 44.3, 29.2 | 38.7 |
| 3e19 | 1.5 | 43.2, 47.8, 52.6 | 47.9 |
| 1e21 | 2.0 | 79.7, 82.2, 80.7 | 80.9 |

Not tested on mixtures. On this recipe, masking at H = 1 is at the floor at 3e18 and seed-dominated at 9e18: the three-seed SD is 5 to 15 points from 9e18 to 6e20 (same-code pair pooled 9.2 points, 8 df), against a problem-sampling SE of about 2. Llama 160M (1.1e18) and Qwen3 360M (3e18) sit at the floor; Llama 200M/6B (7.2e18 by the swarm's count, 8.6e18 in W&B) sits at the noisiest rung. So a single run per mixture at any swarm size is unlikely to rank mixtures with this score. This is inferred from another recipe.

**25.5 Post-training seed noise in public data.** No public number measures seed or rerun noise in Marin's RL loop. The RL gate's 21 control runs (PR 10740) share one seed and sit in a private W&B project, and the Snowball E6 pair differs in config, so it is not a repeat. One public SFT seed pair exists (logbook #40, Snowball cold-start SFT, seed 0 against seed 1): held-out replay loss moves by 0.005 to 0.015 nats, generative MRCR-65k by 0.023 and single-attempt BFCL-Parity by 0.106. That pair also differs in a resume from step 23 and in eval code commits, and the BFCL seed-1 run lost 7 tasks, so seed and rerun noise are not separated. The logbook says the adoption call "rests on the absence of harm". Calvin's curriculum study has 5 pretraining seeds per arm through one SFT config, but only train loss is public (SD 0.0014 to 0.0035). Seed noise in the RL loop stays unmeasured in public data.

Limits: the scan groups runs by a config fingerprint that leaves out identity and path keys, so a group can mix git commits or resume prefixes without a flag; runs without `throughput/total_gflops` are not seen; duplicate-seed runs were counted as new seeds in two rows (recheck: 857 unique seeds at 6.5e18, 59 at 9.1e18). The Part 18 scan missed the asartran groups because of its name pattern (fixed in `c2f941d`).

## Part 26: seed noise and MARINER's proposal (December 9 to 10, CPU, $0; corrected after a recheck)

For Calvin. Question (ours, from his public release): MARINER fits 280 single-run swarm designs. How far does seed noise move the proposal and its predicted score? Preregistration `prereg/p26.md` (56a5d45, before any noise draw). Code and results: `p26_surrogate_noise.py`, `results/p26_surrogate_noise.json` (80e6439). The script was committed with the results, not with the preregistration. The first run stopped with an error in the summary step after all 1,200 draws were saved; the summary was recomputed from the saved draws. Post hoc checks, not blind: `prereg/p26b.md` (bfd2083, before they ran), `p26_posthoc.py`, `results/p26_posthoc.json` (05c7311). A recheck corrected the first write-up; items marked "post hoc" were not preregistered.

### 26.1 Answer

Reading (post hoc; the preregistered label is in the next paragraph and differs on Uncheatable): I would use one run per mixture to propose candidates at this swarm size and verify their gains separately. Seed noise moves it by about 6% to 8% of the mixture mass. The surrogate prices that move at about 0.0004 BPB at the median and 0.0006 to 0.0009 BPB at the 95th percentile on Uncheatable, which is below what three trained runs per arm can resolve (0.0018, Part 27). Calvin's trained variants agree: none of those within TV 0.10 of a released proposal (3 on Uncheatable, 17 on OBE Easy) is separated from it. The predicted score is less stable than the proposal (SD 0.0015 under one more draw of noise), and on Uncheatable noisy refits shift it up by about 0.002, about half of which comes from one boundary rule on one task. Seed noise is a small part of the fit's error: Calvin's out-of-fold RMSE is 9 (Uncheatable) and 5 (OBE Easy) repeat SDs (`fits_learning_curves`). Repeats and a noise-weighted fit were not tested; Calvin's center controls have similar SDs at the mixtures with repeats. These controls cannot establish how weighting would affect the fit.

The preregistered label stands as fixed: on Uncheatable the point rule gives "repeats or a noise-aware fit" (level B Q95 1.09 seed SDs, 95% interval 0.85 to 1.35; 12 of 200 draws above 1 SD), and the interval crosses the 1 SD line. A second design with a known truth (post hoc, 200 swarms) gives 0.72 to 0.73 SD, "borderline" by the same thresholds. On OBE Easy level B gives 0.67 SD ("borderline") and the known-truth design 0.45 to 0.47 SD ("single runs enough"). Read the two designs as a range: 0.72 to 1.09 SD on Uncheatable (0.0006 to 0.0009 BPB) and 0.45 to 0.67 SD on OBE Easy (0.0017 to 0.0025 BPB).

### 26.2 Setup

Calvin's own MARINER code (`lib/mariner`, marin-community/marin at e79d5aa, branch `calvin/mariner-release`), copied without pandas and scikit-learn. Gate before any draw: the refit reproduces his released parameters within his test tolerances (all discrete parameters equal; nu within 3.4e-6, phi within 7.6e-7, in-sample predictions within 1.3e-7). It also reproduces both trained proposals block for block. Post hoc, his original `fit_objective` and `propose` (release files copied unchanged under Apache-2.0 to `third_party/mariner_e79d5aa/`) and the port give identical parameters, predictions and proposals on his data and on level B draws 0 to 7 (Uncheatable) and 0 to 3 (OBE Easy): every gap is exactly 0, and the port reproduces the stored TV and cross-regret of those draws exactly. A refit of every stored draw reproduces its stored predictions exactly (1,200 of 1,200).

Noise: per-run task noise with the covariance of the proportional repeats (11 runs Uncheatable, 10 OBE Easy; objective SD 0.00087 and 0.00377). Level B decides. It adds sqrt(2) times that noise to Calvin's data, so the data differ from his as two independent swarms differ. This is a re-run only to first order: the refit data hold three times the noise variance of a real swarm (his own draw plus two more). Level A adds 1 times the noise. Level C scales the noise to the ladder trainer-seed SD (0.00132, 0.00424) times sqrt(2) and reports in that SD. 200 refits per level and objective, 1,200 in total, 0 failures.

Cross-regret: the mean of (a) how much worse Calvin's fit scores the new proposal and (b) how much worse the new fit scores Calvin's proposal. Both are surrogate scores. No mixture was trained.

### 26.3 Result (level B)

| | Uncheatable | OBE Easy |
|---|---|---|
| Seed SD (one run) | 0.00087 | 0.00377 |
| Cross-regret median | 0.00039 (0.45 SD) | 0.0016 (0.43 SD) |
| Cross-regret Q95 | 0.00095 (1.09 SD; 95% CI 0.85 to 1.35 SD) | 0.0025 (0.67 SD; 0.63 to 0.72) |
| Proposal label (preregistered point rule) | repeats or noise-aware fit (12 of 200 draws above 1 SD; interval crosses 1) | borderline (0 of 200 above 1 SD) |
| TV to Calvin's proposal, median | 0.063 | 0.079 |
| Share of draws with TV <= 0.10 | 0.94 (stable) | 0.94 (stable) |
| SD of predicted score of own proposal | 0.0020 (2.3 SD, unstable) | 0.0032 (0.84 SD, between) |
| For scale: TV Calvin's proposal to Olmix | 0.33 | 0.40 |
| For scale: Calvin's fit, Olmix minus MARINER | 0.031 | 0.059 |

Level A (1 times the noise): Uncheatable Q95 0.61 SD, OBE Easy 0.40 SD. Level C (noise at the ladder trainer-seed SD, reported in that SD): Uncheatable Q95 0.0017 BPB (1.26 ladder SDs) with 64% of draws within TV 0.10; OBE Easy 0.0030 BPB (0.72).

### 26.4 Second design: known truth (post hoc, not blind)

Level B stacks noise on noise. The second design does not. Truth is set to Calvin's fit. Each simulated swarm is the truth at the 280 swarm mixtures plus one draw of level A noise; the port refits it and proposes, and the regret of the proposal is read under the truth. 200 swarms per objective (seed 2026120927), 100 disjoint pairs of swarms for the disagreement of two re-runs, and the level B recipe applied on top of each simulated swarm.

| Single-run SDs: median, Q95 (95% interval), count above 1 SD | Uncheatable | OBE Easy |
|---|---|---|
| Level B on Calvin's data (Part 26, 200 draws) | 0.45, 1.09 (0.85 to 1.35), 12 of 200 | 0.43, 0.67 (0.63 to 0.72), 0 of 200 |
| Level A on Calvin's data (Part 26, 200 draws) | 0.28, 0.61 (0.54 to 0.71), 2 of 200 | 0.25, 0.40 (0.36 to 0.42), 0 of 200 |
| Known truth: regret of one single-run swarm (200) | 0.44, 0.73 (0.65 to 0.77), 0 of 200 | 0.33, 0.45 (0.43 to 0.47), 0 of 200 |
| Known truth: cross-regret of two independent swarms (100 pairs) | 0.38, 0.72 (0.67 to 0.87), 2 of 100 | 0.28, 0.47 (0.40 to 0.54), 0 of 100 |
| Known truth: level B recipe on a simulated swarm (200) | 0.44, 0.99 (0.82 to 1.17), 10 of 200 | 0.36, 0.55 (0.51 to 0.64), 0 of 200 |
| Known truth: proposals within TV 0.10 of the true optimum | 94% (median TV 0.070) | 99.5% (median TV 0.066) |
| Known truth: pairs within TV 0.10 of each other | 93% (median TV 0.070) | 100% (median TV 0.061) |
| Known truth: SD of the own-proposal prediction | 0.00083 (0.96 SD) | 0.0020 (0.54 SD) |
| Refit of the noise-free truth: regret, TV to the true optimum | 0.24 SD, 0.060 | 0.04 SD, 0.027 |

With the truth known, a single-run swarm loses 0.44 SD at the median and 0.73 SD at the 95th percentile on Uncheatable, and two independent swarms disagree by 0.72 SD at the 95th percentile. By the preregistered thresholds that is "borderline". The level B recipe applied to a simulated swarm reads higher (0.99) than a real pair of swarms (0.72) and close to the 1.09 on Calvin's data, so stacking noise on noise inflates the tail. On OBE Easy the known-truth design gives 0.45 SD (regret) and 0.47 SD (two swarms), "single runs enough" by the same thresholds, and the level B recipe on a simulated swarm reads 0.55, against 0.67 on Calvin's data. The second design has its own artifact: a refit of the noise-free truth does not return the truth (regret 0.24 SD at TV 0.06 on Uncheatable, 0.04 SD at TV 0.03 on OBE Easy), because the floor rule depends on the lowest observed value and on the boundary rule below. Its regrets include that offset. Neither design is clean. Together they put the 95th percentile between 0.72 and 1.09 SD on Uncheatable (0.0006 to 0.0009 BPB) and between 0.45 and 0.67 SD on OBE Easy (0.0017 to 0.0025 BPB).

### 26.5 Reading

1. The proposal stays near Calvin's. A simulated re-run moves about 6% to 8% of the mixture mass, and 94% of draws stay within TV 0.10. Olmix sits 0.33 to 0.40 away. With the truth known, 94% (Uncheatable) and 99.5% (OBE Easy) of single-run proposals are within TV 0.10 of the true optimum. Calvin's trained runs agree: the variants within TV 0.10 of a released proposal (3 on Uncheatable, 17 on OBE Easy) have trained gaps of +0.0001 to +0.0007 and -0.0065 to +0.0057, and none is separated from it (Part 27 calls).
2. The cost of the move is small. On Uncheatable the median draw costs 0.0004 BPB (0.45 seed SD) and the 95th percentile 0.00095 BPB (1.09 SD; interval 0.85 to 1.35; 12 of 200 draws above 1 SD). The preregistered point rule gives the label "repeats or a noise-aware fit", but the result sits on the line, the known-truth design gives 0.72 SD, and neither remedy was tested. These are surrogate scores, not trained losses. 0.00095 BPB is about 1/33 of the MARINER to Olmix gap under the same fit and half of what three trained runs per arm can resolve (0.0018, Part 27). On OBE Easy the 95th percentile is 0.67 SD (borderline) on Calvin's data and 0.45 to 0.47 SD with the truth known.
3. The predicted score is the least stable output. With one more draw of noise (level A) the predicted score of the proposal has an SD of 0.0015, 1.7 times one run's seed SD; at level B it is 0.0020. With the truth known it is 0.00083 (0.96 SD) on Uncheatable and 0.0020 (0.54 SD) on OBE Easy. The refits also predict a higher score for Calvin's proposal than his fit does (+0.0016 at level A, +0.0022 at level B, Uncheatable). About half of that shift comes from one boundary rule. The floor depth nu of `arxiv_computer_science` is 4.87 in his fit, just under the 5.02 cut at which the rule sets it to 1.5; the inner-CV profile is flat from 4 to 6, and 53% to 58% of noisy refits cross the cut. A single trained run of the proposal (trainer-seed SD 0.0011, Part 27) checks the prediction more exactly than the fit can state it.

### 26.6 Where the noise enters the fit (post hoc, per-draw fit parameters)

The floor depth nu is the parameter that moves under noise. The released fit sets nu per task by a bounded search on log nu in [1, 6] of the inner-CV error. When the search ends within 10% of the log upper bound (nu at or above 6^0.9 = 5.02), a boundary rule sets nu to the default 1.5 (`FLAT_PROFILE_FRACTION = 0.1` in `fit.py`; the docstring calls the default "a conservative default chosen on development data, not a curvature test"). For a task whose search ends near the cut, the rule makes nu a switch. This describes how the released fit responds to simulated noise. No other rule was run, and this study does not propose one.

- Uncheatable. In the released fit 4 of 7 tasks are at the default (their search ends at 5.93 to 5.95), `github_cpp` and `github_python` are at 2.00 and 2.70, and `arxiv_computer_science` (objective weight 0.146) is at 4.87, just under the cut. Its inner-CV profile is flat at the top: RMSE 0.00617 at nu 4, 0.00613 at 4.87 and at 5.02, 0.00617 at 6. At the default 1.5 it is 0.00848, 38% higher. So the noise decides on which side of the cut the search ends. Over the 600 stored draws the task is set to the default in 53% (A), 58% (B) and 52% (C) of refits; `github_cpp` and `github_python` never are.
- A reset raises that task's floor by about 0.028 BPB and adds about +0.0017 to the predicted objective at Calvin's proposal. Refits with a reset predict +0.0023 (A) and +0.0031 (B) for his proposal; refits without one predict +0.0008 and +0.0011. The task's mean contribution (+0.0010 at A and at B) is about half of the mean shift (+0.0016 and +0.0022).
- The rest is spread over tasks. In refits that keep the deep floor the prediction still rises in 70% (A) and 79% (B) of draws. The next largest part is `github_cpp` (mean +0.0007 at level B; its nu falls below his 2.00 in 78% of level B refits; correlation of its contribution with the shift 0.67).
- The switch also moves the label: at level B the 95th percentile of cross-regret is 0.89 SD over the 84 draws that keep the deep floor and 1.12 SD over the 116 that reset it; 8 of the 12 draws above 1 SD are resets.
- The spread of the predicted score is not only the switch: inside each group its SD is still 1.2 to 1.7 seed SDs at level A and 1.9 to 2.2 at level B.
- In the known-truth design the same task is at the default in 90% of refits, and in the refit of the noise-free truth.
- OBE Easy. The rule acts on more tasks and matters less. Calvin's fit has 6 of 51 tasks at the default and 3 more whose search ends at 4.2 to 4.5. At level B, 9 tasks that are not at the default in his fit go to it in 8% to 72% of refits and 16 more in 0.5% to 5% (most often `basic_skills_pattern`, `codex_humaneval`, `basic_skills_string_operations` and `mt_mbpp_haskell`), and 3 that are at the default leave it in 44% to 93% (`basic_skills_common_knowledge`, `basic_skills_logical_reasoning`, `csqa`; the other 3 in 1% to 14%). The predicted score of his proposal rises by +0.0015 (0.39 seed SD, in 71% of draws), much less than on Uncheatable in seed-SD units (2.6). The largest task contribution is `basic_skills_string_operations` (+0.0022 at level B, positive in 94% of draws), about the same whether or not its nu is reset; code tasks (`mt_mbpp_rust` -0.0012, `mt_mbpp_haskell` +0.0008, `mt_mbpp_scala` and `mt_mbpp_bash` -0.0005) move both ways. No single boundary case explains the OBE Easy shift.

The arXiv CS case can be checked in a minute from `fits_task_parameters` and one call of `search_nu`.

### 26.7 Post hoc (not preregistered)

- The noisy refits predict a higher score for Calvin's proposal than his fit does: +0.0016 at level A and +0.0022 at level B (86% and 91% of draws); +0.0015 on OBE Easy. This is not evidence that his prediction is optimistic. The added noise has mean zero and his own draw stays in the data, so the shift shows how the fit's rules respond to more noise, not how far his prediction is from the truth. On Uncheatable about half of it is the boundary rule on `arxiv_computer_science` (26.6); the largest part of the rest is the floor of `github_cpp`. The known-truth design agrees on Uncheatable: there the refit of the noise-free truth already predicts +0.0019 at the true optimum, and noisy refits predict +0.0020 (99.5% of swarms), while the truth at each refit's own proposal is below its prediction (by 0.0012 on average). On OBE Easy the sign of the last number differs: the truth at each noisy refit's own proposal is above its prediction by 0.0015 on average (80% of swarms), while the refit of the noise-free truth is 0.0026 the other way, so in this design noise makes the OBE Easy fit's prediction for its own proposal optimistic. His own files hold the direct evidence: for the mixtures that the released MARINER surrogate proposed and that were trained (the released proposals and the KL series), the trained mean is above the proposal's own prediction for all 9 (Uncheatable, median +0.0041) and all 10 (OBE Easy, median +0.0075); for the released proposals the gaps are +0.0014 and +0.0047. Over all MARINER-family variants, each with its own surrogate, the counts are 15 of 19 and 23 of 30.
- On OBE Easy, noise moves weight off `dolmino/synth_qa` in a consistent direction: 0.161 in Calvin's proposal, 0.119 mean over draws. The move is 3.9 SDs of the draw spread in one direction, so it is a shift of the noisier fit, not scatter. Pairs of level A draws are closer to each other (median TV 0.062) than level B draws are to Calvin's proposal (0.079). On Uncheatable the largest moves are `cc/literature_high`, `dolmino/common_crawl_hq` and `dolmino/olmocr_pdfs_hq` (SD 0.02 each).
- TV and cross-regret correlate at 0.85 to 0.89.

### 26.8 Limits

- Noise is taken as equal at every mixture. Calvin's `heldout` center controls support that for the middle of the simplex: 20 data-seed repeats at each of two other mixtures give objective SDs of 0.00104 and 0.00109 (Uncheatable) and 0.00375 and 0.00340 (OBE Easy), against 0.00091 and 0.00377 at the proportional mixture (the two additional mixtures share 20 data seeds). The 39 single-bucket removals and other extreme designs have no repeats; his June logbook found mixture-dependent noise at the extremes of the two-bucket StarCoder panel.
- The swarm varies only the data seed (trainer seed 0 in all 290 runs, 290 distinct data seeds), so levels A and B match a re-run with new data seeds. Level C uses the ladder's trainer-seed SD as a larger noise scale; it is not a full-seed SD.
- The noise is added to data that already carry one draw, so a level B refit sees three times the noise variance of a real swarm. The second design (26.4) avoids that, but has its own artifact (a refit of the noise-free truth already has a regret of 0.24 SD on Uncheatable), so the two designs are read as a range.
- The surrogate scores its own proposals. No new mixture was trained, so the true loss of the moved proposals is not known.
- This measures seed-noise sensitivity only. The fit's in-sample misfit (objective RMSE 0.0048 and 0.018) and design variability (Calvin's learning curves) are larger and separate.
- Only the main Qwen3 swarm and the unconstrained MARINER proposal were tested. The noise is Gaussian.
- The second design and the per-draw fit parameters are post hoc and not blind: a second pass ran a smaller version first.

### 26.9 What Calvin's files already show

- Repeat SD and SNR per task (`fits_reliability`).
- Design-subsample variability of the proposals (`fits_learning_curves`).
- Three trained runs of each MARINER proposal (`validation_3e18`).
- 40 data-seed repeats at two more mixtures (`heldout`, `proposal_method = center_control`).
- RMSE over repeat SD, selection optimism and regret at 1 for every swarm size (`fits_learning_curves`: `rmse_over_repeat_sd`, `selection_optimism`, `regret_at_1`). At the full swarm his out-of-fold RMSE is 8.9 (Uncheatable) and 5.3 (OBE Easy) repeat SDs, so seed noise is 1% to 4% of the out-of-fold error variance.
- No release file refits MARINER under seed noise.
- His June 2026 logbook (`mixture-noise-readiness-modeling.md`, branch `calvin/swarm-olmo3-regmix-test`) discusses noise-aware objectives and winner's curse for earlier surrogates.
- His research branch has noise work for other surrogates and panels: `evaluate_fresh_seed_gain_20260816.py` (winner's curse on a single-seed panel), `analyze_heldout_band_noise_intervals_20260929.py` (noise intervals for rank accuracy), `diagnose_tpp40_noise_leverage_20261015.py`, `benchmark_noise_aware_rpl_heads_20260815.py`, `joint_floor_stability_20260908.py`, and `validate_mariner_refit_robustness_20260917.py` (repeated cross-validation and regularization sensitivity, not seed noise). None refits the released MARINER under seed noise.

## Part 27: seed-noise audit of MARINER's 3e18 validation runs (December 9, CPU, $0; corrected after a recheck)

For Calvin. Preregistration `prereg/p27.md` (2f618fa). Script and output: `p27_validation_audit.py`, `results/p27_validation_audit.json` (50522cc). Post hoc checks: `p27_posthoc.py`, `results/p27_posthoc.json`, public W&B tags cached in `results/p27_wandb_tags.json` (a3df9b1). Items marked "post hoc" were not preregistered. A recheck corrected the first write-up: the "same-seed reruns are not deterministic" section was wrong (the reruns changed TPU type and code version), "beats every baseline" counted arms, not methods, and "about 7 seeds per arm" used example gaps larger than the real ones.

### 27.1 Takeaway

At 3e18 the released MARINER proposal has lower observed BPB than every trained baseline arm on its own objective. The primary tests distinguish 27 of 27 baseline arms on Uncheatable and 29 of 30 on OBE Easy after Holm correction (pooled SD 0.0011 and 0.0041 BPB, 39 mixtures, nominal 77 df). The arms are six and seven methods; most are Olmix cells. The closest are spline on Uncheatable (+0.0032, t = 3.5) and RegMix's argmin-center proposal on OBE Easy (+0.0049, t = 1.4, not separated; that mixture is also 0.011 lower on Uncheatable). 10 of 18 Uncheatable variants and 24 of 29 OBE Easy variants are not separated from the released proposal. That describes the design more than the variants: most have one run, and a one-run arm is separated only above about 0.004 (Uncheatable) or 0.015 (OBE Easy). Their median gap is 0.0007 and 0.0024, which would need more than 40 seeds per arm (post hoc). Every "separated" call is conditional on the one data seed; with a data-seed term added, spline and quadratic become close calls on Uncheatable and spline on OBE Easy (post hoc).

### 27.2 Scope

- Data: `Calvin-Xu/mariner-data`, `validation_3e18` (218 runs, hash checked against MANIFEST commit e23a974). Qwen3 360M/1.6B at 3e18 FLOPs only.
- Yardstick: 39 mixtures with 2 to 4 runs (116 runs, 77 df). Each mixture has one data seed. Most repeats vary the trainer seed. Five pairs instead repeat the same trainer seed on different hardware and code. The pooled SD omits variation across data seeds, and the five pairs include other sources of variation. It need not bound the full seed SD. 45 of the 218 runs (all of `olmix_cap_kl_sweep` and `per_bucket_threshold`) ran on v5p-8 TPUs with per-device parallelism 32; 170 ran on v6e-8 with 16; the three UniMax-8 runs have no TPU tag (W&B tags, post hoc). Five yardstick groups hold one run of each type.
- Test: difference of arm means, SE from the pooled SD and the real run counts, t with 77 df, two-sided, Holm at 0.05 inside each family. Primary: each family on its own objective.

### 27.3 Yardstick

| Metric | Pooled SD | 95% interval | df | Group SD at 10%, 50%, 90% |
|---|---|---|---|---|
| Uncheatable BPB | 0.00114 | 0.00098 to 0.00135 | 77 | 0.00051, 0.00110, 0.00147 |
| OBE Easy BPB | 0.00412 | 0.00356 to 0.00489 | 77 | 0.00134, 0.00308, 0.00581 |

Variance does not differ detectably across mixtures (Bartlett p = 0.94 and 0.29), so no tiers. Group SD does not rise with group mean (Spearman 0.06 and -0.06, post hoc). The Brown-Forsythe test that the preregistration names gives p = 1.00 and 0.99, but with 2 to 4 runs per group it cannot reject. Calvin's `heldout` center controls agree: 20 data-seed repeats at each of two other mixtures give 0.00104 and 0.00109 (Uncheatable) and 0.0038 and 0.0034 (OBE Easy), against 0.00091 and 0.0038 at the proportional mixture (post hoc, shared seeds). Descriptive strata: on OBE Easy the SD is 0.0046 in groups proposed for Uncheatable (35 df) and 0.0036 in groups proposed for OBE Easy (40 df); the two strata also differ in data seed.

On Uncheatable the trainer seed has an effect that all mixtures share: seed 1 is about 0.001 BPB lower than seeds 0 and 2 at both data seeds (two-way F = 6.3, p = 0.005 over 16 mixtures; F = 18.7, p = 3e-6 over 18), and Calvin's 4 by 2 seed grid shows the same sign (seed 1 lower than seed 0 by 0.0012 and 0.0008). It holds in the groups that ran on one TPU type (F = 4.1, p = 0.03; F = 19.6). It is about a third of the within-mixture variance (36%). Where arms share trainer seeds it cancels, and the SD that matters is 0.00088 (64 df) in place of 0.00110. No call changes: `add` goes from t = 1.9 to t = 2.5 and still fails Holm (p = 0.16). OBE Easy shows no such effect (p = 0.18 and 0.61). Every one-run arm (102) uses trainer seed 0 and is compared with a three-seed mean, which adds about +0.0002 to +0.0004 to its Uncheatable gap. (Post hoc, not preregistered.)

**Calvin's center controls (post hoc).**

`heldout`, `proposal_method = center_control`: two mixtures (`mix_db1d7fb7016cd2c7`, proposed for Uncheatable, and `mix_a1dd74a99c5a447b`, proposed for OBE Easy), each trained at the same 20 data seeds with trainer seed 0. Neither this part nor Part 26 used them before.

| | Uncheatable | OBE Easy |
|---|---|---|
| Data-seed SD, `mix_db1d7fb7016cd2c7` (20 runs) | 0.00104 | 0.00375 |
| Data-seed SD, `mix_a1dd74a99c5a447b` (20 runs) | 0.00109 | 0.00340 |
| Data-seed SD, proportional repeats (10 runs) | 0.00091 | 0.00377 |
| Pooled (nominal 47 df) with independence-based 95% interval | 0.00104 (0.00086 to 0.00130) | 0.00362 (0.00301 to 0.00453) |
| Bartlett across the three mixtures | p = 0.84 | p = 0.90 |
| Correlation of the two center controls across the 20 shared data seeds | r = 0.63 (p = 0.003) | r = -0.09 |
| SD of the difference between the two mixtures at one data seed | 0.00092 (0.00150 if not shared) | 0.0053 (0.0051 if not shared) |

So data-seed noise alone is about as large as trainer-seed noise alone. The three mixtures are 0.21 to 0.38 TV apart and give similar SD estimates. The shared seeds violate the independence assumption of the Bartlett tests and pooled intervals. Pairing removes about 60% of the variance of a difference on Uncheatable in these two mixtures. OBE Easy shows no reduction here. A post hoc Pitman-Morgan test on the 20 matched seeds gives first-to-second SD ratios of 0.96 (95% interval 0.66 to 1.40, p = 0.815) and 1.10 (0.69 to 1.77, p = 0.682) respectively. These intervals invert the test on normal pairs and include substantial differences (`p27_posthoc.json`, `center_controls`).

### 27.4 Seeds per arm (two-sample t, two-sided 0.05, power 0.8; Part 25 rule)

| Metric | Gap | Seeds per arm | At the SD interval ends |
|---|---|---|---|
| Uncheatable | 0.001 | 22 | 17 to 30 |
| Uncheatable | 0.002 | 7 | 5 to 9 |
| Uncheatable | 0.005 | 3 | 3 to 3 |
| OBE Easy | 0.005 | 12 | 10 to 17 |
| OBE Easy | 0.01 | 4 | 4 to 5 |

Smallest gap that is significant (critical) and that has 80% power:

| Runs | Uncheatable critical, power 0.8 | OBE Easy critical, power 0.8 |
|---|---|---|
| 1 against 1 | 0.0032, 0.0046 | 0.0116, 0.0165 |
| 1 against 3 | 0.0026, 0.0037 | 0.0095, 0.0135 |
| 3 against 3 | 0.0018, 0.0026 | 0.0067, 0.0095 |

The gaps 0.002 and 0.005 are the preregistered examples. The gaps that the variants show are mostly smaller. Same rule, post hoc:

| Case | Uncheatable | OBE Easy |
|---|---|---|
| Example gaps 0.002 and 0.005, per arm | 7 | 12 |
| Median gap of the unseparated variants (0.0007 and 0.0024), per arm | 42 | 48 |
| Example gaps, Bonferroni over the family (18 and 29) | 12 | 24 |
| Example gaps, released arm kept at its 3 runs: runs of the other arm | 20 | not reachable |
| Example gaps, full-seed variance 1.65 (Uncheatable) and 1.84 (OBE Easy) times larger | 10 | 21 |
| Gap 0.001 (Uncheatable) and 0.005 (OBE Easy), arms paired by trainer seed against unpaired | 15 against 21 | 14 against 13 (no gain) |

"Per arm" means both arms. Adding runs to a variant alone does not reach 80% power for a 0.005 OBE Easy gap while the released proposal has 3 runs. The honest reading is not "run 7 seeds" but "most of these variants differ from the released proposal by less than this design, or any affordable design, can resolve".

### 27.5 Comparisons (primary families)

| Family | Metric | Arms | Separated | Not separated |
|---|---|---|---|---|
| Released Uncheatable proposal against baselines | Uncheatable | 27 | 27 (all: released lower) | 0 |
| Released OBE Easy proposal against baselines | OBE Easy | 30 | 29 (all: released lower) | 1 |
| Uncheatable variants against released | Uncheatable | 18 | 8 (all: released lower) | 10 |
| OBE Easy variants against released | OBE Easy | 29 | 5 (all: released lower) | 24 |

The arms are mixtures, not methods: 20 (Uncheatable) and 22 (OBE Easy) of them are Olmix cap and KL cells. The others are RegMix (tuned, argmin-center and released endpoint), quadratic, spline, KRR, UniMax-8 and the best swarm run (OBE Easy only). 15 and 19 of the baseline arms have one run. Every baseline arm except UniMax-8 and the best swarm run shares the released proposal's data seed. These are Calvin's own fits and tunings of each baseline on Calvin's swarm, trained once or three times at 3e18, and scored on the two objectives that MARINER was fitted to. The audit cannot say if a baseline was tuned as well as MARINER.

- Uncheatable baselines, closest arm per method (d, t): spline +0.0032 (3.5, 3 against 3 runs), quadratic +0.0038 (4.1), RegMix argmin-center +0.0050 (5.4), Olmix best cell +0.0133 (10.1, one run), KRR +0.0214, UniMax-8 +0.0389. All separated.
- OBE Easy baselines, closest arm per method: RegMix's argmin-center proposal (`rgx_t9_argmin_center_cap12`, 3 runs) +0.0049 (t = 1.4, Holm p = 0.15, 95% interval -0.0018 to +0.0115): not separated. Then spline +0.0125 (3.7), Olmix best cell +0.0152 (4.5), KRR +0.0158 (4.7), quadratic +0.0228, best swarm run +0.0387, UniMax-8 +0.0654, all separated.
- Uncheatable variants separated (all higher than released): KL 0.025 and above, `kf` and `kfk05`. Not separated: `bl`, `pbt`, `cvx`, `add`, the three `cwspu` kappa variants, `kff`, and KL 0.005 and 0.01. Largest gap among them: KL 0.01, +0.0024 with 1 run; the largest with 3 runs is `add`, +0.0018. All 10 have a 95% interval inside 0.005 BPB of the released proposal. The KL gap rises with every step from 0.005 to 0.5 (+0.0005, +0.0024, +0.0075, +0.0114, +0.0148, +0.0167, +0.0233, +0.0322; Spearman 1.0, exact p = 5e-5, post hoc), so the two unseparated KL values are the low end of a trend, not evidence that small KL is free.
- OBE Easy variants separated (all higher than released): KL 0.05, 0.1, 0.2 and 0.5 at cap 8, and `kfk05_cap08`. Not separated: 24, including the other MARINER proposal at cap 6 (`lwspu_t9_snc_cap06`, -0.0020, 3 runs), `pbt` and `cvx` (-0.0019 to -0.0020, 3 runs) and `add` (+0.0028, 3 runs). Ten variants have a lower point estimate than the released proposal (to -0.0065, `lwspu_t9_kf_cap06`, one run); none is separated. A one-run arm is separated after Holm only above about 0.015 BPB, so this family cannot rank the variants. Two unseparated variants have an unadjusted p below 0.05 (KL 0.075, +0.0099; `kfk05_cap06`, +0.0121). All 24 have a 95% interval inside 0.022 BPB of the released proposal. The KL gap rises with KL (Spearman 0.90, exact p = 0.005 over the 8 KL variants, post hoc).
- Link to Part 26 (post hoc): the variants within TV 0.10 of the released proposal (3 on Uncheatable, 17 on OBE Easy) have trained gaps of +0.0001 to +0.0007 and -0.0065 to +0.0057, and none is separated. Over all variants the trained gap rises with TV (Spearman 0.89 and 0.69). So Calvin's trained runs agree with Part 26's surrogate result that moves of TV 0.10 or less cost less than this design can see.

Secondary families (the other metric): the released OBE Easy proposal is higher on Uncheatable than Olmix KL 0.005 cap 5 (-0.0023) and than RegMix's argmin-center proposal (-0.0113), both separated. For the Olmix cell that is a trade between objectives: the released proposal is 0.0152 lower on OBE Easy. For RegMix argmin-center no trade is shown: it is not separated from the released proposal on OBE Easy and is 0.0113 lower on Uncheatable. The released Uncheatable proposal is not separated on OBE Easy from spline and KRR.

Sensitivity (counts of separated arms in the primary families, 27/29/8/5 above): collapsing the five cross-hardware reruns (72 df) gives 27/29/8/4. For the OBE Easy variant `lwspu_t9_kl0p05_cap08`, the Holm-adjusted p rises from 0.049 to 0.057. The gap stays at 0.0152 BPB. Only the estimated uncertainty changes. The 90% group SD as yardstick (0.00147, 0.00581) gives 27/29/8/3. The baseline calls do not move. With a data-seed term added to both arms (SD 0.00104 and 0.0036 per run, from Calvin's center controls and proportional repeats; post hoc): Uncheatable stays at 27 of 27 if data-seed effects are as correlated across mixtures as in the center controls (r = 0.63), and falls to 25 of 27 if they are independent (spline t = 1.9, quadratic t = 2.2). OBE Easy falls to 28 of 30 (spline t = 2.0), and to 26 of 30 with the proportional-repeat SD of 0.0038 (Olmix KL 0.005 cap 5 and KRR at t = 2.4 and 2.5).

### 27.6 Exploratory: the same seeds on another TPU type and code version give another result

Five Olmix proposals were trained twice with the same mixture, data seed and trainer seed (`matched_olmix`, Sep 9, and `olmix_cap_kl_sweep`, Sep 27). The W&B tags show that the launches differ in hardware: v6e-8 in us-east5-b with per-device parallelism 16, against v5p-8 in us-east5-a with 32. No other set training value differs in the logged configs. The config schema does differ: the reruns log one field that the originals do not (`train_component_shuffle_keys`, null), and the originals log one that the reruns do not (`save_xla_dumps`, false). So the code version also changed between the launches, and the logs cannot separate hardware from code. The pairs differ by up to 0.0017 Uncheatable and 0.0075 OBE Easy BPB. The root mean square of the five differences divided by sqrt(2) is 0.00076 and 0.0026 (exploratory). Interpreting this as a per-run SD assumes no systematic shift and independent, equally variable run errors. Squaring these values and dividing by the pooled variances gives 0.45 and 0.39. The nominal 95% intervals of 0.16 to 2.7 and 0.14 to 2.4 (F with 5 and 77 df) ignore that the five pairs also enter the pool. This is not nondeterminism of one configuration. On this stack, same-seed runs inside one region gave identical final metrics in 7 of 7 pairs (Part 25.2). The practical reading: a run on another TPU type, or from another code version, is not seed-matched, even with equal seeds. 45 of the 218 runs are of that kind (all of `olmix_cap_kl_sweep` and `per_bucket_threshold`). They hold v5p-8 runs in 18 of the 27 Uncheatable and 21 of the 30 OBE Easy baseline arms, all Olmix cells with gaps of 0.013 or more, so no baseline call changes. Among variants only `pbt` ran on v5p-8 (3 runs per objective, +0.0001 and -0.0020, not separated). Both released proposals ran on v6e-8. The mean difference across the five mixed groups is imprecise (+0.0004 Uncheatable, t = 0.7). Pooling within mixture and TPU type gives similar SDs (0.00114 and 0.0042, 72 df).

### 27.7 Limits

- Trainer seed only. Data seed alone gives about the same SD (0.00104 and 0.0036, nominal 47 df, from Calvin's 40 center-control runs and the proportional repeats). Calvin's 4 by 2 seed grid at this recipe (`delphi_3e18_seed_replicates_20261023`, 16 runs, Uncheatable only) gives a full-seed SD of 0.0011, and a full-seed variance 1.6 times its trainer-only variance (1.1 and 3.0 by arm). So for arms that do not share seeds the Uncheatable counts rise by a factor between 1 and about 1.8. No run varies both seeds on OBE Easy. (Post hoc. The grid numbers use the paper's byte-weighted Uncheatable objective. 15 of the 16 grid runs ran on v5p-8 and one on v6e-8; without that run's data seed the factor is 1.4.)
- Both arms of a comparison share one data seed per objective (UniMax-8 and the best swarm run do not). The effect of that data seed on each mixture is not in the yardstick, and more trainer seeds do not average it out. In Calvin's center controls the SD of the difference between two mixtures at one data seed is 0.0009 on Uncheatable (0.0015 without sharing) and 0.0053 on OBE Easy (no gain from sharing).
- One-run arms take the pooled SD; that assumes the same variance at every mixture, which the tests do not reject but cannot confirm.
- 3e18 and one model size only. No claim about the ladder or 1e21.
- Variant names are Calvin's internal labels; I read only `cvx`, `add`, `pbt`, `mk1` from the README. Factorial, subset and path-midpoint runs are out of scope.
- Updated December 20, 2026: the MARINER paper is now public on arXiv (`2612.28402`, December 17), with standalone code at `Calvin-Xu/mariner@a9f9d5c1` (December 18; `model.py` and `optimize.py` are byte-identical to `e79d5aa`, and `fit.py` only factors out `fit_head_at_floor` with identical math) and `Calvin-Xu/mariner-data@b8235fea` (December 18, 41 tables: adds `large_scale.csv`, `fits_harm_curve_selection.parquet`, and `fits_model_predictions.parquet` and expands `fits_learning_curves` and `fits_surrogate_benchmark`; all swarm, `heldout`, `validation_3e18`, `ladder`, and `ladder_accuracy` CSVs are unchanged from `836a894`). `figures_tables.csv` lists the tables built from `validation_3e18`: `tab:ablations`, `tab:a-kl-ablation`, `tab:a-olmix-cap-kl`, `tab:a-baseline-validation`, `tab:a-regmix-argmin`, `tab:a-unimax-cap`, `tab:a-snr-subset` and `tab:a-factorial-predictions`. I do not know which rows they show or what they claim.
- Not blind: an earlier feasibility pass had approximate counts before the prereg. Its counts differ a little from these (it had all baselines separated and 21 of 28 OBE Easy variants not separated).

## Part 28: Qwen3 360M accuracy against BPB, ranking Llama 200M/6B accuracy (December 10, GPU, $343.12)

Protocol Part 28 (`9c4a31c`, seen dry run `c89dab6`, Amendment 28.A `b922e12`), committed before any pod and before any fresh Llama 200M/6B accuracy existed. `p28_analysis.py`, `results/p28_analysis.json`, `results/p28_units.json`. The pod scripts are not in this repository; `pod/p28/excluded.txt` is, and it is empty, as `results/p28_analysis.json` records. This part tests P1 one size step above Part 24: Qwen3 360M/1.6B (3e18 FLOPs, Calvin's main swarm) decides, and the target is Llama 200M/6B accuracy (7.2e18 FLOPs, 6B tokens) on 188 mixtures that had never been scored at that size. Predictor and target use task halves that share no problems, over all 3,432 splits of the 14 task groups into 7 and 7 (unbalanced in unit count: 7/13, 8/12, or 9/11 of the 20 units; 0 of 3,432 are 10 and 10).

**No difference outside the interval, and every disjoint Qwen3 predictor is near chance for this swarm pair.** Qwen3 accuracy on one half of the tasks ranks Llama 200M/6B accuracy on the other half at 0.531. Qwen3 Uncheatable BPB ranks it at 0.534. D = -0.0025 (95% interval -0.041 to 0.039; full width 0.0795, rule 0.1). Both A intervals include 0.5, so neither score is shown to transfer at this step. The target's own other half ranks it at 0.672, so the target itself carries signal.

| Qwen3 360M predictor of Llama 200M/6B accuracy, half B | A (95% interval) | Ceiling | D, accuracy minus this (95% interval) | Registered label |
|---|---|---|---|---|
| Accuracy, half A (new target pair) | 0.531 (0.494 to 0.568) | 0.789 | | |
| Uncheatable BPB (primary) | 0.534 (0.490 to 0.576) | 0.830 | -0.0025 (-0.041 to 0.039) | no difference outside the interval |
| OBE Easy BPB (secondary; partly shares problems) | 0.529 (0.487 to 0.570) | 0.828 | 0.002 (-0.033 to 0.038) | no difference outside the interval |
| Same-skill BPB, half A tasks (secondary) | 0.509 (0.470 to 0.547) | 0.822 | 0.022 (0.0005 to 0.043) | accuracy ranks better (lower end at the boundary) |
| Accuracy, half B (shares problems with the target) | 0.607 (0.574 to 0.641) | 0.789 | 0.073 (0.036 to 0.114) against Uncheatable | accuracy ranks better |
| Task BPB, half B (shares problems with the target) | 0.553 (0.516 to 0.589) | 0.823 | 0.054 (0.032 to 0.075), half-B accuracy minus this | accuracy ranks better |
| Llama 200M/6B's own accuracy, half A (benchmark) | 0.672 (0.637 to 0.703) | 0.762 | | |

Llama 160M block (183 mixtures; it shares the model family and each mixture's data seed with the target): accuracy 0.594, Uncheatable BPB 0.577, same-skill BPB 0.575; D = 0.017 (-0.030 to 0.062) and 0.019 (-0.005 to 0.045), both "no difference outside the interval".

- Run: 188 of 188 fresh mixtures scored, prefix 188, nothing missing or excluded, no rerun pod needed. 7 Secure Cloud H100 pods, 78.16 pod-hours, $343.12 from the RunPod audit log (cap $450). All 7 sentinels pass 28.11: 68,830 of 68,830 instances matched, identical token counts, 1,375 to 1,654 s (limit 1,790). All 195 outputs (188 mixtures and 7 sentinels) have the official scorer, no errors, one task list and one run configuration once the model path and hash are removed (vLLM, BF16, memory 0.85, chunk 2,048); the 195 harness logs show no traceback or error line.
- Forecasts written before data: width at most 0.1 (0.8) and "no difference outside the interval" (0.5) came true; same-task accuracy above Uncheatable (0.9) came true. Same-skill BPB at least as good as accuracy (0.6) is false by the registered label. L block accuracy better (0.5): not shown. No forecast covered how low A would be.
- Dry run on the 50 seen mixtures: D = 0.046 (-0.029 to 0.126). The fresh 188 give -0.0025. The seen 50 are the first 50 of the seeded queue, so the gap is sampling variation (0.048, bootstrap SD 0.043).

Recheck (December 10; its scripts are not in this repository): a separate script that did not import `p28_analysis.py` reproduced every A, D, interval, ceiling and split range to 5e-14, and rechecked the set hash, the disjoint splits, all 7 sentinels and the unit counts. The post hoc numbers below are recomputed by `p28_posthoc.py` (output `results/p28_posthoc.json`), which reproduces the final analysis within 1.1e-16. The new accuracy agrees with the public BPB of the same checkpoints (A 0.754; the largest of 1,000 label permutations is 0.605).

Post hoc, not used for any label:
- The primary label never changes: over 40 bootstrap seeds (0 to 39), when any one task group is left out (D from -0.019 to +0.037), at prefix 150, and pooled with the seen 50 (238 mixtures, D 0.008). The same-skill label is fragile: its lower end is at or below 0 in 13 of 40 bootstrap seeds, and it is "no difference" in 5 of the 14 leave-one-group-out runs.
- Near chance is a property of the Qwen3 to Llama 200M/6B step, not of target noise. The target's own Uncheatable BPB ranks its accuracy at 0.647. On the 33% of pairs whose target gap is above 2.8 repeat SDs, Qwen3 accuracy and Uncheatable reach only 0.57 and 0.56, while the target's own half reaches 0.80.
- On the same 183 mixtures, Llama 160M (a larger step in FLOPs and tokens, but the same family and data seed) ranks the target better than Qwen3 does: by 0.059 (accuracy), 0.041 (Uncheatable) and 0.062 (same-skill), each interval above 0. Family and shared data seed are confounded there.
- Qwen3 Uncheatable BPB still ranks Llama 200M/6B Uncheatable BPB at 0.73. The loss of signal is on the accuracy side of this pair.
- The 0.8 ceilings rest on 10 repeats of one mixture; the chi-square range of the repeat variances gives 0.57 to 0.86 for the accuracy ceiling and 0.61 to 0.89 for Uncheatable.
- Task-group weighting and two-way resampling (`p24_p28_group_sensitivity.py`, `results/p24_p28_group_sensitivity.json`): splits with `basic_skills` in predictor A give D = +0.019 against -0.024 when in target B. Weighting the 14 groups equally moves D against Uncheatable to +0.024 (-0.015 to 0.064) and against OBE Easy to +0.038 (-0.0005 to 0.078); dropping `basic_skills` moves D to +0.037 (-0.003 to 0.080) against Uncheatable and +0.054 (0.014 to 0.097) against OBE Easy. Two-way resampling of mixtures and task groups (2,000 draws) widens the primary interval to -0.090 to +0.094 (width 0.184).

**For P1.** Qwen3 360M predicts the ranking of Llama 200M/6B accuracy. The target uses more compute and fewer parameters. The 95% interval for accuracy minus Uncheatable runs from -0.041 to +0.039. Both scores are near chance, compared with 0.62 to 0.64 in Part 24. Neither comparison establishes equivalence. This test covers these QA tasks and model sizes only.

What it says for Calvin: on this target, Qwen3 accuracy on other tasks and Uncheatable BPB gave similar point estimates, and no BPB objective is confirmed either (Uncheatable 0.53, OBE Easy 0.53, same-skill 0.51). Scoring the target's own tasks helps (0.607). The same-skill and same-task BPB rows have the opposite sign from Part 24; neither supports a claim.

Not combined with Part 29: its registered condition (Part 28 also gives "accuracy ranks better") did not hold.

## Part 29: Llama 160M accuracy against BPB, ranking Llama 200M/6B accuracy on Calvin's two-phase swarm (December 10, CPU, $0; provisional, deviations approved after the data)

Preregistration `prereg/p29.md` (`5768960`), committed before any metric value of the swarm was read. `p29_older_swarm.py`, `results/p29_older_swarm.json` (`5715b04`). The values are Calvin's public W&B summaries (`marin-community/marin`), read anonymously after the preregistration commit; the raw pulls are in the git-ignored `local/p29/`, with their sha256 in the JSON. A fresh anonymous pull has different file hashes, because each file stores its pull time, but gives identical values (`p29_posthoc.py`). This part tests P1 on a second data set; Part 28 is the third test. On Calvin's older two-phase swarm `ngd3dm2_qsplit240`, which is not a MARINER swarm, Llama 160M/1.2B decides and Llama 200M/6B accuracy is the target. Calvin's own lm_eval runs scored the final checkpoints at both sizes. Predictor and target use task halves that share no problems.

Deviations, which I approved on December 10 after the data (Amendment 29.B; the prereg line "Deviations: none beyond the Part 24 design" was wrong): (1) a pre-MARINER two-phase swarm that `mariner-data` omits; (2) a Llama 200M/6B target; (3) predictor and target share the model family and each mixture's data seed; (4) Calvin's lm_eval 5-shot `acc`, no config logged, not the OLMo-Eval pin of Parts 9, 24 and 28; (5) 9 tasks in 8 groups, kept by the Part 9 filter's task names and not by its rule; (6) no fresh set and no prefix rule, since every value was public before the study; (7) no repeat at the target, so no noise ceiling; (8) Uncheatable uses MARINER's byte shares on a non-MARINER swarm. The approval came after the data, so this part stays provisional.

**Registered label: accuracy ranks better. The comparator is near chance and the label rests on one task (SciQ, post hoc).** On 238 mixtures (28,203 pairs), Llama 160M accuracy on one half of the tasks ranks Llama 200M/6B accuracy on the other half at 0.542. Llama 160M Uncheatable BPB ranks the same target at 0.495. D = 0.047 (95% interval 0.008 to 0.082; full width 0.074, rule 0.1). The target's own other half ranks it at only 0.569, so the two primary scores lie close to chance even compared with that benchmark. The two sizes share each mixture's data seed, so the registered reading is "accuracy ranks better on a pair that shares the data seed". Part 24's reading does not change. The prereg lets this result count against it only if Part 28, which has no shared seed, also gives "accuracy ranks better". Part 28 gave "no difference outside the interval", so this result does not count against Part 24. Post hoc: without SciQ, D = 0.007 (-0.031 to 0.044) and the target's own halves agree at 0.516 (0.481 to 0.549), which is not above chance.

| Predictor at Llama 160M | A (95% interval) | Accuracy half A minus this row | Label |
|---|---|---|---|
| Accuracy, half A | 0.542 (0.516 to 0.566) | | |
| Uncheatable BPB (primary) | 0.495 (0.461 to 0.529) | +0.047 (0.008 to 0.082) | accuracy ranks better |
| OBE Easy BPB (secondary; partly shares problems) | 0.493 (0.458 to 0.527) | +0.049 (0.013 to 0.082) | accuracy ranks better |
| Same-skill BPB, half A tasks (secondary) | 0.557 (0.528 to 0.586) | -0.015 (-0.043 to 0.012) | no difference outside the interval |
| Llama 200M/6B's own accuracy, half A (benchmark) | 0.569 (0.536 to 0.600) | | |

| Shares problems with the target | A (95% interval) | Accuracy half B minus this row | Label |
|---|---|---|---|
| Accuracy, half B (secondary) | 0.609 (0.586 to 0.633) | | |
| Uncheatable BPB | 0.495 (0.461 to 0.529) | +0.114 (0.077 to 0.150) | accuracy ranks better |
| Same-task BPB, half B | 0.577 (0.547 to 0.607) | +0.032 (0.003 to 0.062) | accuracy ranks better |
| QA BPB, 25 tasks (descriptive) | 0.576 (0.544 to 0.608) | | |
| Accuracy, all 9 tasks (descriptive) | 0.607 (0.576 to 0.635) | | |

- Wording field: "accuracy beats corpus perplexity (Uncheatable), not every BPB". Same-skill BPB is not beaten: -0.015 (-0.043 to 0.012).
- Set: all 238 mixtures meet the inclusion rule (key presence and run state only). Tasks: `arc_easy`, `arc_challenge`, `csqa`, `hellaswag`, `lambada`, `piqa`, `sciq`, `socialiqa`, `winogrande` (Part 24's unit filter drops `medmcqa`), metric `acc`, 8 groups, 70 ordered splits. 64 Llama 160M and 5 Llama 200M/6B checkpoints have more than one finished lm_eval run. The copies agree on every task within 0.004 (only the two ARC tasks differ, and only at 160M: 39 of the 64 pairs on ARC easy, 12 on ARC challenge); the last copy instead of the first gives D = 0.047 (0.008 to 0.082).
- Sensitivity rows (registered as 29.13): all 10 tasks with 252 splits, D = 0.047 (0.007 to 0.085); without the two mixtures whose 200M/6B training run crashed one step before the end, 0.050 (0.012 to 0.088). The label does not change. Over the 70 splits, D is below 0 in 7%; its 2.5 to 97.5% range is -0.023 to 0.091.
- Checks against Marin's numbers: for all 238 target runs, the 17 per-task `acc` values average to Calvin's logged `macro_avg_acc` (largest gap 1e-16). Our OBE Easy 51 at 200M/6B puts `run_00056` at rank 2, the rank that Calvin reports in #6665.
- Near chance: three of the 9 tasks are near or below chance at both sizes (160M, 200M/6B): ARC challenge 0.18 and 0.20 (chance 0.25), CSQA 0.21 and 0.21 (chance 0.20), Winogrande 0.51 and 0.51 (chance 0.50). HellaSwag (0.27 and 0.28, chance 0.25) and SocialIQA (0.36 and 0.37, chance 0.33) are just above. The Part 9 filter was applied by task name. In OLMo-Eval, where it was fixed, CSQA, Winogrande and ARC challenge score 0.43, 0.54 and 0.27 on the MARINER Llama 200M/6B repeats, so the filter's rule (3 standard errors above chance) was not checked for this harness. SciQ has the largest spread across mixtures (SD 0.023 and 0.019) and carries 45% and 35% of the variance of the 9-task macro.
- Post hoc, not registered (`p29_posthoc.py`, output `results/p29_posthoc.json`, same pulls and bootstrap; a fresh anonymous W&B pull reproduces the registered D exactly):
  - Without SciQ (7 groups, 70 splits): accuracy 0.494, Uncheatable 0.487, D = 0.007 (-0.031 to 0.044); the target's own halves 0.516 (0.481 to 0.549). Without ARC: D = 0.024 (-0.013 to 0.063). Without LAMBADA: 0.034 (-0.004 to 0.070). The other five leave-one-group-out sets keep the label (0.041 to 0.058).
  - SciQ in the predictor half (35 splits): D = 0.070 (0.034 to 0.107). SciQ in the target half: 0.023 (-0.024 to 0.067).
  - Without ARC Challenge, CSQA and Winogrande (6 groups, 20 splits): D = 0.074 (0.033 to 0.114), own halves 0.624. Those tasks dilute D; they do not cause it.
  - Tasks resampled together with mixtures (8 groups, 600 draws): D interval -0.025 to 0.084.
  - Per task, 160M accuracy ranks the same task at 200M/6B at 0.61 to 0.67 for ARC easy, HellaSwag, LAMBADA, PIQA and SciQ, and at 0.46 to 0.53 for ARC challenge, CSQA, SocialIQA and Winogrande (each interval includes 0.5).
  - The 9-task macro has an SD across mixtures of 0.0045 at 160M and 0.0044 at 200M/6B.
- Ceilings: no repeat exists at 200M/6B, and no 160M repeat has these tasks, so Part 24's accuracy noise ceilings cannot be computed. The target's half A gives a benchmark of 0.569. Accuracy at 160M on the target tasks reaches 0.609, sharing problems with the target. Ten 160M mixtures have a second run with another data draw (`ngd3dm2_first10_fixed_subset_panel`). From these pairs, Uncheatable reliability is 0.988, so its ceiling with a noise-free target is 0.965 (an upper bound). Uncheatable is precise at 160M; it does not track this target. Training-time MMLU 5-shot reliability on the same pairs is 0.545 (descriptive).
- Forecast (before data): width at most 0.1 came true. For the label I gave "accuracy ranks better" 0.35 and "no difference" 0.55; the less likely label happened. Same-skill BPB at least as good as accuracy, same-task accuracy above Uncheatable, and both checks against Marin's numbers came true.
- Cost: $0, anonymous W&B reads.

Recheck (December 10): a separate script reproduced D, both A values and the interval from the raw pulls. File times show no metric value of the swarm before `5768960`. Verdict: provisional only; the label depends on SciQ. I approved the deviations on December 10, after the data (Amendment 29.B).

**For P1, provisional.** On Calvin's older swarm, at the Llama 160M to Llama 200M/6B step, mixtures barely differ in QA accuracy: the target's own task halves agree at only 0.569. Corpus perplexity at 160M ranked this target near chance (0.495). Accuracy on other tasks ranked it at 0.542, so the registered label is "accuracy ranks better", D = 0.047 (0.008 to 0.082). Four facts limit it. The label rests on SciQ: without it D = 0.007 (-0.031 to 0.044), post hoc. The interval covers mixtures, not the choice of the 9 tasks. The two sizes share each mixture's data seed; Part 15 bounded that effect at 0.02 for BPB on the MARINER swarms, and it is not measured for accuracy. The accuracy comes from another harness than Parts 24 and 28. Part 24's reading stands: at its step, accuracy on other tasks is not shown to be a better guide than corpus perplexity. Part 29 adds one case where corpus perplexity had no signal for a QA accuracy target and accuracy had a little. In both parts, accuracy did not rank better than the BPB of the predictor's own tasks (Part 24: BPB better by 0.055; here -0.015, -0.043 to 0.012).

**For Calvin, provisional.** On his older swarm, Uncheatable and OBE Easy BPB at Llama 160M ranked Llama 200M/6B accuracy on 9 QA tasks near chance (0.495 and 0.493). The 160M BPB of the predictor half's own tasks did a little better (0.557), as did 160M accuracy (0.542). The target is weak: its own halves agree at 0.569, three of its 9 tasks are near or below chance, and its SD across mixtures is 0.004. So this says little about his objectives. This part tests them against downstream accuracy only. It does not test them against his 300M/6B OBE Easy BPB target (#6665).

Limits:

- One step on one swarm: Llama 160M/1.2B (1.13e18 FLOPs by 6ND) to Llama 200M/6B (7.24e18), two-phase mixtures over 39 domains, code of March and April 2026, before MARINER. Not the MARINER mixtures. Nothing above 7.2e18.
- The two sizes share each mixture's data seed and the model family.
- The target is the `acc` macro of 9 QA tasks, several near chance. No math, code or MMLU.
- One run per mixture and size. The interval covers mixture sampling only; the 8 task groups are fixed.
- The lm_eval runs log no config. Harness identity across sizes rests on the bundle names and task aliases. The two sizes were scored three weeks apart (April 7 to 8 and April 29 to 30). Instance counts are not logged; the `acc` values imply the same counts at both sizes (recheck).
- "Accuracy ranks better" is not "accuracy ranks well": 0.542 is 0.042 above chance.
- The label depends on one task, SciQ (post hoc above).
- The Part 9 filter was applied by name; three retained tasks are near or below chance in this harness.

## Part 30: seed noise near 1e19 on the PyTorch stack (December 24, GPU; not run, speed gate failed)

`pod/p30/pilot.sh`, `results/p30_pilot.json`. The plan was 4 full seeds (initialization and data order) of the Part 7B 50/50 FineWeb-Edu and DCLM mixture at 1e19 FLOPs with the 160m preset (183,454,464 parameters with the embedding and output head tied, so 1e19 is 9.08B tokens at 6ND, the convention of Calvin's ladder). The gate, set in the approved plan before the pilot but not committed to `protocol.md` first: train only if one 1e19 run fits in 8 H100-hours.

| Setting (300 steps, batch 128 x 2048, one H100) | Tokens/s, steps 200 to 300 | H100-hours per 1e19 run |
|---|---|---|
| Deterministic kernels, micro-batch 16 (the Part 7 setting) | 129,774 | 19.4 |
| Non-deterministic, micro-batch 16 | 140,938 | 17.9 |
| Non-deterministic, micro-batch 32 | 179,551 | 14.1 |
| `--compile`, micro-batch 32 | 238,313 | 10.6 |

- Not run: the best setting needs 10.6 H100-hours per run, so 4 seeds would cost about $186 on Secure Cloud. No seed run was trained.
- The four settings reach losses of 5.53 to 5.57 at step 300, so `--compile` does not change training in any visible way. `--compile` cannot be combined with `--deterministic` or `--force-math-sdpa` (it overrides their kernel choices).
- Even a run that fit the gate would have limits: 4 seeds of one mixture give one SD with 3 df (95% interval about 0.57 to 3.7 times the estimate), the default pools would repeat FineWeb-Edu and DCLM at different rates, and the 160m preset has 85M non-embedding parameters against 59M in Calvin's Llama 160M.
- The public full-seed Uncheatable SDs of Part 25 already cover 8.6e18 to 4.7e19 on Marin's stack.
- The 40 Part 7C runs of this preset with deterministic kernels logged 133k to 161k tokens/s (`ledger/runs_part7.csv`, other H100 pods, before the pilot removed a per-micro-batch sync). Even if the pilot pod was 19% slower than the fastest of them, the best setting would need about 8.6 H100-hours, above the gate.
- Spend: about $4 for the pilot pod (55 minutes at $4.39 per hour); see the ledger.

## Part 9C-L: single-bucket deletions on the Llama swarms (December 24, GPU, about $145: relaunch $135.44, stopped first launch about $9.50)

Preregistration `prereg/p9cl.md` (commits `86fbf89` and `e37c3bf`, with Amendments 1 to 4). It runs Part 9 analysis C on both Llama swarms: 78 deletion checkpoints and the two `baseline_proportional` checkpoints, scored with the official OLMo-Eval path. The analysis script `p9cl_analysis.py` was committed before any output existed (`a08fbe5`) and amended under Amendment 4 before any output was read (`4161090`, `693d6f5`; the amendments drop nothing here, since no output was a duplicate or incomplete); it runs the Part 9 code (`p9_swarm.py`, `C_deletions`) unchanged on the old and new units. Results: `results/p9cl_analysis.json`; extracted units: `results/p9cl_units.json`. The 79 outputs, compacted like Part 9 (no prompt or choice text, `p9cl_publish.py`), are in `dbuddha/marin-seed-noise-evals@251f71c3` under `part9_llama_deletions/`.

- Run. The first launch (five Secure Cloud pods without a Hugging Face token) was stopped after 23 to 29 minutes per pod, because Hugging Face rate-limited four of the five pods (HTTP 429) and the fifth runner did not start; no checkpoint was scored (about $9.50). The relaunch with a write token (Amendment 3) started five Secure Cloud H100 pods between 06:27 and 06:48 UTC. It scored 79 of the 80 items, all complete (68,830 instances each), with no failed item and no duplicate. The last queue item, `llama_200m_6b/deletion_cc_entertainment_high`, was not run: pod 1 had claimed it ahead of time and then skipped it because it would have passed the runner deadline (the check uses only the clock and a fixed 1,500 s estimate), and the other pods had no unclaimed item left. So the 200M/6B test has 38 deletions. Every pod removed itself after its runner finished. Spend $135.44 (RunPod balance change).
- Reference: the mean of the 10 repeats and `baseline_proportional` (11 runs) at each size. A change is big when it exceeds 2 sd, with sd = seed SD times sqrt(1 + 1/11).

| Size | Deletions | Big on accuracy (up, down) | Big on Uncheatable | Uncheatable Spearman (p) | Big on OBE Easy | OBE Easy Spearman (p) | Label |
|---|---|---|---|---|---|---|---|
| Llama 160M/1.2B | 39 | 5 (3, 2) | 14 | -0.07 (0.66) | 5 | +0.17 (0.31) | underpowered |
| Llama 200M/6B | 38 | 1 (0, 1) | 11 | +0.08 (0.64) | 8 | +0.32 (0.048) | underpowered |
| Qwen3 360M/1.6B (Part 9) | 39 | 4 | 15 | +0.04 (0.82) | 9 | +0.31 (0.057) | (not labeled) |

- Both Llama sizes are underpowered by the preregistered rule (fewer than 8 deletions big on accuracy), as forecast ("at most 6 deletions big on accuracy at either size"). The Spearman values are reported, but the rule does not read them.
- The pattern is the one Part 9 found on Qwen3: measured against the SD of the difference from the reference, removing one bucket moves Uncheatable BPB beyond 2 sd in 11 to 15 of the deletions at each size, and moves accuracy beyond 2 sd in 1 to 5. Of the deletions big on both, 1 of 2 at 160M agree in sign on Uncheatable, and none are big on both at 200M/6B. The counts compare how detectable each change is, not how large it is.
- Chance level (post hoc): with the seed SD estimated from 10 runs (9 df), about 3 of 39 deletions would pass 2 sd on accuracy by chance alone (P(|t_9| > 2) = 0.077). The 39 tests share a reference and, within a size, a seed, so they are not independent, and the count spreads more than it would for independent tests. The observed 5 and 1 are near that, so at these sizes removing one bucket rarely moves accuracy beyond seed noise.
- Seeds (Amendment 3, from `mariner-data`): the 160M deletions leave both `trainer_seed` and `data_seed` unset; the 200M/6B deletions use `trainer_seed` 0 with distinct `data_seed` 800000 to 800038; `baseline_proportional` uses 0 and 0 at both sizes; the repeats vary `trainer_seed` (10000 to 10009) with `data_seed` unset. So the deletions at one size share initialization (at 160M also data order), and their changes are not independent draws from the repeat noise. The mean accuracy change is -0.11 sd at 160M and -0.24 sd at 200M/6B, small next to the 2 sd threshold.
- Exploratory: `deletion_dolmino_synth_qa` is the one deletion big on accuracy at both sizes (-6.7 and -5.0 sd). It is big on OBE Easy BPB in the same direction (-6.0 sd at both), but not on Uncheatable (+1.0 and +0.2 sd). OBE Easy includes BPB on the accuracy units' own tasks (Part 9.2), so this agreement is partly one measurement seen twice. Without it, the 200M/6B OBE Easy Spearman is +0.28 (p = 0.099).
- OBE Easy BPB (secondary) at 200M/6B has Spearman +0.32 (p = 0.048), close to Qwen3's +0.31 (p = 0.057). It is one of four Llama tests with no correction, and only one deletion at that size is big on accuracy, so this study does not read it as agreement.
- OBE Easy overlap (post hoc, `p9cl_pooled_posthoc.py`): 25 of the 51 OBE Easy tasks match the candidate accuracy units. The final accuracy score retains 20 of those units (Part 9.2). Split by task group, the OBE Easy deletion Spearman is +0.37 (p = 0.021) at 160M and +0.49 (p = 0.002) at 200M/6B on the 25 shared tasks, and -0.13 (p = 0.42) and -0.00 (p = 0.99) on the 26 math and code tasks (Qwen3: +0.29, p = 0.075, and +0.05, p = 0.74). The difference may reflect domain, item overlap or shared seed noise (Post hoc checks).
- Sensitivity (exploratory): with the 10 repeats alone as the reference (`n_base` 10, the Part 9 Llama reference), the Spearman values do not change (a constant shift keeps the ranks), and at 160M one more deletion is big on accuracy (6) and on Uncheatable (15). The labels do not change.
- The 5 exploratory baselines left the queue in Amendment 2, so no baseline accuracy is reported.

## Post hoc checks (December 24, CPU, $0)

Both checks were chosen after the Part 9 and 9C-L results were seen. No label or forecast reads them.

- Calvin's ladder cannot test perplexity against accuracy above 7.2e18 (`ladder_q5_posthoc.py`, `results/ladder_q5_posthoc.json`). Accuracy exists only at 1e21, for 4 mixtures (`mariner_obe_easy`, `olmix_obe_easy`, `proportional`, `unimax8`) with one run each. So any rule is scored on 6 pairs, and even 6 of 6 has exact one-sided p = 0.042 (1/24). On the 20 Part 9 units, Uncheatable and OBE Easy BPB order 4 of 6 pairs like 1e21 accuracy at every rung from 3e18 to 1e21 (p = 0.375); BPB on the same 20 tasks orders 6 of 6 at 3e18 and 5 of 6 at 1e21. Two of the six accuracy gaps (0.0020 and 0.0041) are only 0.56 and 1.16 times the SD of a two-run difference, if the 1e21 accuracy seed SD is 0.0025 (an assumption: the smallest Part 9.2 E value, measured at 3e18 and below), so one rerun could reverse them. On the 26 math and code tasks or on all 51, both BPB rules order 6 of 6, but those targets have large gaps (0.026 to 0.099 on math and code), and each 6 of 6 is one of several tests at p = 0.042.
- Pooled deletion test (`p9cl_pooled_posthoc.py`, `results/p9cl_pooled_posthoc.json`). Pooled over the three swarms (116 deletions; mean within-swarm Spearman correlation of accuracy with negative BPB, weighted by deletions), OBE Easy BPB tracks the accuracy change and Uncheatable does not: +0.27 (permutation p = 0.0045 within swarms, 0.0087 with bucket labels permuted jointly across swarms; bucket-bootstrap 95% CI 0.06 to 0.46) against +0.01 (p = 0.88; CI -0.17 to 0.20). The paired difference is +0.25 (p = 0.018). For the 25 tasks that match the original candidate accuracy units the estimate is +0.38 on those (0 of 20,000 permutations as large, p < 0.0001; CI 0.19 to 0.55) and -0.03 on the 26 math and code tasks (p = 0.77; CI -0.22 to 0.17); shared minus other +0.41 (p = 0.005). Without `deletion_dolmino_synth_qa`: shared +0.33, other +0.03, Uncheatable +0.02. The two task sets also differ in subject matter. The estimated seed-noise term is about 40% to 80% of the variance of the deletion accuracy changes, and within the 10 repeats accuracy already correlates with negative BPB on the 25 candidate tasks (Pearson +0.23, +0.23 and +0.55 at Llama 160M, Llama 200M/6B and Qwen3; other 26 tasks -0.26, +0.14 and +0.13; 10 runs each, so imprecise). This test cannot separate a deletion effect from that shared noise, and BPB on other text does not show a relation here.

## Part 31: seed choice and seed pairing in Data Belay verdicts (December 24, CPU, $0; corrected December 25, see the addendum)

Preregistration `prereg/p31.md` (commit `6188342`, Amendment 31.1 in `2132118`), written before pulling W&B summary scores for the treatment arms. The published validation results, two control metrics and the number of six-seed treatment arms were already known. Script `p31_belay_checks.py`, output `results/p31_belay_checks.json` (commit `21e2d1c`, one run, 54 minutes on 8 CPUs). It reads the d512 and d768 `dbelay-main` runs of W&B `marin-community/marin_moe` (anonymous GraphQL, cache in the git-ignored `local/p31/`, sha256 in the output) and uses both widths for pairing. The verdict check uses d512 alone with Belay's `judge.py` from Marin trunk `317abff`, copied unchanged to `third_party/marin_data_belay_317abff/` (byte-identical to the `cc81637` version that most arms ran with). Post hoc checks: `p31_posthoc.py`, `results/p31_posthoc.json` (commit `6cd45ab`). Labels: the checks are preregistered, but the W&B data were public before the plan, the Part 18 control values (Paloma, Uncheatable) were seen, and so was the count of 13 arms with 6 seeds.

- Data, as scouted: 15 d512 controls (seeds 0 to 8 from a dirty tree on top of `89a267e`, tree `257e745f1f9`; seeds 9 to 14 at `9be1e60`), 6 d768 controls (0 to 2 dirty tree, 3 to 5 at `9be1e60`), 185 d512 arms (172 with seeds 0 to 2, 13 with seeds 0 to 5; 158 at `cc81637`) and 185 d768 arms. All 1,170 runs are finished, dense (`dense_mlp` true), with trainer seed = run seed and no data seed. No summary has a `choice/` key, so Belay's knowledge group cannot be rebuilt: the primary knowledge group (K1) uses the answer BPB of MMLU-Pro and TruthfulQA in place of their choice loss.
- Fidelity. Over control seeds 0 to 5 the d512 seed SDs are Paloma 0.11%, Uncheatable 0.19%, commonsense 0.34%, math 0.48% and code 0.75%, and the harm limits are 1% except math 1.19% and code 1.88%: all as `validation.md` gives them. The K1 knowledge SD is 0.65% (Belay's choice-loss knowledge: 0.31%), so its harm limit is 1.63% instead of 1%. The official verdicts of the four fast-track validation arms at 20% match `validation.md`: FineMath `helps`, FineWeb-Edu `helps`, FineWeb `trade-off` (Paloma −1.5%, commonsense −2.8%), Cosmopedia `no gain`.
- Commit check. Read in the commit history (`9be1e60` and `cc81637` are commits of the branch of PR #11019; its squash on main is `234479e`, whose `data_belay`, `fast_track` and `datasets` folders are identical to `cc81637`): from `9be1e60` to `cc81637` only Data Belay CLI files and a docstring change. From `89a267e` to `cc81637`, `fast_track/launch.py` adds the seed, the mix and the Eval Policy validation sets; the fast-track `train.py` and `model.py`, Levanter's data, trainer and optimizer code and the GPU JAX stack do not change. The published code gives treatments and controls at a given seed the same initial weights and the same shuffle of the base cache; the mixture places the base sequences differently, so data order is shared only in part. Not established: the dirty tree's own changes, since that tree is on no public commit. The logged configs agree in every non-identity key apart from the mix and the seed.

| Check | Statistic | Result | Preregistered label |
|---|---|---|---|
| 1(a) null rate, 420,420 splits of the 15 d512 controls | yes rate (jackknife 95% interval) | 3.1% (0 to 6.9%); simulated 1.2%, vanilla 5.7% | near the simulated 1.2%; consistent with the simulated rate |
| 1(b) 184 d512 arms × 5,005 control subsets | arms whose verdict changes in more than 10% of subsets | 28 (15.2%); yes/no level: 5 (2.7%) | verdicts depend on which control seeds ran |
| 1(c) 13 arms, treatment seeds 0 to 2 against 3 to 5 | verdicts that change | 0 of 13 (0 to 24.7%); yes/no: 0 of 13 | not determined with 13 arms |
| 2, d512 (185 arms) | R = Var(paired difference) / (Var(T) + Var(C)) | see table below | pairing helps on 4 groups, helps a little on 2 |
| 2, d768 (185 arms) | as above | see table below | pairing helps on 3 groups, no evidence on 1, hurts on 2 |
| 2, overall | at least 4 of 6 groups with one label at both rungs | | depends on the group |

| Group | d512 R (95% interval) | d512 label | d768 R (95% interval) | d768 label | R over the 3 pairs of seeds, d512; d768 |
|---|---|---|---|---|---|
| Paloma | 0.65 (0.60 to 0.69) | pairing helps | 0.60 (0.55 to 0.66) | pairing helps | 0.41 to 1.14; 0.32 to 1.45 |
| Uncheatable | 0.28 (0.24 to 0.31) | pairing helps | 0.42 (0.36 to 0.48) | pairing helps | 0.12 to 0.72; 0.29 to 0.63 |
| knowledge (K1, not Belay's) | 0.82 (0.72 to 0.92) | pairing helps a little | 1.33 (1.24 to 1.42) | pairing hurts | 0.66 to 1.11; 1.20 to 1.42 |
| commonsense | 0.59 (0.52 to 0.67) | pairing helps | 0.57 (0.51 to 0.64) | pairing helps | 0.56 to 0.93; 0.37 to 0.79 |
| math | 0.72 (0.66 to 0.77) | pairing helps a little | 0.92 (0.84 to 1.01) | no evidence of a gain | 0.31 to 1.25; 0.65 to 1.46 |
| code | 0.53 (0.47 to 0.61) | pairing helps | 1.19 (1.10 to 1.28) | pairing hurts | 0.37 to 0.99; 1.00 to 1.28 |

- 1(a). Of the 420,420 splits (3 control seeds as a null arm, 6 of the other 12 as the control, judged as `validation.md` judged the null arm), 3.1% read yes: 1.4% `helps` and 1.8% `trade-off`. The yes verdicts come from math (better in 2.4% of splits), knowledge (0.6%) and code (0.3%); Paloma, Uncheatable and commonsense are never better. The rate is below the preregistered midpoint (3.45%) and its interval contains 1.2%, so the label is "near the simulated 1.2%", but the interval is wide (jackknife SE 1.9 points) and the rate sits close to the midpoint. Sensitivity (no label): 2.7% with knowledge left out (K0), 4.3% with TriviaQA alone (K2), 13.2% with no floor on a gain (Belay's simulation: 13.8%). On seeds 0 to 8 alone (one tree, 84 splits), 1.2%.
- The control tree split. Descriptive rows of the plan (1(a), no label): the math group of seeds 9 to 14 exceeds that of seeds 0 to 8 by 1.15% of the grand mean (Welch p = 0.002), while the other groups differ by at most 0.33% (p of at least 0.21), and on seeds 0 to 8 alone the 1(a) yes rate is 1.2% (84 splits). Post hoc: within math, GSM8K answer BPB is +1.6% (p = 0.007) and MATH-500 +0.7% (p = 0.06). At d768 GSM8K is 1.4% higher on the `9be1e60` seeds 3 to 5 than on the dirty-tree seeds 0 to 2 (p = 0.11, 3 runs each). In 1(a), the yes rate rises to about 10% to 50% when a null arm from seeds 0 to 8 meets a control with 3 or more of seeds 9 to 14, almost all through math, so the excess of 1(a) over 1.2% comes from splits that mix the two trees. Seed and tree cannot be separated in the controls (seeds 0 to 8 are all on one tree), so this does not show that the tree is the cause. The arm comparison also changes data sources (addendum A).
- 1(b). The reconstructed K1 reference verdicts (control seeds 0 to 5) are 47 `helps`, 20 `trade-off`, 117 `no gain` and no `hurts`. 28 arms (15.2%) get their reference verdict from fewer than 90% of the 5,005 control subsets, above the 10% bar, so the label is "verdicts depend on which control seeds ran". Five arms (2.7%) change between yes and no in more than 10% of subsets. Of the other 23, 22 move mainly between `helps` and `trade-off`. 7 arms get their reference verdict from fewer than half of the subsets. Agreement rises with the distance of the nearest group gain from the 1% floor (Spearman 0.33, p < 0.0001). Sensitivity: 19 arms (10.3%) with K0, 41 (22.3%) with K2.
- Post hoc, where the 1(b) changes come from. With the K1 harm limits held at the reference values for seeds 0 to 5 and only the control values moving, 5 arms (2.7%) pass the 10% bar, all of them at the yes/no level. Holding the gain comparisons fixed and varying limits (knowledge also uses control scaling), 24 arms (13.0%) pass it, none at the yes/no level. Within the 84 subsets of seeds 0 to 8 alone (one tree), 26 arms (14.1%) pass it. Much of the movement is between `neutral` and `unresolved`. Each limit is the larger of 1% and 2.5 times the sample SD of six controls divided by their mean.
- 1(c). None of the 13 arms with 6 seeds changes verdict between seeds 0 to 2 and 3 to 5 (12 of them at `9be1e60`). With 13 arms the interval reaches 24.7%, so the rule gives no label. Corrected December 25: the first version said that the reason for the 6 seeds was not known. Marin's own report of these runs, #11582, has a test-retest of 12 sources on seeds 3 to 5 (its T4: 12 of 12 give the same verdict), which matches the 12 arms at `9be1e60`; I did not match the source names. Check 1(c) repeats that test with one more arm.
- 2. For Paloma, Uncheatable and commonsense, a treatment minus control difference at matched seeds has 28% to 65% of the variance of an unpaired difference at both rungs, with intervals below 1. For code, math and the K1 knowledge group the result changes with the rung. The arm-bootstrap interval holds the 3 control runs fixed, and R moves a lot with one seed (the last column), so the intervals understate the uncertainty about new seeds. The 13 d512 arms with 6 seeds, against controls 0 to 5, give R from 0.39 (Uncheatable) to 0.62 (math) across the six groups, each upper end below 0.8. The arms from the controls' own tree give R of 0.19 for Uncheatable against 0.28 overall at d512. This check reuses the same three seeds. At d768 the K2 knowledge row (TriviaQA alone) is 0.80 (0.72 to 0.89), so the "hurts" of K1 there comes from the MMLU-Pro and TruthfulQA answer BPB, which Belay does not use.

Deviations from the preregistration:

- Knowledge is not Belay's knowledge group (no choice loss on W&B). Every knowledge result, and every verdict that a knowledge call decides, differs from Belay's in that respect; K0 and K2 test sensitivity to two alternatives. Neither bounds the missing scores.
- The numpy copy of the judge was checked in detail on 1,000 cases (verdict, group calls, and every gain within 1e-12), not 2,000, and the script records mismatches instead of stopping. It also compared the verdicts of all 420,420 and 920,920 cases with `judge.py`: 0 mismatches.
- Amendment 31.1 fixed a key count (12, not 15) before any value was pulled.
- The W&B pull ran once (19:28 UTC), during a test of the script on synthetic values that replaced every metric in memory and printed none; the analysis then ran once on that cache.
- The commit check could not read the dirty tree, so shared init and data order rest on the committed code and the logged configs for every pair that involves it (all controls used in check 2).
- The post hoc checks were added after the results and are not part of any label.

What this means for Belay:

- The early controls give 1 yes in 84 overlapping splits. Mixing the control groups gives 3.1%, mostly through math. The claim of a 1% math offset against the 158 d512 arms at `cc81637` was withdrawn on December 25. To check repeatability, compare controls 0 to 5 at `cc81637` to their original runs by seed, with new run IDs and output paths (about 3 H100-hours). For a 1.16% shift, independent normal differences with SD 0.673% (per-run SD 0.476%, zero correlation) give 38% power with three reruns and 92% with six in a two-sided paired t test of zero mean difference at the 5% significance level (`rerun_power` in `results/p31_addendum.json`). This is one scenario. The comparison would include any changes to hardware, inputs and evaluation along with code. It would test the arm tree, which differs from both the later controls and current trunk.
- The yes/no verdict at d512 changes in more than 10% of subsets for 5 of 184 arms. Advancement also depends on later group deltas. Reporting subset agreement would show which verdicts are sensitive to the controls. Changing the limits would also change the reference decision for some arms (see the post hoc checks below).
- Pairing. The earlier 0.5 to 0.8 estimate described the SE ratio for equal sample sizes. The mean interval widths in addendum D are from a simulation. At R of 0.28 to 0.65 the simulated ratios are 0.72 to 1.03 against Welch 3 vs 3, 0.87 to 1.30 against 3 vs 6 and 0.60 to 0.89 for six matched seeds against 6 vs 6. The actual runs give different widths (below). Neither check establishes coverage.

What this means for #13751: on Belay's dense fast-track model, held-out text loss (Paloma and Uncheatable) gains from pairing at both rungs (R 0.28 to 0.65), so counting seeds as paired is supported there. #13751 runs on the width-512 MoE ladder, so this is indirect evidence, and the exploratory TPU grid in Part 13 gives R of 0.99 for Paloma-16 and 0.63 for Uncheatable. Added December 25: one public set on that ladder has matched seeds, the schedule A/B of Part 25 (3 seeds per arm, 1.0e19). Its R is 0.36 on dropless Uncheatable BPB and 0.65 on dropless Paloma loss, from 3 pairs (2 df), so it agrees in direction and cannot give a rate (addendum, E).

### Part 31 addendum (December 25, CPU, $0; post hoc)

Script `p31_addendum.py`, output `results/p31_addendum.json`. Everything here was chosen after the Part 31 results, and after two reviews of the posted text had reported their own first numbers for A, B, C and D; no preregistered label reads it. It uses the Part 31 cache and one new anonymous pull of the d1024 `dbelay-main` runs (git-ignored `local/p31/wandb_runs_d1024.json.gz`, sha256 in the output). Group values are the judge's, knowledge is K1.

**A. The control shift and the arms.** The 15 later-tree arms and four earlier dilution references share seeds 0 to 2 with the controls used for this comparison. If their sources had equal dilution costs, a common 1.16% increase on later trees would add about 1.2 percentage points to the arms relative to the references. That assumption cannot be tested here.

| d512, change against the control of the same seed (seeds 0 to 2) | 15 one-language FinePDFs arms on later trees (13 at `cc81637`, 2 at `9be1e60`) | 4 dilution references (dirty tree) | Arms minus references (Welch p) | Control seeds 9 to 14 against 0 to 8 |
|---|---|---|---|---|
| math | +2.11% (1.64 to 2.68) | +2.47% (2.19 to 2.76) | −0.36, 95% interval −0.76 to +0.05 (0.07) | +1.16% |
| GSM8K | +2.81% | +3.24% | −0.43 (0.19) | +1.57% |
| code | +3.49% | +3.16% | +0.33 (0.17) | −0.17% |
| knowledge (K1) | +2.10% | +2.27% | −0.17 (0.27) | +0.32% |
| commonsense | +1.83% | +1.75% | +0.09 (0.64) | +0.14% |
| Uncheatable | +1.92% | +1.87% | +0.05 (0.22) | +0.16% |
| Paloma | +1.40% | +1.38% | +0.02 (0.74) | +0.14% |

- At d768 the same 15 arms against the same 4 references give math +0.13 (95% interval −0.68 to +0.93, p = 0.68) and GSM8K +0.11 (−0.98 to +1.21, p = 0.80), against control differences of +0.65% and +1.43% between seeds 3 to 5 and 0 to 2. The math interval contains +0.65. The GSM8K estimate of +1.43 exceeds +1.21. Both control estimates are themselves uncertain. Comparing them to these intervals does not test the difference between the two estimates.
- One arm spans the early tree and a third commit, `fineweb-sample-10bt-p20-cb6b5a`, seeds 0 to 2 on the dirty tree and seeds 3 to 5 at `ba30b94` (23 commits after `89a267e`, 2 before `9be1e60`). Each seed against the dirty-tree control of that seed: math +1.15% and +1.25%, a difference of +0.10 (95% interval −0.93 to +1.13, p = 0.76), which only just excludes +1.16; GSM8K −0.08 (−2.10 to +1.94), which does not exclude +1.57.
- Same language, two sources: Japanese FinePDFs at `9be1e60` +2.09% on math, the ClimbLab Japanese reference on the dirty tree +2.19%.
- Limits. The later arms and earlier references use different sources. The other five groups agree within 0.33 points, but equal dilution in math remains an assumption. Each change uses three seeds. I chose the arms after seeing the results. The difference cannot isolate a code effect or test a change confined to unmixed controls.
- Reading. The 1.15% math shift is a difference between two groups of control runs. The comparison across sources cannot identify a code effect or rule one out. It is the smallest of the 6 group p-values that the plan computed (0.002; 0.012 after a Bonferroni correction), and the math eval file `experiments/datasets/eval_policy_answer_bpb.py` does not exist at `89a267e`, so the eval code of seeds 0 to 8 was itself uncommitted.

**B. Check 1(a) in the direction Belay runs.** The 10% to 50% yes rates above are for a null arm from seeds 0 to 8 against a control with seeds 9 to 14. Belay's case is the reverse (new runs against stored controls 0 to 5). With the null arm from seeds 9 to 14 and all 6 control seeds from 0 to 8, 0 of 1,680 splits read yes: 1,672 read `no gain` with math `unresolved`, and 8 read `hurts` with math `worse`. This agrees with T1 of #11582, where null arms of control seeds 6 to 8, 9 to 11 and 12 to 14 against seeds 0 to 2 all read `no gain`. Only 20 of the 1,680 overlapping splits use precisely controls 0 to 5. The absence of a false yes in these splits need not hold on future runs.

**C. Pairing at d1024.** The plan left d1024 out because the Belay README says that the rung has no fast-track controls yet. That README line is stale: `CONTROL_SEEDS` in `results.py` has d1024 seeds 0 to 2, W&B holds those 3 controls (clean commits `c642e0a` and `cc81637`) and 91 arms with seeds 0 to 2 (87 sources and the 4 references; one reference run, seed 0 of `dk-climblab-ja-p20-cb41c3`, is from a dirty tree on `c642e0a`). Issue #11582 judged the 87 sources and reports sensitivity to seed choice at this rung ("at d1024, calls near the 1% floor depend on which 3 seeds ran"). With 3 controls no control-subset check like 1(b) is possible there, so only check 2 is repeated.

| Group | d1024 R (95% interval, arm bootstrap) | Label by the Part 31 rule | R over the 3 pairs of seeds |
|---|---|---|---|
| Paloma | 0.09 (0.08 to 0.11) | pairing helps | 0.05 to 0.52 |
| Uncheatable | 0.33 (0.28 to 0.38) | pairing helps | 0.20 to 0.56 |
| knowledge (K1, not Belay's) | 0.80 (0.73 to 0.86) | pairing helps a little | 0.71 to 1.02 |
| commonsense | 1.08 (0.97 to 1.19) | no evidence of a gain | 0.75 to 1.48 |
| math | 0.69 (0.59 to 0.81) | pairing helps | 0.43 to 1.21 |
| code | 1.27 (1.23 to 1.32) | pairing hurts | 1.00 to 1.35 |

Over the three rungs only Paloma (0.65, 0.60, 0.09) and Uncheatable (0.28, 0.42, 0.33) gain from pairing every time. Commonsense gains at d512 and d768 and the estimate at d1024 is inconclusive, and code is above 1 at d768 and d1024. As in the main table, the interval holds the 3 control runs fixed and R moves a lot with one seed.

**D. Width of a paired interval.** 200,000 normal draws per row with equal variances and the correlation that gives R; the entry is the mean 95% half-width of the paired interval over that of Belay's Welch interval.

| R (where it was measured) | SE ratio, √R | 3 paired against Welch 3 v 3 | 3 paired against Welch 3 v 6 | 6 paired against Welch 6 v 6 |
|---|---|---|---|---|
| 0.09 (Paloma, d1024) | 0.30 | 0.44 | 0.50 | 0.34 |
| 0.28 (Uncheatable, d512) | 0.53 | 0.72 | 0.87 | 0.60 |
| 0.33 (Uncheatable, d1024) | 0.57 | 0.77 | 0.94 | 0.64 |
| 0.42 (Uncheatable, d768) | 0.65 | 0.86 | 1.06 | 0.72 |
| 0.57 (commonsense, d768) | 0.75 | 0.97 | 1.22 | 0.84 |
| 0.59 (commonsense, d512) | 0.77 | 0.99 | 1.24 | 0.85 |
| 0.60 (Paloma, d768) | 0.77 | 1.00 | 1.25 | 0.86 |
| 0.65 (Paloma, d512) | 0.81 | 1.03 | 1.30 | 0.89 |

The 3 vs 6 column uses the d512 sample counts. Under these simulation assumptions the mean paired interval is wider at the tabulated R values above 0.33. Individual arms and observed widths can differ.

**E. Matched seeds on #13751's ladder.** The schedule A/B of Part 25 (`h100-schedab-d512`, MoE d512, 16.48B tokens, seeds 0 to 2 in both arms, one clean commit) uses the ladder recipe that #13751 names. R is 0.36 on dropless Uncheatable BPB and 0.65 on dropless Paloma loss. With 3 pairs (2 df) this is descriptive only.

### Checks across parts (December 26, post hoc)

These checks use existing runs. They leave the registered results and labels in place.

- **Part 2.** `datadecide_accuracy_check.py` reads the public subject-level results for all 216 runs. The instance task uses MMLU `acc_per_char` weighted by question count across 57 subjects (14,042 items). The summary's `primary_metric` uses `acc_raw`. Using the instance metric reproduces the ten-task means (37,682 questions in all), all four decision accuracies and the three call rules. Replaying all eight stopping policies reproduces the baselines and bootstrap intervals as well (`results/stopping_mdp.json`). At 300M on seed `small aux 2`, C4 scores 0.4549 against Dolma1.6++ at 0.4425. The 0.0124 gap clears the unpaired threshold of 0.0107 but misses the scaled 0.0176. At 1B the three-seed gap is 0.0329 (`results/datadecide_accuracy_check.json`). Subject scores cannot check paired item errors or log-probabilities.
- **Part 3.** For the MARINER T3 split, half A has 10 MT-MBPP translations and half B has seven plus MBPP. The task IDs differ but the problems overlap. In a separate check on 400 random task splits, the average beats the highest-SNR task by 23 points, or 13 without the 17 translations (`results/transfer_checks.json`).
- **Part 4.** `p4_mbpp_sensitivity.py` checks all 30 checkpoints. MBPP and all 17 translations share 500 problem IDs in the same order. Combining all 18 in the item variance gives 37, 39 and 34 paired calls and 6, 1 and 1 unpaired calls out of 45, in the order Llama 160M, Llama 200M/6B and Qwen3 (`results/p4_mbpp_sensitivity.json`). This preserves the paired range of 76% to 87%. The unpaired range is 2% to 13%, compared with 4% to 13% when the original MBPP is kept separate.
- **Parts 9, 24 and 28.** For comparisons across parts use D = decision accuracy of small-model accuracy minus that of Uncheatable BPB. Reverse the sign and interval endpoints where the stored contrast runs the other way. On Part 9's 48 mixtures the separate split check in `transfer_checks.py` averages 400 random splits of 20 units into tens and uses 500 mixture bootstrap draws. The scores are 0.6163 and 0.5528, D = +0.064 (−0.015 to +0.149, rounded from the underlying estimates). Parts 24 and 28 share 177 run labels (intersection of the first 179 and 188 `FRESH` entries in `p24_analysis.py` and `p28_analysis.py`). Fresh refers to newly measured accuracy at a particular size.
- **Part 31, harm limits.** `p31_posthoc.py`, `results/p31_posthoc.json`, `check_1b_parts.fixed_limits_15`. Holding limits at estimates from all 15 controls changes four reference verdicts and no reference yes/no calls. Six arms differ from this new reference in more than 10% of subsets (eight against the original reference). Five cross the binary boundary that often. The math limit widens from 1.19% to 1.90% and includes the difference between control cohorts. The subsets overlap, as do the data used to choose and evaluate these limits.
- **Part 31, decision rule.** From `p31_decision_sensitivity.py`, `d512_decision_boundaries`. If only `helps` counts as yes, 25 of 184 arms cross that boundary in over 10% of subsets, compared with five under the judge's yes/no rule. Of the 184 arms, 176 are `dk-` labels excluding four dilution references. Four other arms lack the prefix. Restricting to the 176 leaves 27 four-way, five yes/no and 24 `helps`-only changes above the threshold. This check concerns shared controls. For a direct `--against` comparison both gain and harm use the other candidate as baseline.
- **Part 31, next rung.** `p31_decision_sensitivity.py`, `results/p31_decision_sensitivity.json`. Across 5,005 subsets, 41 of 184 arms ever change full verdict and 13 ever change yes/no against controls 0 to 5. Assume all 184 could run on a three-rung ladder. Keep d768 fixed with the original d512 limits and use K1 at both sizes. The pinned `ladder_step` advances an arm after two no calls if any d768 group delta is negative. Under the reference, 109 would advance to d1024. Only one arm ever changes that next step across subsets. This is a hypothetical replay, with no information on actual launches, eligibility or final decisions.
- **Part 31, observed widths.** The same script compares mean 95% half-widths on the recorded runs. Divide each paired t half-width by its matched control mean and the Welch half-width by its own control mean, then divide the means across arms. The first three treatment seeds are 0 to 2. At d512 replacing six controls with three changes the estimate as well as the interval. Width alone cannot establish coverage or justify changing the judge.

| Width | Arms | Matched pairs | Welch counts | Paloma ratio (paired narrower) | Uncheatable ratio (paired narrower) |
|---|---:|---:|---|---:|---:|
| d512 | 185 | 3 | 3 vs 3 | 0.911 (132) | 0.692 (159) |
| d512 | 185 | 3 | 3 vs 6 | 0.935 (129) | 0.696 (153) |
| d512 | 13 | 6 | 6 vs 6 | 0.805 (13) | 0.699 (13) |
| d768 | 185 | 3 | 3 vs 3 | 1.002 (93) | 0.841 (136) |
| d1024 | 91 | 3 | 3 vs 3 | 0.422 (89) | 0.733 (75) |

**Part 31, two examples chosen after inspection.** `p31_decision_sensitivity.py` saves treatment and control seed IDs, gains, harms, limits and calls for all six groups in `d512_examples`. Both examples use treatment seeds 0 to 2, reference controls 0 to 5 and the K1 proxy. I replaced one control from the early cohort with another from that cohort.

- FineWeb-Edu (`fineweb-edu-sample-10bt-p20-006b29`), replace 3 with 6. The code harm interval against the dilution references stays at +0.36% to +1.59%. The harm limit drops from 1.88% to 1.37%, so code goes from `neutral` to `unresolved`. The rung moves from `helps` to `trade-off`. Both count as yes.
- SWE-Rebench Contree (`dk-swe-rebench-contree-p20-6ee37d`), replace 5 with 7. The code gain interval against the controls moves from −4.71% to −0.21% to a range of −4.18% to +0.10%. The rung moves from `helps` to `no gain`. This is the one arm that changes the hypothetical next step above.

**Part 7C, model size.** `160m` is the training preset name. With 768 hidden units, 12 blocks and tied input and output weights, `pod/train_part7.py` has 183,454,464 parameters (183,456,000 with QK normalization). That is about 183.5M in both cases. The 40 Part 7C runs used 1,200,095,232 tokens each (`ledger/runs_part7.csv`), about 1.32e18 FLOPs at 6ND. The 202 controlled runs exclude the separate Part 23 port test at 3e18.
