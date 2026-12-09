# Seed-noise results

Author: Deepak Buddha. November 18, 2026.

- Forecasts committed in `16de03c` (21:38 UTC) under [protocol.md](protocol.md).
- DataDecide held-out sizes scored afterward with `score.py datadecide` (`results/datadecide.json`).
- Delphi GSM8K held-out budgets scored November 19 with `score.py delphi_gsm8k` (`results/delphi_gsm8k.json`).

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

Protocol Part 2 and amendments were committed in `281ece5`, `440ad46` and `0ab0474` before any outcome. The run used 24 DataDecide recipes (276 pairs). Truth is the sign of the 3-seed mean macro accuracy at 1B. Decisions were made at 300M (step 45000, primary) and at 150M (step 37500). SNR was computed at 150M. Script: `select_evals.py`. Output: `results/eval_selection.json`.

Decision accuracy over recipe pairs:

| Decide at | Seeds per recipe | Aggregate of 10 tasks | SNR-selected single eval (HellaSwag gold log-prob, SNR 8.83) | Hindsight-best single eval | Selected - aggregate, 95% bootstrap CI |
|---|---:|---:|---:|---|---|
| 300M | 1 | 0.822 | 0.570 | CSQA accuracy, 0.819 | -0.447 to -0.048 |
| 300M | 3 | 0.848 | 0.569 | CSQA accuracy, 0.848 | -0.472 to -0.072 |
| 150M | 1 | 0.797 | 0.600 | OpenBookQA gold log-prob, 0.786 | -0.398 to +0.030 |
| 150M | 3 | 0.808 | 0.605 | CSQA accuracy, 0.815 | -0.410 to +0.019 |

Gate thresholds, aggregate at 300M with one seed per recipe:

| Rule | Share of pairs called | Accuracy when called |
|---|---:|---:|
| Unpaired item-SE rule | 0.75 | 0.886 |
| Fixed 1% relative band | 0.89 | 0.852 |
| F2 ratio rule (seed variance = 2.69 x item variance, calibrated at 150M only) | 0.61 | 0.919 |

What the committed analysis shows:

1. **Selecting one eval by SNR fails.** The highest-SNR eval separates recipes reliably, but it ranks them differently from the target, and it picks the 1B winner only 57% of the time. At 300M the interval excludes zero.
2. **The aggregate is the best rule here.** No single eval chosen in advance matches it. The best single eval in hindsight only ties it. On DataDecide, a single eval "that generalizes" has to be chosen by agreement with the target, not by its noise properties.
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
- All 280 shared mixtures (adding 3 baselines and 39 single-bucket removals): T1 0.780 against 0.439 (CI -0.385 to -0.299), T2 0.800 against 0.538, T3 0.764 against 0.446.
- Target noise: the repeat SD of OBE Easy BPB at 200M/6B is 0.0035. On the 20,929 clear pairs, the aggregate gets 0.883, SciQ 0.523, the top-5 mean 0.625 and the hindsight-best task 0.856. The approximate noise ceiling is 0.965.

What the committed analysis shows:

1. **Part 2 replicates on Marin's mixtures.** Every fixed reading is "replicates Part 2". The SNR-selected single task is worse than the aggregate on all three targets and both mixture sets, and every interval excludes zero. On T1 it is near chance.
2. **The aggregate beats the best single task in hindsight** on T1 and T3. On DataDecide the hindsight-best task tied it. On the task split, where the aggregate shares no task with the target, it still wins.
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

Limits of Part 3: one run per mixture; noise from the repeats of one mixture; Llama repeats vary the trainer seed with the data seed unset; a 6.4x compute step in 3A; 6 mixtures in 3B.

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
- **Audit, November 26** (independent recomputation of both public texts, then checked by hand):
  - #5247 chose, for each task, the smooth proxy with the highest SNR. It did not adopt a single eval. The issue body and the progress report described it wrongly.
  - Calvin's SNR-threshold subsets (from `fits_reliability`, Qwen3 swarm, 280 fit runs), decided at 160M against OBE Easy at 200M/6B: SNR≥2 (49 tasks) 0.809, SNR≥5 (32) 0.799, SNR≥8 (17) 0.773. The full aggregate gets 0.811.
  - Breadth sets a ceiling. At the same rung, SciQ orders 0.601 (160M), 0.593 (200M/6B) and 0.664 (Qwen3) of pairs like the OBE Easy aggregate; HellaSwag 0.553, 0.571 and 0.643.
  - SNR at 160M against each task's own 200M/6B ranking: Spearman 0.28 (p 0.049) over 51 tasks; median self-agreement 0.79. Against the aggregate it is 0.06.
  - Ladder: 14 of 15 pairs are more than 2 SDs of a two-run difference apart at 3e18. HellaSwag at 3e18 gets 1 of 15.
  - DataDecide: CSQA accuracy, the hindsight tie at 300M (0.819), gets 0.728 at 150M.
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

Note, December 8: a code difference between the February and September runs is recorded only at 1e21. Read "same-codebase" below as "seeds 42 and 62746, run together": September at nine budgets, March at 1e21 and 1e22.

All 20 previously blocked Delphi seed checkpoints from [#10555](https://github.com/marin-community/marin/pull/10555) and [#10758](https://github.com/marin-community/marin/issues/10758) were found public under `rohithck/delphi-*` (Apache-2.0, uploaded October 29), and all 35 training runs (22 `#10555` repeats/controls, 7 original `isoflop-*`, 6 `1e21`/`1e22` optimal runs) were pulled from public W&B `marin-community/marin`. Scripts: `delphi_wandb.py`, `error_analysis.py` (fixed after independent Neon xhigh red-team audit). Outputs: `results/delphi_wandb.json`, `results/error_analysis.json`.

### 1. Delphi 11-rung Paloma and Uncheatable seed noise (3e18 to 1e22)

- **Seed semantics confirmed at all 11 rungs:** `data_seed` is `None` on every run, including all three `1e22` runs (`trainer.seed` 0, 42, 62746).
- **Codebase/run-to-run drift audit (7 mixed rungs `3e18`..`3e20`):** W&B configs for Feb 2026 `isoflop-*` seed-0 runs and Sept 2026 `#10555` reruns match apart from `hf_save_steps` and schema keys (7 months apart, code/environment). Original seed-0 runs have systematically lower loss than `#10555` repeats on 7 of 7 mixed rungs for Paloma-14 (sign-test two-sided p = 0.016), 7 of 7 for Uncheatable (p = 0.016), and 6 of 7 for Paloma-16 (p = 0.125). Same-seed control reruns at `3e18` and `9e18` shift Paloma-16 by +0.00268 and +0.00480. On those 7 mixed rungs, 50.6% of apparent 3-seed variance is run-to-run drift (`0.00343` mixed vs `0.00241` same-codebase `42 vs 62746`). Same-codebase `42 vs 62746` pairs (plus clean 3-seed rungs `5e19`, `6e20`, `1e22`, and `3e18`/`9e18` control reruns) are therefore the primary estimator (designated in commit `303fb4f` before Part 5 blind forecasts).
- **Paloma subset variance is consistent with `bethehand` (Oct 13, `marin#9514`):**
  - Across all 11 rungs (same-codebase `42 vs 62746`, raw pooled): `ptb` carries 53.2% of Paloma-16 variance (`ptb + wikitext_103` = 49.4%), cutting pooled SD from `0.00213` to `0.00158` (-25.7%). Per-rung normalized: `ptb` = 62.6% (`ptb + wikitext_103` = 67.7%, -28.4% SD). Clean 5-rung 3-seed same-codebase: `ptb + wikitext_103` = 45.4% (`0.00242` to `0.00185`, -23.6%). Individual per-rung shares vary widely with 2 df (from -0.16 at `5e19` to +1.00 at `3e19`; +0.11 at `1e22`).
- **Scale trends on same-codebase `42 vs 62746`:** Paloma-16 SD vs log compute gives Spearman `-0.318` (p = 0.340) and Paloma-14 gives `0.000` (p = 1.000); Uncheatable gives Spearman `-0.600` (p = 0.051, Pearson `-0.603`, p = 0.050). The steeper mixed-codebase Paloma-16 slope (`-0.600`) was driven by small-rung drift.
- **Pretraining loss noise vs hinted GSM8K noise across 11 rungs (underpowered):** With n = 11 rungs and 1-2 df per SD, even a perfectly rank-correlated truth has only ~31% power and median observed Spearman ~0.48 (Opus 5.5 simulation). On primary `logit_mix@0.7` (before multiplicity correction across 10+ tests): same-codebase Paloma-16 gives Spearman `-0.582` (p = 0.060, CI `[-0.88, +0.03]`), Paloma-14 `-0.682` (p = 0.021), Uncheatable `-0.636` (p = 0.035); on `mask@0.5`, Paloma-16 gives `+0.082` (p = 0.811). Hinted GSM8K seed SD (up to 0.051) is an order of magnitude larger relative to rung gains than Paloma loss SD (`~0.002`).

### 2. Noise vs transfer split and task weighting (exploratory, exact U-stat + empirical MC)

- **Swarm repeat seed semantics:** Llama `160M/1.2B` and `200M/6B` repeats vary `trainer_seed` (`10000..10009`) with `data_seed` unset (init + data order); Qwen3 `360M/1.6B` repeats fix `trainer_seed = 0` and vary `data_seed` only (`669400..669409`).
- **Swarm noise vs transfer (238 mixtures, 28,203 pairs, exact Pearson attenuation + 200-draw empirical MC noise floor on non-Gaussian empirical scores):**
  - `160M/1.2B -> 200M/6B` OBE Easy: observed error `18.9%` = empirical MC noise-only floor `5.3%` + `+13.6%` excess rung/repetition transfer error (exact `r_obs = 0.768`, de-attenuated `r_true = 0.778`; target-clear error `11.7%`).
  - `160M/1.2B -> 200M/6B` Uncheatable: observed error `17.8%` = `2.8%` noise + `+15.0%` excess transfer (target-clear error `12.4%`).
  - `160M/1.2B -> Qwen3 360M/1.6B` OBE Easy: observed error `16.3%` = `5.4%` noise + `+10.9%` excess transfer (target-clear `10.2%`).
  - `Qwen3 360M/1.6B -> Llama 200M/6B` OBE Easy (5x token repetition jump): observed error `30.3%` = `4.2%` noise + `+26.0%` excess transfer (target-clear `25.1%`).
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
  - Stopping MDP ($\lambda = 0.02$): **`1.34` avg seed pairs per isolated A/B comparison** (-55% compute vs fixed `k = 3`) reduces within-scale 300M-mean error from `7.13%` to **`1.09%`** and achieves `0.8454` 1B DA. Recipe-bootstrap 95% CIs on 1B DA differences cross zero (`MDP - k=2`: `[-0.0038, +0.0312]`; `MDP - k=3`: `[-0.0187, +0.0109]`). For an all-pairs 24-recipe ranking, taking the maximum seeds needed per recipe across its 23 pairs requires `2.93` seeds/recipe (~2% saving), so the compute saving applies to isolated A/B screening.

## Part 4: 10-seed per-question evaluation on Marin swarms (committed, GPU complete)

Protocol Part 4 was committed in `29b7f30` and amended in `49bc6c5` before running. All 30 repeat checkpoints (`proportional_repeat_00`..`09` across `Llama 160M/1.2B`, `Llama 200M/6B`, and `Qwen3 360M/1.6B`) were evaluated on H100 pod `yxygdjz1y8mm7a` (now terminated) using exact `allenai/OLMo-Eval@b0cb464f` tasks, `encode_context_and_continuation`, and `BitsPerByteScorer` (`pod/score_calvin_fast.py`, 51/51 OBE Easy tasks, 88,592 gold continuations per checkpoint). Compact per-question outputs are archived at [dbuddha/marin-seed-noise-evals](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) (`part4_calvin_10seed`), and all 30 repeat checkpoints (`29.2 GB`, Apache-2.0) are mirrored at [dbuddha/mariner-swarm-repeats](https://huggingface.co/dbuddha/mariner-swarm-repeats). Script: `analyze_part4_calvin.py`. Output: `results/part4_calvin_10seed.json`.

- **Pilot Gate 1 (determinism):** A/A repeat on `llama_160m_1p2b/proportional_repeat_00` over all 88,592 ID-matched items gave `max_abs_diff = 0`.
- **Pilot Gate 2 (mean fidelity):** 51/51 tasks matched (`obe_easy` mean `1.249581` vs Calvin `1.249373`, diff `+0.000209`, Spearman `0.999910`, median abs error `0.000214`, max `0.001839`).
- **Post-sweep Gate 3 (10-seed SD fidelity vs `mariner-data`):** All 51 tasks match `mariner-data` means within `0.0016` BPB (`0.00158` Llama 160M, `0.00145` Llama 200M/6B, `0.00068` Qwen3 360M); median task SD ratio (ours/ref) is `0.9990` (`Llama 160M`, per-task range `0.981` to `1.020`), `0.9986` (`Llama 200M/6B`, range `0.962` to `1.049`), and `0.9987` (`Qwen3 360M`, range `0.983` to `1.017`).
- **MT-MBPP item clustering:** Because the 17 `mt_mbpp_*` tasks share the same 500 problems, aggregate item SEs cluster those 17 languages by problem ID first (accounting for their `8.4x` unpaired / `3.4x` paired item covariance).

| Swarm (10 repeats = 9 df, 45 correlated pairs) | Repeat semantics | OBE Easy SD (ref) | Clustered Item SE | SD / SE | Med. task seed share | Task seed corr | Clustered Unpaired FPR | Clustered Paired FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Llama 160M/1.2B | `trainer_seed` (init+data) | 0.00537 (0.00540) | 0.00389 | 1.38x | 0.972 | 0.051 | 0.133 (6/45) | **0.844 (38/45)** |
| Llama 200M/6B | `trainer_seed` (init+data) | 0.00345 (0.00351) | 0.00349 | 0.99x | 0.965 | 0.018 | 0.044 (2/45) | **0.867 (39/45)** |
| Qwen3 360M/1.6B | `data_seed` only (trainer fixed) | 0.00376 (0.00377) | 0.00373 | 1.01x | 0.967 | 0.012 | 0.067 (3/45) | **0.756 (34/45)** |

What Part 4 shows:

1. **Per-task seed shifts are nearly independent across tasks, and pairing breaks recipe FPR even when unpaired SE is well-calibrated:** Within each task, a median **96.5% to 97.2%** of seed variance is per-task seed shift $u_{s,t}$. Across the 51 tasks, mean off-diagonal seed correlation is only `0.012` to `0.051` (`var/indep = 1.08x` to `2.60x`), so aggregating across tasks averages seed noise down until the clustered unpaired item SE sits near nominal (`4.4%` to `13.3%`). Switching to paired item SE strips the item-difficulty buffer while missing $u_{s,t}$, pushing 51-task aggregate FPR to **`75.6%` to `86.7%`** (34 to 39 of 45 same-recipe pairs; median per-task paired FPR `73.3%` to `75.6%`).
2. **`data_seed` alone (with identical weight initialization) produces the same trap:** On `Qwen3 360M/1.6B` (`trainer_seed = 0`, only `data_seed` varies), median per-task seed share is still **96.7%** and clustered aggregate paired FPR is **75.6%** (34/45 vs 3/45 unpaired).

## Part 5: Full 11-rung Delphi seed ladder + blind forecasts (committed, GPU complete)

Protocol Part 5 was committed in `29b7f30` and amended in `49bc6c5` before running. All 27 checkpoints from `3e18` to `6e20` (20 `rohithck/delphi-*` + 7 `marin-community/delphi-*`) were evaluated on H100 pod `b9u6v1r0twjxsa` (now terminated and confirmed `404` via `get-pod`) using `stanford-crfm/lm-evaluation-harness@d5e3391f` in BF16 with `--seed 0,0,0,0`. Blind forecasts for `hellaswag` (`acc_norm`, `gold_lpc`) and `arc_easy` (`acc_norm`, `gold_lpc`) were fitted strictly on `3e18`..`6e20` and committed in `20f96a8` (09:15:53 UTC) BEFORE evaluating `1e21` and `1e22` (first held-out output written at 09:20:19 UTC). All 33 compact per-question files are archived at [dbuddha/marin-seed-noise-evals](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) (`part5_delphi_11rung`). Script: `analyze_part5_delphi.py`. Output: `results/part5_delphi_11rung.json`.

- **Exact fidelity across all 9 published Marin default rungs (`3e18` to `1e22`):**
  - `gsm8k/bpb` (`--seed 0,0,0,0`): matches Marin's published values within `-0.00005` to `+0.00035` BPB at every single rung (`1e21`: `0.56323` vs `0.56312`, diff `+0.00011`; `1e22`: `0.43843` vs `0.43839`, diff `+0.00003`).
  - `mmlu0/choice_logprob` (`3e18`..`3e20`): matches within `-0.00061` to `+0.00053`; `mmlu0/acc` within `-0.00234` to `+0.00180`.
  - `humaneval/bpb`: retains known harness offset (`+0.07` to `+0.21` BPB across `3e18`..`1e22`: `+0.121` to `+0.214` on `3e18`..`3e20`, `+0.095` at `1e21`, `+0.068` at `1e22`) and is reported as this harness only.
- **Blind preregistered forecast results (`1e21` and `1e22`, committed `20f96a8`):**
  - **Same-codebase (`42 vs 62746`, designated primary in `303fb4f` before forecasting):** F1 beats best baseline in `2/8` cells (tiny gains `+0.09`, `+0.21`) and suffers catastrophic extrapolation on `arc_easy/gold_lpc` at `1e22` (predicting SD `0.00109` vs observed `0.03071`, `3.49x` item SE, LL `-389.09`); summed LL across all 8 cells: **F1 `-333.4`**, **F2 `+76.9`**, **B1 `+75.1`**, **B2 `-33.0`**, **B3 `+79.5`**, **Oracle `+85.3`**. Excluding that single catastrophic cell (7/8 cells), F1 still loses (**F1 `+55.7`** vs **F2 `+75.7`**, **B1 `+73.9`**, **B3 `+75.8`**, **Oracle `+79.7`**). Plug-in 90% coverage: F1 `5/8`, F2 `6/8`, B1 `7/8`, B2 `3/8`, B3 `6/8`.
  - **All 3-seed:** F1 beats best baseline in `1/8` cells, F2 in `2/8`; summed LL: **F1 `+71.0`**, **F2 `+77.8`**, **B1 `+72.5`**, **B2 `+62.7`**, **B3 `+78.5`**, **Oracle `+79.4`** (pooled constant B3 within `0.9` LL units of oracle). Plug-in 90% coverage: F1 `6/8`, F2 `8/8`, B3 `8/8`.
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

- **6B-CPU (`tatsu-lab/hinted-scaling-laws`, 256 GSM8K x 33 Delphi ckpts; 64 unhinted and 32 hinted rollouts):** Unhinted Delphi GSM8K sits at floor (`1.8%` at `6e20`, `2.1%` at `1e21`, `7.4%` at `1e22`, `sd_s = 0.0000`). On non-floor `logit_mix@0.7` / `mask@0.5` (3-seed pooled), raising `K = 1 -> 8` halves fixed-checkpoint paired MDE80 (`marin#12657`: `9.3 -> 4.4 pp` / `8.7 -> 4.8 pp`), while 3-seed recipe 1v1 MDE80 moves from `14.3 -> 11.7 pp` (`k=8` rollout share `7.0%`) / `23.6 -> 22.5 pp` (`1.5%`). On clean same-codebase `42 vs 62746` pairs (removing Feb/Sept drift), `logit_mix@0.7` `sd_s` halves (`0.0275 -> 0.0140`), so `K = 1 -> 8` cuts 1v1 recipe MDE80 from `10.6 -> 6.7 pp`, while `mask@0.5` remains seed-dominated (`sd_s = 0.0410`, `18.2 -> 16.7 pp`).
- **6B-GPU (`12` independent full SFT seeds of `Qwen/Qwen2.5-1.5B` on GSM8K + MATH; FP32 master weights + BF16 autocast, saved as BF16; `dropout=0`, so seed varies data order + non-det kernels; vLLM sampler `seed=42` fixed across checkpoints, inducing ~`11%` same-index rollout covariance that shifts `avg@16` SD by ~`+2%`; `11 df`, `66` pairs):**
  - **GSM8K (`1,319` items):** greedy (`T=0`) `57.94% +- 1.02%` (vLLM shuffled-batch A/A flips `0–2 / 1,319`, serving SD `0.00035`) vs **`avg@16` (`T=0.6`) `55.16% +- 0.46%`** (**2.19x lower across-seed SD**, seed-bootstrap 95% CI `[1.72, 4.46]`, **4.8x variance reduction**; trade-off `-2.78 pp` mean); 66-pair FPR: greedy `0.00 -> 0.09`, `avg@16` `0.00 -> 0.15`.
  - **MATH-500 (`500` items):** greedy `26.17% +- 1.47%` (vLLM shuffled-batch A/A flips `1–7 / 500`, `0.75%` item flip rate, serving SD `0.00108`, replicating `marin#10740`) vs **`avg@16` `24.74% +- 0.53%`** (**2.79x lower across-seed SD**, CI `[1.67, 4.81]`, **7.8x variance reduction**; trade-off `-1.42 pp` mean); 66-pair FPR: greedy `0.00 -> 0.08`, `avg@16` `0.00 -> 0.11`.
  - **Mechanism:** 2-way ANOVA on greedy shows `sd_si / sqrt(N) = 0.0091` (GSM8K) / `0.0133` (MATH-500), matching a single noisy binary rollout (`K=1` stochastic SD `0.0095` / `0.0139`); `avg@16` smooths per-item argmax bifurcations down to `sd_si / sqrt(N) = 0.0026`, leaving `sd_seed_global = 0.0030`.

## Part 7: Controlled Multi-GPU Pretraining (`202` H100 runs + `167` public BF16 checkpoints + `162` true 51-task OBE Easy BPB evals)

Committed protocol: `5183584` (Part 7B amended in `53db5d7` before run 1 of Part 7B started, after inspecting early Part 7C `slot9010` means). Script: `analyze_part7.py` (uses Calvin's exact 51-task OBE Easy grouping: 4 micro-averaged MMLU groups + 47 non-MMLU tasks). Output: `results/part7_controlled_pretrain.json`. Zero runs triggered the pre-registered `> 0.15` divergence exclusion (`0 / 202`). All 202 JSONs at `dbuddha/marin-seed-noise-evals/part7_pretrain/`; 167 BF16 `.safetensors` checkpoints at `dbuddha/marin-seed-noise-part7-ckpts`. Note: PyTorch dense Llama + AdamW on H100 (different framework/optimizer from Marin's JAX `grug` MoE + `MuonH`); report as controlled mechanistic evidence, not drop-in Belay thresholds. VRF is defined as `(Var(B) + Var(V)) / Var(V - B)` (differs slightly from `1/(1-r)` when `Var(B) != Var(V)`). Slot coupling (`122/128` slots) is verified from `train_part7.py` code (`batch_token_hash` fingerprints 16 tokens on steps `1..5` and final). CountSketch JL weight distances are omitted due to a period-8192 hash cancellation bug in `train_part7.py`.

### Part 7A: 5-Component Causal Decomposition (`72` `d512` runs on 100% FineWeb-Edu, deterministic 100-step SHA-256 verified)

- **Unified chaotic-interaction headline (`36/36` crossed `6 x 6` `(init, data)` deterministic grid):**
  - Across every metric, **chaotic `init x data` interaction is `49% to 66%` of total seed variance** (`57.0%` Paloma-16, `49.0%` in-domain Paloma, `66.0%` median across all 16 Paloma subsets).
  - **Paloma-16 (`mean = 4.90245`, `total SD = 0.01035`):** `init` main effect = `6.5%` (`F = 1.68, p = 0.176`), `data` main effect = `36.5%` (`F = 4.84, p = 0.0031`), `init x data` = `57.0%`. Note `MS_data / MS_init = 2.88` (`F(5,5) p = 0.14`) and on in-domain Paloma (`mean = 4.37152`, `SD = 0.00880`) the point estimates reverse (`init 31.0%`, `data 20.0%`, `inter 49.0%`; pooled 16-subset medians `14% / 19% / 66%`), so `init` vs `data` dominance is not separated; the robust result is that chaotic interaction carries half to two-thirds of variance.
- **Deterministic Mathematical No-Op Null A/B (`12` fresh pairs `s50..s61`, fused QKV vs split Q,K,V; bit-identical step-0 weights and data):** `mean_diff = -0.00075` (unbiased), `diff_SD = 0.01161`, **`r = +0.435`** (Fisher-z CI `[-0.18, +0.81]`, `VRF = 1.76x`), matching the crossed grid's exact theoretical prediction `share_init + share_data = 0.430`. On this high-variance FWE-only `d512` setting, `7/12` (`58.3%`) cross `+-0.005` two-sided (`4/12` one-sided false wins); this absolute rate does **not** transfer to Belay (whose CRN-paired delta SD is `0.00202`, implying ~`1.3%` two-sided). On true 51-task OBE Easy (`n=12`), `r = +0.322, VRF = 1.47x [0.69, 3.64]`.
- **Standard Non-Deterministic BF16 Single-GPU Hardware Noise (`12` runs across 6 diagonal cells, `6 df`; also toggles `AdamW(fused=True)` vs `fused=False`, mean shift vs det anchor `+0.00155`, `p > 0.5`):** `pooled_hw_SD = 0.00879` (6-df chi-square 95% CI `[0.00567, 0.01936]`, `55%–187%` of total SD; adding the deterministic diagonal run as a 3rd replicate gives `0.00741` with `12 df`, right on top of the `init x data` interaction SD `0.00782`). Any small numerical perturbation redraws the chaotic component.

### Part 7B50: Common Random Numbers & Slot-Replacement Coupling (`90` `d512` runs on realistic `50/50` FWE+DCLM vs subtle `45/55`, fresh seeds `100..119`, all `90/90` scored on Paloma-16 & exact 51-task OBE Easy BPB)

| Variant vs `50/50` Baseline | `n` pairs | Paloma-16 diff (SD) | Paloma-16 `r` (Fz CI) / VRF [boot CI] | True 51-task OBE Easy diff (SD) | True 51-task OBE `r` (Fz CI) / VRF [boot CI] |
|---|---:|---:|---:|---:|---:|
| **Slot-Coupled `45/55`** (`122/128` slots identical) | 20 | `-0.00450` (`0.01207`) | **`+0.514`** `[0.09, 0.78]` / **`2.03x`** `[1.08, 4.32]` | `-0.00594` (`0.01321`) | **`+0.666`** `[0.32, 0.86]` / **`2.94x`** `[1.59, 5.54]` |
| **Slot-Coupled `45/55` (`s100..109` / `s110..119`)** | 10 / 10 | `-0.00671` / `-0.00229` | `+0.764` (`4.13x`) / `+0.114` (`1.12x`) | `-0.00835` / `-0.00353` | `+0.831` (`5.21x`) / `+0.208` (`1.25x`) |
| **Naive Uncoupled `45/55` (`s100..109`, shared init)** | 10 | `-0.00746` (`0.01508`) | `+0.435` `[-0.27, 0.84]` / `1.75x` `[0.68, 5.00]` | `-0.00463` (`0.01816`) | `+0.397` `[-0.31, 0.82]` / `1.65x` `[0.80, 7.83]` |
| **AdamW `beta2 = 0.99` vs `0.95`** | 20 | `-0.03659` (`0.01156`) | `+0.475` `[0.04, 0.76]` / `1.90x` `[0.95, 3.49]` | `-0.04434` (`0.01257`) | `+0.589` `[0.20, 0.82]` / `2.37x` `[0.99, 5.92]` |
| **QK-Norm (`strict=False` bit-identical init)** | 20 | `-0.04711` (`0.01298`) | `+0.189` `[-0.28, 0.58]` / `1.23x` `[0.72, 2.74]` | `-0.03996` (`0.01375`) | `+0.446` `[0.00, 0.74]` / `1.70x` `[0.99, 3.16]` |

- **No statistically significant advantage of Slot-Coupling over shared-init Naive Uncoupled at `n = 10`:** Full `n=20` `slot4555` (`r = +0.514`) vs `n=10` `naive4555` (`r = +0.435`) has Fisher-z `p = 0.82` on Paloma-16; on matched `s100..109`, Pitman-Morgan `Var(naive) / Var(slot)` is `2.44x` (`p = 0.205`) on Paloma-16, `1.19x` (`p = 0.798`) on in-domain Paloma, and `2.16x` (`p = 0.254`) on true 51-task OBE Easy (with large split-half volatility across `s100..109` vs `s110..119`). Thus CRN as a whole (`r ~ 0.5–0.67`, `~2x–3x` VRF) works over fully unpaired seeds, while proving extra gain of slot coupling over shared init alone remains underpowered at `n = 10`.
- **Prospective stopping demo (calibrated strictly from Part 7A `sigma = 0.01035`, `k_max = 3`):** Clear variants (`qknorm`, `beta2=0.99`) stop in `1.00–1.05` seed pairs (`0%` sign error under CRN gate); subtle `slot4555` (`-0.0045` diff) spends `2.57` pairs to reduce sign error from `35.0%` (`k=1`) to `24.7%`.

### Part 7C: Larger-Scale + Lower-LR Regime (`160M / 1.2B / lr_max=6e-4`, `40` runs, `n = 10` pairs; matches Calvin's token & batch budget `128 x 2048`)

- **Stronger CRN at the `160M / 1.2B / lr=6e-4` setting on Paloma (note: model size, tokens, steps, and `40%` lower peak LR all change together, so do not attribute to model scale alone; `slot9010` also uses the large `0%->10%` DCLM shift):**
  - **Deterministic No-Op (`n=10`, only like-for-like arm vs 7A; Fisher-z vs 7A `r=0.435` gives `p = 0.032`):** Paloma-16 `mean_diff = +0.00146`, `diff_SD = 0.00501`, **`r = +0.913` (`VRF = 9.23x`, `1/(1-r) = 11.5x`, CI `[2.46, 37.16]`)**; in-domain Paloma **`r = +0.966`, `VRF = 28.43x` (`diff_SD = 0.00173`)**.
  - **Slot-Coupled `90/10` (`n=10`):** Paloma-16 **`r = +0.660` (`VRF = 2.85x`, CI `[1.11, 10.32]`)**; in-domain Paloma **`r = +0.919`, `VRF = 10.02x` (`diff_SD = 0.00334`)**.
  - **QK-Norm (`n=10`):** Paloma-16 `r = +0.644` (`VRF = 2.81x`, CI `[0.97, 8.62]`); in-domain Paloma `r = +0.585` (`VRF = 2.41x`).
- **True 51-task OBE Easy BPB (`27/40` checkpoints scored; `s200`, `s201` predated checkpoint hot-deploy; `s209`, `qknorm_s208` finished after Pod 0 terminated):** **`slot9010` (`n=7`) `r = +0.582, VRF = 2.37x` (CI `[1.09, 8.02]`)**; `noop` (`n=7`) `r = +0.481, VRF = 1.86x` (CI `[0.86, 5.34]`); `qknorm` (`n=6`) `r = -0.425, VRF = 0.70x` (CI `[0.55, 4.43]`).

## Belay v1 Registry Audit (`$0` CPU, 290 YAMLs on `marin_belay_v1_registry@cbdb40d7`)

Script: `audit_belay_registry.py`. Output: `results/belay_registry_audit.json`.
- **Multi-seed `d512` CRN-paired delta SD** (Belay `delta` lists compare `variant[s] - baseline[s]` on matched seeds, so they directly estimate $\sqrt{2(1-\rho)}\sigma$): unfiltered across all `387` trials (`393 df`) pools to **`0.00387`** (median trial SD **`0.00120`**, p90 **`0.00342`**); trimming the 5 outlier trials with `SD >= 0.01` (`X0045`, `X0085`, `X0126` x2, `X0173`) gives **`0.00202`** (`382` trials, `388 df`).
- **`d512 -> d768` win retention (26 multi-stage ideas; note multiple unmatched trials per idea):** per-idea **median** across trials retains **6 / 10 (`60.0%`)** of `<= -0.005` wins (`9/10` keep sign, attenuation `0.95x`); best-of-trials (`min()`, subject to winner's-curse selection) retains **12 / 19 (`63.2%`)** (`17/19` keep sign, `0.62x` attenuation).
- **Competitive 4-rung ladders (`d512 -> d1280`, `n = 17`):** **10 / 15 (`66.7%`)** of `<= -0.005` wins at `d512` retain `<= -0.005` at `d1280` (3 flip to `>= 0`).

## Part 9: Corpus perplexity versus downstream accuracy (protocol `a0dd74d`; CPU parts run Dec 5)

### Part 9.0: DataDecide (`ppl_vs_downstream.py`, `results/ppl_vs_downstream.json`; Opus 5.5 review Dec 5: no P0, wording fixes applied)

Inputs: `DataDecide-ppl-results` (11 corpora), the Part 2 extract, 24 recipes, 276 pairs. Seeds were mapped by exact match of per-recipe HellaSwag `acc_per_char` against `DataDecide-eval-results` (mean absolute difference 0 for all 9 size-seed cells). All 216 runs have perplexity at the decision steps.

| Decide at | Ten-task accuracy | Ten-task log-prob | Mean log-perplexity (11 corpora) | Perplexity minus accuracy, 95% CI |
|---|---:|---:|---:|---|
| 300M, 1 seed (primary) | 0.822 | 0.844 | **0.370** | -0.453 [-0.657, -0.208] |
| 300M, 3 seeds | 0.848 | 0.841 | 0.366 | -0.482 [-0.693, -0.231] |
| 150M, 1 seed | 0.797 | 0.792 | 0.372 | -0.425 [-0.640, -0.153] |
| 150M, 3 seeds | 0.808 | 0.801 | 0.370 | -0.438 [-0.657, -0.165] |

- Single corpora at 300M with one seed: 0.239 (C4) to 0.500 (Dolma Books); every corpus is at or below chance.
- Same scale (1B, three-seed means): the perplexity ranking agrees with the accuracy ranking on 0.351 of pairs (recipe-bootstrap CI 0.208 to 0.509; Kendall tau -0.30, p = 0.044 assuming independent recipes; single corpora 0.246 to 0.500). This is weakly negative, more pairs reversed than agreed, and uses the same 24 recipes, so it is not independent of the decision result. The ten-task log-prob ranking agrees on 0.899.
- Sanity check of orientation: each recipe's own corpus wins where expected (the C4 recipe has the lowest C4 perplexity, 13.9), while quality-filtered recipes have higher perplexity and higher accuracy (for example DCLM top-3% by FineWeb classifier: C4 perplexity 26.1). Spearman of 1B accuracy with mean log-perplexity across recipes is +0.42 (p = 0.04), the wrong direction for a quality proxy.
- Noise: perplexity is far less noisy than accuracy (SNR at 150M: mean log-perplexity 20.9, corpora 9.3 to 37.4; ten-task accuracy 3.2, log-prob 2.9). High SNR measures something reliably, but here it is not downstream accuracy.
- Seed coupling at 300M (within-recipe deviations, 48 df): no detectable coupling, r = +0.20 [-0.08, +0.45] between lower perplexity and higher accuracy; r = +0.01 with ten-task log-prob. The link from the perplexity file to these runs rests on shared seed labels, which the data cannot confirm; relabelling seeds gives r from -0.26 to +0.18 (review check, not preregistered).
- Where the gap comes from (review check, post hoc): the 8 Dolma-containing recipes and `c4` have the lowest perplexity and the lowest accuracy. On the other 15 recipes (DCLM, Falcon, FineWeb) the two rules are close at 300M with one seed (perplexity 0.629, accuracy 0.667); within the Dolma recipes they are 0.321 and 0.917. Averaging only the 5 non-Dolma corpora gives 0.367 and the Pile alone 0.384, so the result is not only an in-domain artifact. Other corpus weightings give 0.349 to 0.379. Read -0.45 as a property of this recipe set: breadth of coverage lowers perplexity, while QA-targeted filtering raises accuracy.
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

Task filter (preregistered): 20 of 25 units kept (mean over the ten Llama 200M/6B repeats at least 3 SE of the ten-repeat mean above chance). Dropped: Natural Questions, MedMCQA, MMLU humanities, MMLU STEM, basic-skills arithmetic. Sensitivity with the single-run SE also drops ARC-Challenge and DROP (18 units).

- A, decision across sizes (primary; Llama 160M/1.2B decides, Llama 200M/6B accuracy macro is the truth; official harness both sizes). Cut at 00:00 UTC Dec 6 (Amendment 9.9): the longest complete prefix of the fixed rng-221 order is **48 mixtures (1,128 pairs)**; the next mixture (`run_00181`) lacked its 160M output, and 3 more mixtures were scored beyond the prefix and are not used.

| Decide at 160M by | Decision accuracy | Minus accuracy macro, 95% bootstrap CI (2,000 mixture resamples, duplicate pairs dropped) |
|---|---:|---|
| Uncheatable BPB (macro of 7) | 0.571 | -0.143 [-0.242, -0.040] |
| OBE Easy BPB (`mariner-data`) | 0.574 | -0.139 [-0.224, -0.057] |
| Accuracy macro (20 units) | 0.714 | |
| Highest-SNR single unit (CoQA) | 0.650 | |
| Single Uncheatable corpora | 0.444 (GitHub C++) to 0.702 (Wikipedia) | |

  - Sensitivity, single-run-SE filter (18 units): Uncheatable minus accuracy -0.165 [-0.268, -0.061]; OBE Easy -0.152 [-0.236, -0.071].
  - Interim values at 14, 28, 35 and 40 mixtures were -0.27, -0.19, -0.15 and -0.14 for Uncheatable; the gap narrowed as mixtures were added and stayed below zero.
- B, same scale on the same 48 mixtures: Uncheatable agrees with accuracy on 0.660 of pairs for Llama 200M/6B (Spearman 0.46), 0.692 for Llama 160M and 0.737 for Qwen3 (Spearman 0.67). Llama 200M/6B over all 50 scored mixtures: 0.659, noise ceilings 0.871 (accuracy) and 0.976 (Uncheatable).

- B, same scale (Qwen3, 238 mixtures, exploratory per the plan): Uncheatable agrees with the accuracy macro on 0.702 of 28,203 pairs (Spearman 0.572); OBE Easy BPB 0.733. Approximate noise ceilings from the ten repeats (observed gap treated as true, so optimistic): accuracy 0.894, Uncheatable 0.986, OBE Easy 0.972; treating gaps as noisy gives about 0.86 and 0.98.
- C, deletions (Qwen3 only; the Llama deletion test was dropped for cost, Amendment 9.7): 39 deletions against 11 baselines. Uncheatable Spearman +0.04 (p = 0.82), OBE Easy BPB +0.31 (p = 0.057). Only 4 deletions moved accuracy by more than 2 seed SDs (15 moved Uncheatable, 9 moved OBE Easy), so the test has little power.
- D, seed coupling within the ten repeats (Pearson, Fisher 95% CI, higher-is-better signs): Llama 160M Uncheatable +0.29 [-0.42, 0.78], OBE +0.00 [-0.63, 0.63]; Llama 200M/6B -0.13 [-0.70, 0.55], +0.25 [-0.45, 0.76]; Qwen3 +0.11 [-0.56, 0.69], +0.51 [-0.18, 0.86]. All intervals include zero.
- E, noise (seed SD, SNR = SD over mixtures / seed SD): accuracy macro 0.0025 (SNR 2.6) Llama 160M, 0.0033 (2.2) Llama 200M/6B, 0.0025 (2.9) Qwen3; Uncheatable 0.0011 (15.2), 0.0012 (12.9), 0.0009 (25.5); OBE Easy BPB 0.0054 (7.7), 0.0035 (7.8), 0.0038 (13.2). The Llama SNRs use the 49 and 50 mixtures scored by the cut.

### Part 9.3 family results (`p9_family.py` -> `results/p9_family.json`, exploratory)

- Delphi (33 checkpoints, batched scorer). Seed 0 is from the older code version at 8 of 11 budgets, so the primary estimator is the same-code pair 42 vs 62746 (11 budgets), with permutation p-values: Paloma-16 Spearman +0.31 (p = 0.35), Paloma-14 +0.38 (p = 0.25), Uncheatable +0.76 (p = 0.008, 9 of 11 signs agree), 51-task BPB +0.04 (p = 0.93). The Uncheatable result is one lead among many Part 9 tests and does not survive a correction over the whole family. Pooled over all three seeds (22 df, includes the drift): r from -0.09 to +0.24, all intervals across zero. Accuracy seed SD is 0.001 to 0.005 at every budget.
- Part 7 (all 167 BF16 checkpoints, batched scorer). These models are weak: accuracy macro 0.329 against 0.257 at chance; 16 of 20 units are 3 SE above chance (ARC-Challenge, basic-skills coding and string operations, and DROP are not). Within arms, lower loss goes with higher accuracy: Paloma-16 r = +0.44 [0.31, 0.56] (154 df), 51-task OBE Easy BPB +0.48 [0.34, 0.59] (149 df), and the mean of the 3 BPB tasks scored with accuracy +0.41 [0.27, 0.53] (154 df; a cluster bootstrap over seed clusters in the review gave [0.30, 0.58] for Paloma-16). Common random numbers help accuracy much less than loss: variance ratio for the accuracy difference 1.33 (slot4555, 20 pairs), 1.53 (beta2), 0.98 (qknorm), 0.91 (7A no-op, 12 pairs), 2.22 (7C no-op, 8 pairs); for Paloma-16 2.03, 1.90, 1.23, 1.76 and 7.46.
- Review: Opus 5.5 at xhigh effort (Dec 5, 20:40 UTC) found two P0 wording errors (the pooled Delphi estimator and a general "positive at one size" claim) and several P1 items; all were fixed before the final numbers (protocol record of 20:50 UTC). The Gemini Neon audit of Part 9 is still owed.

## Limits

- DataDecide and Delphi provide 3 seeds per configuration (2 df per rung; 1 df for same-codebase `42 vs 62746`); Marin Part 4 provides 10 repeats per swarm (9 df); Part 6B provides 12 SFT seeds (11 df); Part 7 provides 6x6 grid + 10 to 20 pairs per arm.
- Delphi and Llama swarm repeats leave `data_seed` unset (confounding init + data order), whereas Qwen3 repeats vary `data_seed` only and Part 7A isolates init, data order, and chaotic interaction.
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
- Q5 with the accuracy task groups split in random halves: accuracy at 160M orders 0.62 of pairs on the other half, Uncheatable perplexity 0.55 (difference interval -0.02 to 0.15); Wikipedia, AO3 and BBC perplexity alone reach 0.68, 0.63 and 0.62. The preregistered 0.71 against 0.57 used the same tasks as predictor and target.
- Q1 random task halves: the gap between the average and the highest-SNR task is 23 points with all 51 tasks and 13 without the 17 translated MBPP tasks.
- Tasks picked by agreement with the larger size, with the target's task family and the `basic_skills` tasks held out: three picks beat a z-scored average of the other families only for math (about 48 large-size mixtures or more, 0.59 against 0.49) and code (119 mixtures, 0.57 against 0.53), and not for question answering. The target family's own tasks at the small size do far better than any pick (0.70, 0.89 and 0.87).

## Part 13: initialization against data order on Marin's stack (exploratory)

`delphi_seed_grid.py`, `results/delphi_seed_grid.json`. Public W&B group `delphi_3e18_seed_replicates_20261023` (Calvin Xu, issue 6611): two mixtures, each run at 4 data seeds by 2 trainer seeds, one run per cell, Delphi 3e18. Exploratory: the protocol was written after the trainer effect was seen.

- Share of one run's variance, Paloma-16 macro loss: data seed 37% and 18%, trainer seed 47% and 64%, residual (interaction plus rerun noise, so the interaction is at most this) 16% and 18%. Across the four macros the residual ranges from 10% to 45% and is never the largest part in 8 of 8 arm-metric cells. Q6 (PyTorch, Part 7) put 49% to 66% in the interaction. This grid does not resolve the difference: Q6's bootstrap gives residual shares of 0.01 to 1.00 per arm here, leaving out one data seed gives 0.05 to 0.35, and both arms share the same two trainer seeds. A regime difference explains it as well as a stack difference.
- Trainer seed 1 is lower than trainer seed 0 in all 8 matched pairs per arm (about 0.004 and 0.003 Paloma loss).
- Pairing gives no gain here: the SD of the 8 seed-matched differences is 0.00426 against 0.00428 unpaired (variance ratio 1.01), because the data-seed effects are opposite in the two arms (r = -0.92). Pairing cancels the trainer part and adds the data-seed part back.
- The mixture gap (`c` minus `b1`) is -0.0077 Paloma loss, the same sign in all 8 matched pairs, and above Belay's 0.005 band. A t test with power 0.8 needs 4 runs per arm, or 5 pairs. This checks noise, not Calvin's mixtures.

## Part 14: hinted GSM8K on the Llama swarms (stage 1)

Protocol Part 14 and amendments 14.1 to 14.8. `analyze_p14.py`, `results/p14_stage1.json`. Spend about $25, plus about $10 for the 160M rerun.

Stage 1 failed at Llama 200M/6B. Over all 30 cells the SD of 20 mixtures was 4.2 points and the SD of 10 trainer-seed repeats was 3.9 points: ratio 1.08 (F interval 0.56 to 1.83, bootstrap 0.57 to 3.83) against a rule of 2. Split-half reliability was 0.91, so each model's score is stable. Stage 2 did not run, so nothing here tests transfer across sizes.

The fail rests on one repeat. `proportional_repeat_04` scored 71.1% because 15.5% of its generations gave no final number (1.5% to 2.8% for the other nine repeats). Without it the ratio is 2.03. This is post hoc; the gate result stands.

Scope: one task, one teacher (Tulu 3 8B), H = 0.7 and our mixing rule. It does not show that hinted scores carry no mixture signal. Part 10 (Qwen3 360M, ratio 2.13, F interval 1.11 to 3.62) used another model family and repeats that change only the data seed. The intervals overlap, so the two results do not conflict and do not show which seed adds more noise. Scores sit near 81% at all three sizes, so the teacher sets most of the score.

160M passed, narrowly: all 30 cells (17 rerun unchanged after a download failure), mixture SD 5.2 points, repeat SD 2.3 points, ratio 2.21 (F interval 1.15 to 3.75, bootstrap 1.05 to 3.88), split-half reliability 0.92. Without the one most influential mixture the ratio is 1.48. Stage 1 fails as a whole because 200M/6B fails, so stage 2 did not run.

Separate finding ($0, `results/p14_bpb_mirrors.json`, 100 stage 2 mixtures): same-skill BPB at 160M ranks the same BPB at 200M/6B at 0.85 to 0.91 decision accuracy; cross-skill BPB to math gives 0.54 and 0.65. Sampled runs share a data seed across sizes. This is not a comparison with hinted, which never reached the cross-size test.

## Part 15: which small-swarm score ranks another swarm (exploratory)

Protocol Part 15 and its correction. `size_transfer.py`, `results/size_transfer.json`. $0, CPU. 238 mixtures, one run each. Llama 160M/1.2B (S), Qwen3 358M/1.6B (M), Llama 201M/6B (L), ordered by FLOPs only. Seen before the protocol: both aggregates for all three steps; S to L math, QA and code. An independent recomputation matched 11 cells to 4 decimals.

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

Independent adversarial review: every cell was rescored from the saved generations with the runner's rule and matched; the analysis rerun is byte-identical; joins are by run label (weights agree within 0.0004). No sign flip helps (1 - 0.518 = 0.482).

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

## Part 18: seed repeats already in Marin's public W&B (December 9, CPU, $0; corrected after review)

Script `wandb_seed_groups.py`, output `results/wandb_seed_groups.json`, protocol Part 18 and Amendment 18.1. Groups are runs whose names differ only by a seed token. Descriptive.

**Correction.** The first version of this part said that public runs answer the suggested first step and that most of Will Held's mixtures sit within seed noise. A Fable review showed both were wrong: it read the MoE eval that drops routed tokens instead of Marin's held-out dropless eval, and it missed that Will's repeats branch from one shared checkpoint. The text below replaces it.

- **Public runs do not contain the suggested first step.** There are no 3 to 4 full-seed repeats of one mixture at 1e19 to 3e19 in a normal training regime. What exists:
  - Will's d512 MoE study (`marin_moe`, about 1.0e19 FLOPs logged, about 0.9e19 computed per run): 10 runs of the proportional mixture that share init, trainer seed and the first 10% of training (all start from step 393 of one trunk run trained on the baseline mixture) and differ only in data order after it. Dropless Uncheatable seed SD 0.00045 (95% interval 0.0003 to 0.0008). This is a lower bound on seed noise, not a full-seed repeat.
  - Delphi dense (Rohith): two same-code full seeds per budget. Uncheatable SD on seeds 42 and 62746, pooled over 9e18 to 9e19: 0.0008.
  - One public MoE full-seed pair, `h100-mix25-20260912-d768` against David Lundgren's `h100-mix25-dup-seed1-d768`, about 5.5e19: dropless Uncheatable 0.7607 against 0.7638, SD 0.0022 (1 df; the runs are 3 months apart, so code drift is possible). This is about 5 times the d512 branch SD.
  - Michael Ryan's three full seeds at 1.8e19 (one corpus, `fineweb_edu_10k`, d512, 6 layers): SD 0.021. Their eval loss (4.0 to 4.2) is far above train loss (3.1), so this is not a normal regime; we do not use them.
- **On the dropless metric, Will's mixtures are well separated.** Pooled branch SD 0.0005 (20 df). The three prior-draw mixtures with repeats are 0.011 to 0.013 better than the baseline cluster. Baseline and the four `pre-swap` arms are one mixture in a different order. Because the branch SD understates full-seed noise, seed counts from it are lower bounds.
- **Calvin's groups.** `fiberrep` and `wsd80` (1.1e18, 4 seeds each) give pooled SD 0.0012 to 0.0015. His `prefix_*` runs stop at the learning-rate peak (step 2399 of 3007), so their SD (0.0033) is pre-decay. His `branch_*` triplets are finished 3e18 runs, each from a different prefix seed (SD 0.0017 to 0.0023); the script drops them because `initialize_from` differs.

Limits: few runs per group; Uncheatable is Calvin's byte-weighted aggregate in Part 17 and the W&B macro mean here.

## Part 19: OBE Easy seed spread on the Delphi seed checkpoints (December 9, CPU, $0; corrected after review)

Script `delphi_obe_seed.py`, output `results/delphi_obe_seed.json`, protocol Part 19 and Amendment 19.1. Calvin's 51-task OBE Easy BPB, rebuilt from the Part 9 per-task BPB of the 33 Delphi seed checkpoints (the 51-task list and MMLU groups match Calvin's `tasks.csv`).

- Same-code seeds 42 and 62746, pooled over 9e18 to 9e19 (5 budgets, 5 df): OBE Easy SD 0.0043 (95% interval 0.0027 to 0.0106). This is the same size as Calvin's 3e18 ladder repeats (0.0042, Part 17). The 3e19 pair carries 77% of it, mostly from the 17 MT-MBPP tasks; without that pair the SD is 0.0024.
- On the same pairs Uncheatable SD is 0.0008. OBE Easy is 5.5 times noisier (95% interval 2.0 to 14.6), so it needs about 30 times more seeds for the same gap (4 to 213).
- From 2e20 to 1e22 both SDs fall about 2 times (OBE Easy 0.0021, Uncheatable 0.0004), with the same ratio near 5. The single-pair SDs are too noisy to say whether either falls inside 9e18 to 9e19.
- Seeds per arm for 80% power on OBE Easy at 9e18 to 9e19 (t-test): about 5 for a 0.01 gap, 13 for 0.005, 75 for 0.002, each with a wide interval.

Limits: one same-code pair per budget; our scorer, gated against Marin's harness on one Delphi checkpoint (max per-task difference 0.0032 on a 100-item sample; a constant offset cancels in an SD).

**What Parts 18 and 19 mean for the suggested first step.** It has not been run in public. The nearest data says: at 1e19 to 1e20 the full-seed Uncheatable SD is about 0.001 to 0.002 (Delphi dense pairs, one MoE pair), data-order alone gives about 0.0005 on Marin's MoE, and Calvin's OBE Easy objective is about 5 times noisier than Uncheatable. Mixture gaps of 0.01 or more are visible with one or two seeds on Uncheatable. Gaps of 0.002 need tens of seeds on OBE Easy. A run of 3 to 4 full seeds of one mixture at 1e19 to 3e19 would still be the first direct measurement.

## Part 20A: BPB two-stage baseline on Delphi GSM8K, with Paloma BPB (December 9, CPU, $0)

Script `two_stage_baseline.py` (imports Marin's `hinted_fit.py` at `608b301284` unchanged; fetches the paper data at run time), outputs `results/two_stage_baseline_gate.json` and `results/two_stage_baseline.json`, protocol Part 20. 20B (the Mix25 OlympiadBench gap that #11870 names) and Part 21 have not run; they wait for Deepak's approval of their deviations.

- **Gate passed.** Our call of Marin's code reproduces Marin's and the paper's Delphi numbers to 4 decimals (15 of 15): two-stage error at 1e23 of 0.1628 to 0.2364, sigmoid and ensemble errors as in `reproduce_paper.py`.
- **The BPB input does not matter.** With Paloma macro BPB (the input #11867 and #11870 name), c4_en BPB, Uncheatable BPB or the reference-solution BPB that Marin ran, the two-stage error at 1e23 differs by at most 0.02.
- **Primary result: the two-stage baseline is worse than the hinted ensemble.** On the 12-rung seed-mean ladder with rungs up to 6e20 fitted (Marin's headline row), error minus ensemble error = 0.21 (95% interval 0.17 to 0.22, 100 problem resamples). It is also worse at the other two preregistered rows (0.14 and 0.13), worse than the sigmoid baseline by 0.009, not separated from masking alone, and better than truncation alone by 0.02.
- **Where the error is.** The power law forecasts the 1e23 Paloma BPB almost exactly (0.8557 against 0.8549). Almost all of the error is in the link from BPB to accuracy, which is fitted on unhinted accuracies below 0.08 and so cannot see the rise to 0.26.

What this means for Marin: on Delphi, swapping the BPB input to Paloma does not change Marin's conclusion that the hinted ensemble beats the two-stage baseline. The baseline fails in its link, not its loss forecast, so the BPB source is not the problem. This was the forecast written before the data. It does not cover the Mix25 and Snowflake testbeds, where the baseline column is still missing.
