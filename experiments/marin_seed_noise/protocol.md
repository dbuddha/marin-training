# Seed-noise forecast protocol

Author: Deepak Buddha. Fixed November 18, 2026, before any fit. Design rationale is in [analysis/design.md](../../analysis/design.md).

## Question

Does training-seed noise in evaluation scores follow a law in compute that forecasts held-out larger runs better than simple baselines?

## Data

- **DataDecide.** `allenai/DataDecide-eval-instances` revision `23f3b2e`, recipes `c4`, `dclm-baseline`, `dolma1.7`, `falcon-with-cc` and `fineweb-edu`.
  - Each seed is read at the largest step that all three seeds of a recipe and size share.
  - Fit sizes: 150M, 300M, 530M. Held out: 1B (primary) and 750M (secondary; its shared step is mid-schedule).
  - Compute: C = 6ND, with nominal N and D = step × 100N / (final step of seed 2).
  - Reference run for single-run quantities: seed 2.
- **Delphi GSM8K.** `tatsu-lab/hinted-scaling-laws` commit `c0490e5`, `data/results/rollouts/gsm8k__*.csv` and `models.csv`.
  - Fit rungs: 3e18, 9e18, 2e19, 3e19, 5e19, 9e19, 2e20, 3e20, 6e20, each with 3 seeds.
  - Held out: 1e21 and 1e22. 1e23 has one seed and is unused.
  - Compute: the `capability` column, log10 of recorded FLOPs.
  - Reference run: seed `original`, or `0` where `original` is absent.

## Metrics

- **DataDecide primary.**
  - Tasks: ARC-Easy, HellaSwag and MMLU (57 subjects pooled).
  - Score 1: accuracy under each task's `primary_metric`.
  - Score 2: gold-choice log-probability per character.
  - Secondary: the other seven tasks.
- **Delphi primary.** Logit-mixing hint level 0.7.
- **Delphi secondary.** Masking at 0.5, logit mixing at 0.5 and 1.0, and unhinted accuracy.
- **Amendment.** The design note listed unhinted GSM8K accuracy as primary. It was moved to secondary before fitting, because unhinted accuracy is 0.45% to 2.1% on every fitting rung. The hint levels were chosen after viewing per-seed accuracy at 3e18 and 3e20 only.

## Seed variance

- For each run, the score y is the mean over questions.
- s² is the sample variance of y across the three seeds (2 degrees of freedom).
- For GSM8K, the expected rollout variance of y, v = Σ x(1 - x) / ((R - 1) n²), is added to the model variance. Here x is a question's pass rate over R rollouts. The forecast target is the seed component.

## Forecasts

- **F1.** log σ² = a + b log10 C, fit by maximum likelihood, assuming s² ~ (σ² + v) χ²₂ / 2.
- **F2.** σ² = c² SE², where SE is the item-sampling standard error of one reference run. Fit c² by maximum likelihood.
- **Baselines.**
  - B1: σ = SE of the reference run at the target.
  - B2: σ² = the estimated seed variance at the largest fitting rung.
  - B3: σ² = the mean estimated seed variance over fitting rungs.
- **Oracle.** The observed held-out variance.
- **Pooling.** DataDecide fits pool the five recipes and assume one σ per size, task and score.

## Scoring

Score held-out rungs by the χ² log-likelihood of each observed s². Report:

- The log-ratio |log(s / σ̂)|.
- Coverage of the 90% predictive interval for s². It comes from 4,000 draws: parameters from the asymptotic normal of the fit, then the χ² noise.
- Baseline-to-oracle gap: the oracle log-likelihood minus the best baseline's log-likelihood.

## Part 2: eval selection under seed noise

Added November 19, before any decision outcome at 1B was computed.

**Question.** Calvin Xu's: with the same number of training runs, does one eval chosen from small-run noise estimates recover the 1B winner as often as the aggregate of many evals?

**Data.** All 25 DataDecide recipes, read at shared steps as above.

**Ground truth.** For each recipe pair, the sign of the difference in 3-seed mean OLMES macro accuracy (10 tasks, primary normalization) at 1B.

**Rules compared.** Each rule runs at 530M with k seeds per recipe, k = 1 and k = 3.

- **Aggregate:** macro accuracy over the 10 tasks.
- **SNR-selected single eval:** the task and score (accuracy or gold log-probability per character) with the highest signal-to-noise ratio. SNR is the SD across recipes of the recipe means, divided by the pooled seed SD. It is computed only at 150M and 300M.
- **Hindsight-best single eval:** a cheating upper bound.
- **Per-task results:** reported for every single eval.

**Metric.** Decision accuracy over all recipe pairs. The interval is a 95% percentile bootstrap that resamples recipes (2,000 draws, seed 221). The primary contrast is SNR-selected single eval minus aggregate, at k = 1.

**Secondary: gate thresholds.** For confident calls, compare the accuracy and the share of pairs called under three thresholds:

- the unpaired item-SE rule;
- a fixed relative band;
- the F2 ratio rule calibrated at 150M to 300M.

**Amendment, November 19, before any Part 2 outcome was computed.** The checkpoint listings show no step shared by all recipes and seeds at 530M or 750M. Some recipes' seeds stop at step 22500 (530M) or 11250 (750M). Comparing recipes at different training phases would be unfair, so:

- **Decisions** are made at 300M, step 45000 (primary), and at 150M, step 37500 (secondary). Both steps are shared by every recipe and seed, at about 98% of training.
- **SNR** is computed at 150M only.
- **Truth** stays at 1B, step 69369.
- **Data** is read by `extract.py --common` into `datadecide-extract-common/`.
- **530M and 750M are not used in Part 2.**

**Amendment 2, November 19, before any Part 2 outcome was computed.**

- **Inclusion rule.** A recipe is included only if all three seeds exist at all three common steps.
- **Excluded.** `dolma1.7-no-math-no-code`: its 1B seed 4 has a single checkpoint, at step 57500.
- **Fixed.** Two Falcon recipes have a capitalized top-level folder inside their archives. The extractor now reads that folder name.
- **Result.** 24 recipes, 276 pairs.

**Delphi.** Marin's suite on the public 1e21 and 1e22 seed triples gives seed SD, item SE and their ratio for Marin's own metrics. It is checked first against Marin's published default-seed values in `delphi-blog-data`. Delphi has no recipe pairs, so it informs thresholds, not decision accuracy.

## Order

1. Extract the data.
2. Fit on fitting rungs only.
3. Write `forecasts/*.json` and commit them.
4. Read held-out rungs and score.

A failed forecast is reported as committed. Refits are labeled as refits.
