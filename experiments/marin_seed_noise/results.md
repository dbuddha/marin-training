# Seed-noise results

Author: Deepak Buddha. November 18, 2026.

- Forecasts committed in `16de03c` (21:38 UTC) under [protocol.md](protocol.md).
- DataDecide held-out sizes scored afterward with `score.py datadecide`. Raw scores are in `results/datadecide.json`.
- The Delphi GSM8K forecast is committed and not yet scored.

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

1. **No usable compute law.** The power law in compute (F1) does not beat the baselines at 1B. Its 90% intervals miss the observed spread for log-probability scores. Kill criterion 2 in [red-team.md](../../analysis/red-team.md) is met, so no compute law is claimed for DataDecide or for Delphi.
2. **Item SE is a poor stand-in for seed noise.** Treating the item-sampling SE as the seed-noise level (B1, the assumption behind unpaired tie rules) has by far the worst score. The failure is concentrated in log-probability scores, where seed noise far exceeds item SE.
3. **One ratio from smaller runs works best.** A single ratio of seed variance to item variance, learned on smaller runs (F2), has the highest summed score at 1B and beats the best baseline in 11 of 20 groups. The margins are small.
4. **Little headroom.** The best simple baseline is within 1 log-likelihood unit of the pooled oracle in 13 of 20 groups at 1B. Five recipes with three seeds each leave little room to tell forecasting methods apart.

## Exploratory observations (not part of the committed test)

- **Seed noise depends on training phase.** Seed SD is largest where the shared checkpoint sits before the end of the learning-rate schedule: 530M at 89% of its schedule and 750M at 43%. It is smaller at 150M and 300M (98%) and at 1B (100%). For ARC-Easy log-probability the pooled seed SD runs 0.044, 0.016, 0.099, 0.076 and 0.062 from 150M to 1B. A law in compute alone cannot represent this. Checkpoints must be compared at the same schedule phase.
- **The ratio depends on the metric.** For accuracy on large benchmarks (HellaSwag, MMLU) seed SD is 0.3 to 0.7 times the item SE, so an item-SE tie rule is conservative there. For gold log-probability it is 1.1 to 12 times the item SE, so an item-SE rule would call many seed differences real.
- **The same holds on Delphi fitting rungs.** On hinted GSM8K (logit mixing at 0.7, fitting rungs only), seed SD ran 0.6 to 5.1 points, against item SEs of 1.0 to 2.0 points and rollout SDs of 0.3 to 0.4 points.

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

## Limits

- Only three fitting sizes.
- Three seeds per recipe and size.
- One model family.
- Fitting sizes at different schedule phases.
- Nominal parameter counts in the compute axis.
- The pooled oracle assumes equal noise across recipes.

## Next

1. **Score the committed Delphi GSM8K forecast.** Deepak may first post it publicly.
2. **Report F2, the ratio rule, as the main practical result**, and test it on Delphi.
3. **Run H2 and the gate on DataDecide recipe pairs.**
4. **Add multiple-choice Delphi evaluations** if the seed checkpoints arrive.
