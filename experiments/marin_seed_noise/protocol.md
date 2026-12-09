# Seed-noise forecast protocol

Author: Deepak Buddha. Fixed November 18, 2026, before any fit.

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

## Part 3: eval selection on Marin swarms

Added November 22, 2026, before any metric value in the swarm data was read.

**What was read first.** The dataset card, `MANIFEST.json`, column names, and the design columns: run labels, mixture ids, seeds, sizes, tokens, FLOPs, methods, and which values are null. No `bpb__*` value, no `ladder_accuracy` value and no `fits_*` table was read. The `fits_*` tables include the authors' own task SNRs.

**Question.** Calvin Xu's question from Part 2, on Marin's own mixtures: with the same training runs, does one eval chosen by small-run SNR rank mixtures at a larger run as well as the aggregate does?

**Data.** `Calvin-Xu/mariner-data` revision `836a894` (Apache-2.0; tables built by code commit `e23a974`), sent by Calvin Xu on November 22. It is stored in the git-ignored `experiments/marin_mixture_research/data/mariner-data/`. Every metric is bits per byte (BPB); lower is better.

### 3A (primary): the Llama swarm pair

- **Small rung.** `swarm_llama_160m_1p2b`: 157M parameters, 1.20B tokens, 1.13e18 FLOPs, peak learning rate 0.02.
- **Large rung.** `swarm_llama_200m_6b`: 201M parameters, 6.0B tokens, 7.24e18 FLOPs, peak learning rate 0.01.
- **Mixtures.** The 238 `sampled` designs, `run_00002` to `run_00239`, matched by `run_label` and checked by `mixture_id`. 28,203 pairs. Secondary: all 280 shared mixtures, which add 3 baselines and 39 single-bucket removals.
- **Noise.** The 10 `proportional_repeat` runs at each rung. They vary the trainer seed (10000 to 10009); the data seed is unset.
- **Caveat.** The large rung trains 5 times more tokens, so small buckets repeat more. A ranking change between rungs can come from repetition as well as model size. That is part of which mixture wins at scale, and it is not corrected.

**Truth.**

- **T1 (primary).** The sign of the `bpb__obe_easy` difference at the large rung.
- **T2.** The sign of the `bpb__uncheatable` difference at the large rung.
- **T3 (task split).** The sorted ids of the 51 OBE Easy tasks are permuted once by `numpy.random.default_rng(221).permutation`. The first 26 are half A and the other 25 are half B. Truth is the mean BPB of half B at the large rung. The rules see only half A.

**Rules.** Each rule decides at the small rung with one run per mixture.

- **R1, aggregate.** The target's aggregate at the small rung: `bpb__obe_easy` for T1, `bpb__uncheatable` for T2, and the mean of half A for T3. Every task here is a BPB, so R1 is also the mean of log-probability scores.
- **R2, SNR-selected single task.** The candidate with the highest SNR at the small rung. SNR is the SD of the task's BPB across the 238 sampled designs divided by its SD across the 10 repeats. Candidates are the target's components: the 51 OBE Easy tasks for T1, the 7 Uncheatable corpora for T2, and half A for T3.
- **R3, top-5 SNR mean.** The mean BPB of the 5 highest-SNR candidates, for T1 and T3.
- **R4, hindsight-best single task.** A cheating upper bound.
- Decision accuracy is also reported for every candidate task.

**Metric.** Decision accuracy over pairs, computed as in Part 2 (`accuracy` in `select_evals.py`). The interval is a 95% percentile bootstrap that resamples mixtures (2,000 draws, seed 221). Picks are fixed before the bootstrap.

**Primary contrast.** R2 minus R1, on T1.

**Readings, fixed now.**

- **Replicates Part 2.** The upper end of the 95% interval is below 0.
- **Supports one eval.** The lower end is above -0.02.
- **Inconclusive.** Anything else.
- The same readings are secondary for R3 minus R1 on T1, and for R2 minus R1 on T2 and T3.
- **Amendment, November 22, before any outcome.** The first two readings can both hold, when the interval lies inside (-0.02, 0). Then both are reported: the single eval is worse than the aggregate, but by less than 2 points.

**Target noise.** σ is the SD of `bpb__obe_easy` over the 10 large-rung repeats. Clear pairs have a T1 gap above 3·√2·σ. Every rule is also scored on clear pairs. An approximate noise ceiling is the mean over pairs of Φ(|gap| / (√2·σ)).

**Noise table, descriptive.** For each of the three swarms and each task: SD across repeats, SD across sampled designs, and their ratio (SNR). Also the repeat SD of both aggregates at each rung.

### 3B (descriptive): the ladder

- **Mixtures.** The 6 mixtures in `ladder`: proportional, UniMax-8, and the MARINER and Olmix proposals for each objective. 15 pairs.
- **Decide at 3e18** (Qwen3, 358M parameters, 1.58B tokens). Use each mixture's own trainer-seed-0 run in `ladder`; for proportional that is data seed 660700, not a swarm repeat. Secondary: the mean over all of a mixture's 3e18 runs that have every task value.
- **SNR** from `swarm_qwen3_360m_1p6b`: its 238 sampled designs and 10 repeats.
- **Truth at 1e21** (3.38B parameters, 46.3B tokens), one run per mixture: T1 and T2 as in 3A. `ladder_accuracy` gives a third target for its 4 runs (6 pairs): mean accuracy over the 51 tasks.
- **Rules.** R1 to R4 as in 3A.
- **Caveat.** The MARINER and Olmix proposals were optimized for the small-scale aggregates, so R1 at 3e18 is biased toward them.
- 15 pairs cannot separate the rules, so no reading is fixed. Report correct pairs out of 15.

### Exclusions and outputs

- A mixture is dropped from a rule if a value the rule needs is null. Counts are reported. Every swarm run has all 58 task values, so none is expected in 3A.
- Script: `experiments/marin_seed_noise/swarm_select.py`. Output: `results/swarm_selection.json`. Results go in `results.md` under Part 3.
- Order: commit this section, then write the script and run it once. Code fixes after the first run are listed as amendments with their commits.

## Part 4: 10-seed per-question evaluation on Marin swarms (Calvin's repeats)

Added December 1, 2026, before any GPU run on Calvin's repeat checkpoints. Amended December 1 before the full 30-checkpoint sweep following dual Opus 5.5 and Neon xhigh red-team audits.

**Question.** With 10 repeat runs (9 degrees of freedom instead of 2) on Marin's own swarm models (`Llama 160M/1.2B`, `Llama 200M/6B`, `Qwen3 360M/1.6B`), how much of benchmark seed variance is global seed shift versus seed-by-item interaction, and what false-positive rate do unpaired and paired item-SE tie rules produce across the 45 same-recipe pairs per swarm?

**Checkpoints and seed semantics.** The 10 `proportional_repeat_00` through `proportional_repeat_09` folders in `Calvin-Xu/mariner-swarm-llama-160m-1p2b`, `Calvin-Xu/mariner-swarm-llama-200m-6b`, and `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b` (30 checkpoints total, exact commit SHAs pinned in `pod/manifest_pins.json`). Repeat semantics verified from `mariner-data`: Llama `160M/1.2B` and `200M/6B` vary `trainer_seed` (`10000..10009`) with `data_seed` unset (initialization + data order), whereas Qwen3 `360M/1.6B` fixes `trainer_seed = 0` and varies `data_seed` only (`669400..669409`, data order only).

**Exact evaluator.** `allenai/OLMo-Eval` pinned at commit `b0cb464f19dbe0cbcfddd8d19afab9cc8257d99c` (matching `mariner-data/data/tasks/tasks.csv`), evaluating the exact 51 OlmoBaseEval Easy BPB tasks listed in `tasks.csv`, using each checkpoint's own tokenizer, BF16 inference, and saving per-instance continuation BPB (`instance_metrics["bits_per_byte"]["bits_per_byte"]`).

**Pilot and fidelity gates (before the full 30-checkpoint sweep).**
- Run `proportional_repeat_00` of `llama-160m-1p2b` twice (A/A repeat).
- Gate 1 (determinism): max absolute ID-matched per-question BPB difference across identical weights <= `1e-4`.
- Gate 2 (fidelity to Calvin's published table): require **51 of 51** tasks matched against row `proportional_repeat_00` of `swarm_llama_160m_1p2b.csv`, aggregate OBE Easy BPB diff <= `0.003` (target <= `0.002`), and Spearman >= `0.999`. If the CLI fails Gate 2 (for example because Marin ran `marin.evaluation.olmo_base_eval`), diagnose or stop after the pilot rather than running the 30-checkpoint sweep.
- Post-sweep Gate 3 (SD fidelity): verify that our 10-repeat SDs match Calvin's published repeat SDs in `mariner-data` before interpreting per-question variance ratios.

**Primary per-question estimands (requiring all 10 seeds per swarm, unavailable from Calvin's task-mean CSV).**
1. Two-way crossed random-effects decomposition ($\sigma_{\text{seed}}^2$, $\sigma_{\text{item}}^2$, $\sigma_{\text{inter}}^2$, and global seed share $\sigma_{\text{seed}}^2 / (\sigma_{\text{seed}}^2 + \sigma_{\text{inter}}^2 / N)$) on each of the 51 OBE Easy tasks and their aggregate across all 3 swarms.
2. Empirical unpaired vs paired item-SE false-positive rate (nominal 5%) across all $\binom{10}{2} = 45$ same-recipe seed pairs in each swarm (directly testing the Marin `#10197` paired-SE question at 9 df).
3. Direct contrast between init+data noise (`Llama`) and data-order-only noise (`Qwen3`) in global seed shift share and paired FPR.

## Part 5: Full 11-rung Delphi seed ladder (Marin suite + two blind tasks)

Added December 1, 2026, before any GPU run on the 27 checkpoints from `3e18` to `6e20` or on the two new blind tasks. Amended December 1 before launching `small_all` following dual Opus 5.5 and Neon xhigh red-team audits.

**Data.** All 27 checkpoints from `3e18` to `6e20` (20 `rohithck/delphi-*` + 7 `marin-community/delphi-*`, exact commit SHAs pinned in `pod/manifest_pins.json`), combined with the 6 `1e21` and `1e22` checkpoints (`33` checkpoints = `11` rungs x `3` seeds). Because W&B audit (`delphi_wandb.py`) showed same-config run-to-run drift between the Feb 2026 `isoflop-*` seed-0 runs and the Sept 2026 `#10555` repeats at 7 rungs (`3e18`..`3e20`), every analysis reports **same-codebase pairs (`42 vs 62746`, plus clean 3-seed rungs `5e19`, `6e20`, `1e22`)** separately from **mixed-codebase 3-seed triples**.

**Exact evaluator and pinned metrics.** Marin's pinned `stanford-crfm/lm-evaluation-harness` (`d5e3391f`), BF16 weights, `--seed 0,0,0,0` (matching Levanter's `fewshot_random_seed=0`).
- **MMLU 0-shot (`mmlu_sl_verb`):** macro-over-subjects for Marin fidelity checks; micro-over-14,042-items for crossed random-effects and item SE, matching Nov 19. MMLU 5-shot is omitted on `3e18`..`6e20` (near-chance at 25-27% while dominating GPU time).
- **GSM8K 5-shot BPB (`logprob_gsm8k_5shot`):** mean per-document BPB (`-ll / (target_bytes * ln 2)`). Also re-scored on `1e21`/`1e22` with `--seed 0,0,0,0` alongside `blind_heldout` so fit and held-out rungs share identical few-shot prompts.
- **HumanEval 10-shot BPB (`logprob_humaneval_10shot`):** reported as this harness only (known `+0.07` to `+0.21` BPB offset vs Marin's published value; Pilot A confirmed `--seed 0,0,0,0` matches GSM8K to `-0.000049` and MMLU 0-shot `choice_logprob` to `+0.000318` at `3e18`, with `max_abs_diff = 0` across 41,985 A/A items).
- **Blind preregistered tasks (`hellaswag` 0-shot, `arc_easy` 0-shot):** pinned metrics are `acc_norm` (matching OLMES/DataDecide) and `gold_lpc` = `ll[gold] / arg_cont_chars[gold]` (exact post-preprocess continuation character length from `arguments`).

**Blind forecast protocol and guard.**
- Evaluate ONLY `3e18`..`6e20` first (`small_all`).
- Fit `F1` (log-variance power law in compute), `F2` (learned variance ratio `c^2` times target item SE^2), and baselines `B1`..`B3` on `3e18`..`6e20` (both same-codebase `42 vs 62746` and 3-seed), commit `forecasts/delphi_blind.json`, and pass its commit hash and forecast file to `run_delphi_ladder.py blind_heldout --forecast-sha=<sha>` (blind order established by git commit timestamp `09:15:53 UTC` prior to first held-out output at `09:20:19 UTC`).
- Score `1e21` and `1e22` blindly under the Part 1 chi-square log-likelihood rule. Note: 8 held-out cells ($\chi^2_1$ on same-codebase `42 vs 62746`, $\chi^2_2$ on all 3-seed) have limited power to separate F1 from B3; report plug-in 90% coverage and crossed random-effects + paired FPR across all 11 rungs.

## Order

1. Extract the data.
2. Fit on fitting rungs only.
3. Write `forecasts/*.json` and commit them.
4. Read held-out rungs and score.
   
A failed forecast is reported as committed. Refits are labeled as refits.

## Part 6: Document/Window Paloma-16 Decomposition & Controlled Post-Training Generative Variance

Added December 2, 2026, before any Part 6 GPU run, incorporating dual Opus 5.5 and Neon xhigh red-team audits. CS221 report `notes/marin/final/final.pdf` remains frozen at `e9c34e2` (zero risk to the December 4 submission).

### Part 6A: Paloma-16 per-document and per-window decomposition on official Marin checkpoints

- **Data:** Raw-text `allenai/paloma` `val` splits across all 16 Marin subsets (101.4 MB total, tokenized with each checkpoint's own tokenizer; NOT `mlfoundations/paloma_validation`, which stores GPT-NeoX token IDs).
- **Checkpoints:** All 30 Calvin MARINER repeat checkpoints (3 swarms x 10 seeds = 27 df total) plus clean same-codebase Delphi triples (`3e18`, `5e19`, `6e20`, `1e21`, `1e22`, or all 33 Delphi checkpoints if Pilot Gate 6A shows full 16-subset scoring takes under 12 GPU-hours total).
- **Pilot Gate 6A (before full sweep):** Score `delphi-3e18-default` and `delphi-1e22-default` (and `1e22-seed42` vs `1e22-seed62746`) using exact Levanter fixed-chunk packing (`max_seq_len=4096`, `block_cross_document_attention=True`, EOS appended per document). Verify per-subset loss against `pod/paloma_wandb_ref.json` (specifically `ptb` and `wikitext_103`) within `<= 0.01` nats/token (target `<= 0.005`) and check `seed42 - seed62746` subset differences match W&B direction and scale.
- **Statistical decomposition:** Because `ptb` validation is 1 document (90k tokens) and `wikitext_103` is ~60 documents, report BOTH:
  1. Document-level token-weighted ratio-estimator variance ($w_d = L_d / \sum L_j$, $N_{\text{eff}} = (\sum L_d)^2 / \sum L_d^2$, sandwich unpaired and paired SEs) in both nats/token and BPB (`S_{s,d} / (bytes_d * ln 2)`).
  2. Non-overlapping 1,024-token window crossed random effects with lag-1 autocorrelation / block-bootstrap correction across all 16 subsets.
  3. **Token-class split (mechanism test for `ptb` and `wikitext_103`):** Split per-token NLL into formatting/markup artifacts (`<unk>`, ` N `, `@-@`, `@,@`, `@.@`, numeric/punctuation templates) vs natural text to test whether artifact-copying instability drives the 42% to 68% variance share.
  4. Same-recipe false-positive rates under BOTH unpaired/paired item SEs AND Belay's actual fixed `+-0.005` band rule.

### Part 6B: Four-way generative variance decomposition (CPU + 12-seed controlled SFT)

- **6B-CPU ($0, complete in `results/part6b_cpu_hinted_3way.json`):** Three-way `(seed x item x rollout)` ANOVA on local `tatsu-lab/hinted-scaling-laws` (256 GSM8K items x 64 rollouts x 33 Delphi checkpoints) plus `(N, K)` MDE80 grid for fixed-checkpoint (`marin#12657`) vs 1v1 recipe comparisons. Confirmed unhinted Delphi GSM8K sits at floor (1.8% to 7.4%), so no GPU rollouts are wasted on under-trained Delphi base checkpoints.
- **6B-GPU (controlled 12-seed post-training SFT):**
  - Base model: `Qwen/Qwen2.5-1.5B` (public, ungated, Apache-2.0) fine-tuned with full SFT on `openai/gsm8k` train + `hendrycks/math` (or `DigitalLearningGmbH/MATH-lighteval` train) across **12 independent training seeds** (`11 df`, **66 correlated same-recipe pairs**).
  - **Pilot Gate 6B:** Verify 1 seed lands cleanly in the 45% to 75% non-floor accuracy regime on GSM8K test (1,319 items) and >= 15% on MATH-500 (500 items), and measure exact training + vLLM wall-time before launching all 12 seeds.
  - **Evaluation (all 12 checkpoints via vLLM):** (a) **Two shuffled-batch greedy (`T=0`) A/A passes** per checkpoint (isolating vLLM continuous-batching serving nondeterminism, `marin#10740`); (b) **`K = 16` stochastic rollouts (`T=0.6, top_p=0.95`)** per item on GSM8K (1,319) and MATH-500 (500).
  - **Primary outputs:** Exact 4-way variance decomposition of `avg@K` into training-seed shift $u_s$ (`11 df`), vLLM serving noise, rollout sampling noise vs $K \in \{1, 2, 4, 8, 16, \infty\}$, and item/interaction noise; exact hypergeometric `pass@k` curves; and paired vs unpaired item-SE FPR across all 66 same-recipe generative pairs.

## Part 7: Controlled Multi-GPU Pretraining (5-Component Causal Factorial, Common Random Numbers, and Scale Check)

Added December 2, 2026, before any Part 7 GPU run, incorporating dual Opus 5.5 and Neon xhigh red-team audits. All runs execute on a single pinned PyTorch/CUDA container and identical GPU SKU (zero codebase/hardware drift), using locally pretokenized mmap pools from ungated `HuggingFaceFW/fineweb-edu` and `mlfoundations/dclm-baseline-1.0` with the Llama-3 128k tokenizer and Liger fused linear cross-entropy.

- **Primary metric:** Final-step Paloma-16 macro loss (in Llama-3 nats/token, matching Belay's `+-0.005` band and `bethehand`'s `0.0016` SD), with Paloma-14 macro loss and 51-task OBE Easy BPB (`score_calvin_fast.py`) as secondary metrics.
- **Model shape (Belay `d512`-matched dense Llama):** `d_model=512`, `n_layers=8`, `n_heads=8` (`head_dim=64`), `ffn=1536` (SwiGLU), RMSNorm, RoPE, `dropout=0.0`, tied 128k Llama-3 embeddings (`~25.2M` non-emb + `65.7M` tied emb = `~90.9M` active params), global batch size `128` x `2048` = `262,144` tok/step via gradient accumulation, cosine LR decay to 10%, trained for `0.40B` to `0.50B` tokens (~1,526 to 1,907 steps; exact token count locked by Pilot Gate 7A so each run takes `0.40` to `0.75` GPU-hours).
- **Strict RNG isolation and determinism:** Every deterministic arm sets `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.benchmark=False`, no `max-autotune`, and deterministic SDPA/attention. Initial weights `init_s{i}.pt` are generated on CPU per parameter name `(init_seed, param_name)` so adding QK-Norm cannot shift shared-layer RNG (`max|W_diff| == 0` asserted). Packed sequence orders `order_d{j}.npy` are pre-built on CPU from isolated generators; step-0 weight hashes and batch token hashes are logged and verified on every run.
- **Pilot Gate 7A (<= $8 on 1 GPU before multi-GPU launch):**
  1. Verify deterministic kernels work cleanly without FlashAttention errors and measure exact sustained tok/s and GPU-hr/run on the target GPU SKU (comparing H100 SXM vs RTX PRO 6000 $/TFLOP if needed).
  2. Run two 200-step deterministic controls and verify **SHA-256 bit-exact weight equality** (`diff == 0`).
  3. Verify `QK-Norm` loads `init_s{0}.pt` with `max|W_diff| == 0` on all shared tensors, and verify 1 pilot pair (`seed 999`, outside all test seeds) of each Part 7B variant finishes without NaN/divergence.
  4. Lock exact token budget $D$ and cut rules before multi-GPU launch so total remaining GPU spend stays strictly inside Deepak's `$1,000` project ceiling (`<= $850` new spend) and finishes before Dec 3, 18:00 UTC.

### Part 7A: 5-Component Causal Decomposition of Pretraining Seed Noise (72 runs at `d512`, seeds `0..5` and `50..61`)

1. **Crossed `6 x 6` `(init, data)` deterministic grid (36 runs, `init 0..5` x `data 0..5`):** Exact unbiased two-way ANOVA separating weight initialization main effect $\sigma^2_{\text{init}}$, data-order main effect $\sigma^2_{\text{data}}$, and chaotic interaction $\sigma^2_{\text{init}\times\text{data}}$ (30 conditional df per axis; pooled across 16 Paloma subsets + 51 OBE Easy tasks for tight bootstrap CIs).
2. **Fresh 12-pair Deterministic No-Op Null A/B (24 runs, fresh seeds `50..61`):** Baseline (fused QKV projection) vs mathematically identical No-Op twin (split Q, K, V projections initialized bit-identically from the fused matrix, identical data order, deterministic kernels). Directly measures Belay's exact `+-0.005` false-win rate under true zero effect, how fast bit-level refactoring reaches full seed divergence ($\|\theta_A(t)-\theta_B(t)\|/\|\theta_A(t)\|$), and whether same-seed pairing cancels noise under a no-op code refactor.
3. **Standard Non-Deterministic BF16 Hardware Repeats (12 runs):** 2 standard non-deterministic BF16 runs on each of the 6 diagonal grid cells `(0,0)..(5,5)` (6 df across 6 distinct trajectories), measuring the single-GPU CUDA `atomicAdd` lower bound $\sigma^2_{\text{hw}}$ and the theoretical ceiling $1 - \sigma^2_{\text{hw}} / \sigma^2_{\text{total}}$ on CRN under standard GPU kernels.

### Part 7B: Common Random Numbers (CRN), Slot-Replacement Coupling, and Prospective Stopping Demo (90 runs at `d512`, fresh disjoint seeds `100..119`, amended Dec 2 before run 1 of Part 7B started)

Amended December 2, 2026 before any Part 7B run started (0/90 started): Pilot and early Part 7C runs showed that a 100% FineWeb-Edu baseline makes Paloma subsets (`4chan`, `gab`, `twitterAAE`) out-of-distribution (`Paloma-16 = 4.90`, `SD = 0.00885`) and turns a 0%->10% DCLM addition into an artificial `-0.285` domain-coverage shock rather than a realistic Marin Data Belay mixture tweak. Part 7B therefore uses a realistic diverse **`50% FineWeb-Edu + 50% DCLM`** baseline across strictly disjoint fresh seeds (`100..119`, zero leakage from Part 7A) and tests a realistic subtle **5% weight shift (`45% FWE + 55% DCLM`)** with zero-phase-slip fixed-stride Slot-Replacement Coupling (122 of 128 batch slots = 95.3% bit-identical at every step across both corpora). Four deterministic arms at `n = 20` matched `(init_seed, data_seed)` pairs (80 runs, >82% power at $\rho_{\text{CRN}} = 0.60$) plus 10 naive uncoupled mixture runs = 90 runs:
1. **Fresh Baseline (`n = 20`, `50% FineWeb-Edu + 50% DCLM`, `dclm_frac = 0.50`).**
2. **Belay Arch (QK-Norm, `n = 20`, `50/50` mix):** Bit-identical shared initial weights + bit-identical data order.
3. **Belay Optim (AdamW `beta2 = 0.99` vs `0.95`, `n = 20`, `50/50` mix):** 100% bit-identical initial weights + 100% bit-identical data order.
4. **Data Belay (Slot-Replacement Coupled `45% FWE + 55% DCLM`, `n = 20`, `dclm_frac = 0.55`):** Fixed-stride slot coupling keeps slots `0..57` (FWE) and `64..127` (DCLM) bit-identical to Baseline at every step, swapping only slots `58..63` (6 of 128 slots = 4.7% shift, zero stream phase-slip).
5. **Naive Uncoupled `45% FWE + 55% DCLM` (`n = 10`, seeds `100..109`):** Same `init_seed` as Baseline, independent shuffled 45/55 stream, directly testing whether Slot-Replacement Coupling beats naive mixing on $\rho_{\text{CRN}}$ (`marin#11582`).

- **In-loop trajectories:** Evaluate a fixed 2M-token stratified Paloma-16 slice in-memory at 5 checkpoints (10%, 25%, 50%, 75%, 90% of steps, logging current LR $\eta(t)$) to measure state correlation $\rho_{\text{CRN}}(t)$ and relative parameter divergence $\|\theta_A(t)-\theta_B(t)\|/\|\theta_A(t)\|$ without saving intermediate checkpoints to disk. Run full Paloma-16 + 51-task OBE Easy BPB at step 100%.
- **Prospective stopping demonstration:** Fit $\sigma_{\text{seed}}$ strictly from Part 7A; report resampled stopping time, variance reduction $1/(1-\rho_{\text{CRN}})$ with bootstrap CI, and sign-error rate across all three real A/B regimes.
- **Divergence exclusion rule:** Pre-register excluding any run whose final Paloma-16 loss exceeds its arm median by `> 0.15` nats (broken/diverged run); always report results both with and without excluded runs.

### Part 7C: Scale-Check Bridge at Calvin's Exact `Llama-160M / 1.2B` Shape (40 runs)

- **Arms (fresh seeds `200..209`):** `n = 10` Baseline + `n = 10` matched Deterministic No-Op Null A/B + `n = 10` matched QK-Norm + `n = 10` matched Slot-Coupled 90/10 (`40` runs total, measured `2.08 H100-hr/run` after Pilot Gate 7A passed at `169k tok/s` `mb=32`). All subsequent BF16 `.safetensors` checkpoints publish to `dbuddha/marin-seed-noise-part7-ckpts` and will be evaluated on both Paloma-16 (full + in-domain subsets `c4_en`, `falcon-refinedweb`, `m2d2_wikipedia`) and Calvin's exact 51-task OBE Easy BPB (`score_calvin_fast.py`).

### Part 8: Marin-Native JAX `grug/fast_track` `d512` Verification (conditional on remaining headroom <= $60)

- After Pod 0 finishes Parts 6A and 6B, test booting Marin's actual `experiments/grug/fast_track` (`d512` JAX + `MuonH`) on H100 (`<= $5` pilot check first). If it runs cleanly on local tokenized data without TPU/GCS dependencies, run 8 to 10 independent seeds plus 8 to 10 matched no-op pairs directly on Marin's own Belay codebase (`<= $60` total) to verify whether our dense-Llama no-op butterfly divergence and CRN results replicate on Marin's exact `grug` + `MuonH` stack.

### Part 9: Corpus Perplexity Versus Downstream Accuracy (committed December 5, 2026, before any Part 9 outcome)

Author: Deepak Buddha. Budget: a new $1,000 RunPod allocation approved by Deepak on December 5, 2026; Part 9 GPU cap `$10` pilot plus `$500` hard stop (pilot included).

**Question.** Do corpus-perplexity rules pick the same recipes as downstream accuracy, and do mixture changes move perplexity and accuracy in the same direction? Motivation: Lourie et al. (2025, `arXiv:2507.00885`) report that downstream scaling from validation perplexity is often unreliable and that the validation corpus can reverse rankings. No earlier part of this study compared corpus perplexity with accuracy.

**Part 9.0, DataDecide (CPU, confirmatory).** Inputs: `DataDecide-ppl-results` (perplexity on 11 corpora: C4, Pile, WikiText-103, M2D2 S2ORC, ICE, and the Dolma Wiki, Stack, Reddit, peS2o, Common Crawl and Books subsets) and the Part 2 extract. Same 24 recipes (Part 2 exclusion), same truth (three-seed mean of 1B ten-task macro accuracy), same decision steps (300M step 45000 primary, 150M step 37500 secondary), same bootstrap over recipes (`rng 221`, 2,000 draws). Recipe names are mapped from the perplexity file's display names to the extract stems by a fixed table in the script; seeds `default`, `small aux 2`, `small aux 3` map to the extract seeds at 150M and 300M.
- Rules: each corpus's log-perplexity (lower is better); `ppl_mean`, the mean log-perplexity over the 11 corpora (primary perplexity rule); the Part 2 ten-task macro accuracy and macro gold log-probability rules for comparison.
- Primary: decision accuracy of `ppl_mean` and of macro accuracy at 300M with one seed, and the bootstrap CI of their difference. Secondary: three seeds, 150M, every single corpus.
- Same scale: at 1B, pairwise agreement of the three-seed `ppl_mean` ranking with the three-seed macro-accuracy ranking, at the step the extract uses for 1B (seeds `default`, `large aux 2`, `large aux 3`).
- Noise: SNR of each perplexity rule at 150M (Part 2 definition). Seed coupling at 300M: correlation, across seeds within recipe, of the `ppl_mean` deviation from the recipe mean with the macro-accuracy deviation (pooled, 48 df), with a Fisher CI.

**Part 9.1, Delphi (CPU, exploratory).** For the same-code pair (seeds 42 and 62746) at all 11 budgets, correlate the seed difference in W&B Paloma-16 loss (`results/delphi_wandb.json`) with the seed difference in Part 5 accuracy and gold log-probability (HellaSwag, ARC-Easy, MMLU). Report sign agreement and Spearman with exact or permutation p-values. 11 pairs: descriptive only.

**Part 9.2, MARINER swarms (GPU).**
- Checkpoints: all 871 public folders of `Calvin-Xu/mariner-swarm-llama-160m-1p2b` (291), `-llama-200m-6b` (290) and `-qwen3-360m-1p6b` (290), revisions pinned at download, matched 1:1 to `mariner-data` rows by `run_label` (checked: 871/871).
- Harness: `allenai/OLMo-Eval@b0cb464f` (Calvin's pin), vLLM provider, BF16, each checkpoint's own tokenizer. Tasks: the accuracy (`rc`) versions of the OlmoBaseEval Easy question-answering tasks that `ladder_accuracy` scores, without math and code: `arc:rc:olmo3base` (2), `mmlu:rc:olmo3base` (reported as Calvin's 4 groups), `csqa`, `hellaswag`, `winogrande`, `socialiqa`, `piqa`, `coqa`, `drop`, `jeopardy`, `naturalqs`, `squad`, `sciq`, `medmcqa` (`:rc:olmo3base` each), `basic_skills:rc:olmo3base` (6) and `lambada`. Every request must be log-likelihood; a spec that issues generation requests is dropped and listed as an amendment. Each task's metric is the harness primary score. Per-instance metrics are saved.
- Pilot gate (`<= $10`): the 10 Llama 200M/6B repeats and 2 sampled Llama 160M runs. Pass requires (a) every chosen spec resolves and uses only log-likelihood requests, (b) on the 2 sampled runs, 3 BPB tasks (`arc_easy`, `hellaswag`, `sciq`, `:bpb:olmo3base`) match `mariner-data` within 0.002 BPB, and (c) a measured cost per checkpoint. The above-chance filter is fixed here: a task enters the accuracy macro only if its mean over the 10 Llama 200M/6B repeats exceeds chance (1/number of choices; 0 for `lambada`) by at least 3 standard errors of that mean (pooled item SE). The filter looks only at the target's level, not at any decision outcome. The macro over all tasks is reported as secondary.
- Queue: pilot runs; then the Llama 160M repeats, deletions and baselines at both Llama scales; then the 238 sampled mixtures in a fixed random order (`numpy.random.default_rng(221).permutation` of `run_00002`..`run_00239`), each mixture at 160M then 200M/6B; then the Qwen3 swarm. If the cap stops the run, the analysed set is the completed prefix, which is a random subset of complete mixture pairs.

**Part 9.2 analyses.** Uncheatable and OlmoBaseEval Easy BPB come from `mariner-data`; accuracy comes from this run.
- A (primary, Llama 160M to 200M/6B, sampled mixtures): decision accuracy against the 200M/6B accuracy macro for rules at 160M: Uncheatable macro BPB, each of the 7 Uncheatable corpora, OlmoBaseEval Easy macro BPB, the 160M accuracy macro, and the highest-SNR single accuracy task (SNR from the 160M repeats). Primary contrasts: Uncheatable minus accuracy, and OlmoBaseEval Easy BPB minus accuracy, with a bootstrap over mixtures (`rng 221`, 2,000 draws).
- B (same scale, 200M/6B): pairwise agreement of the Uncheatable and OlmoBaseEval Easy BPB rankings with the accuracy ranking, beside a noise ceiling from the 10 repeats (mean over pairs of Phi(|gap| / (sqrt(2) sigma)) for each metric).
- C (effects): for the 39 single-bucket deletions at each Llama scale and on Qwen3, the change against the proportional mixture (mean of its 10 repeats and the proportional baseline). Report the Spearman correlation of the Uncheatable change and the accuracy change, and sign agreement on deletions where both changes exceed 2 sigma of a difference (sigma from the repeats).
- D (seed coupling): across the 10 repeats of each swarm, the correlation of Uncheatable BPB with the accuracy macro, with a Fisher CI.
- E (noise): seed SD and SNR of each metric on each swarm.
- Exploratory: the same analyses on Qwen3 within scale and on the 39 deletions plus 3 or 4 baselines. The BPB sides of A and B were seen in Part 3; only their comparison with accuracy is new.

**Amendment 9.3, December 5, 2026, before any pilot outcome was read (Deepak asked for one consistent metric set across every checkpoint family).** The same OLMo-Eval `rc` task list and metric definitions are applied, with all items and no subsampling, to every public checkpoint family in this study, so that findings rest on equal test sets:
- Calvin's MARINER swarms (871, above).
- Delphi (Will Held and Rohith Kuditipudi): the 33 checkpoints at 11 budgets and 3 seeds pinned in `pod/manifest_pins.json`. These also get the full 51-task OlmoBaseEval Easy BPB list (`TASKS_51` in `pod/run_calvin_olmo.py`), so every family has accuracy and task BPB from one harness. Corpus perplexity: Marin's W&B Paloma-16, Paloma-14 and Uncheatable values (`results/delphi_wandb.json`).
- Our Part 7 checkpoints (`dbuddha/marin-seed-noise-part7-ckpts`, 167). They are converted losslessly to Hugging Face `LlamaForCausalLM` (fused QKV split into Q, K, V; `qk_norm` arms to `Qwen3ForCausalLM`, which applies the same per-head RMSNorm before RoPE), with the `marin-community/marin-8b-base` tokenizer. Conversion gate: on 2 converted checkpoints, `arc_easy`, `hellaswag` and `sciq` BPB match the Part 7 OBE Easy outputs within 0.002. Corpus perplexity: the Part 7 Paloma-16 values in each config.
- Uncheatable is the corpus perplexity shared by the swarms and Delphi; Paloma-16 is shared by Delphi and Part 7. Analyses C to E are run within each family; cross-family tables report the same metrics side by side.
- Priority under the cap, run on parallel pods: Llama swarms (primary) on one pod; Delphi then Part 7 on a second; Qwen3 on a third. Each pod's self-terminate deadline is set so the sum of all Part 9 pods cannot pass `$500`.

**Amendment 9.4, December 5, 2026, after pilots 1 and 2 and before any decision, agreement or coupling outcome was computed (cost).** Pilot 2 scored one Llama 200M/6B repeat with the official OLMo-Eval vLLM path: all 68,830 instances completed with no errors, in 1,478 s on one H100. At that rate the 1,059 queued checkpoints need about 435 H100-hours (about $1,900), four times the cap. So the main run uses `pod/p9/p9_fast.py`, a batched Hugging Face scorer that keeps every OLMo-Eval step except inference:
- Instances, the default per-task `limit` sample (`random.Random(seed)`), few-shot prompts and requests come from `get_task` and `format_request`. Token sequences come from OLMo-Eval's `encode_context_and_continuation`, with the vLLM provider's left truncation to `max_length - 1` and its context boundary.
- The model runs in BF16, final hidden states are kept only at continuation positions, and log-probabilities are computed in FP32. `is_greedy` is the argmax test at every continuation token.
- Outputs are wrapped as OLMo-Eval `LMOutput` and `Response` objects and scored by each task's own `score_responses`, `compute_metrics` and `build_predictions`. Metric definitions are therefore unchanged.
- Fidelity gate, fixed now. For each family, the official harness scores one checkpoint on the same task list with `limit=100` (Qwen3 swarm `proportional_repeat_00`, Part 7 `p7a_grid_i4_d3`, Delphi `3e18-default`). The Llama 200M/6B reference is pilot 2's full run. Each family passes if, on instances matched by native id and label: (G1) every continuation has the same `num_tokens` and `num_tokens_all`; (G2) at least 98.5% of instances get the same primary per-instance metric; (G3) the mean over leaf tasks of the primary metric differs by at most 0.5 points, and no task with at least 100 matched instances differs by more than 2 points. The earlier gates still apply: BPB within 0.002 of `mariner-data` on the 2 sampled 160M runs, and the Part 7 conversion gate.
- A local check found that BF16 numerics differ (median absolute `sum_logits` difference 0.049 nats on Apple MPS). It ran 20 instances per task on the pilot 2 checkpoint: token counts were identical on all 6,408 continuations, and 99.35% of 1,544 instances agreed.
- Pilot 3 uses the remaining pilot budget (`$10` in total). It runs the three family references, the fast scorer on each reference checkpoint, the 2 sampled 160M runs, a 20-instance-per-task slice of Delphi `1e22-default` to time the largest model, and then the 10 Llama 200M/6B repeats.
- Equal test sets. Every family is scored on the full task list. If the measured cost of the full queue exceeds the cap, the cut is the same fraction of sampled mixtures in each swarm (fixed random order). Delphi and Part 7 stay whole.
- A family that fails the fidelity gate is not analysed with the fast scorer. Its fallback is the official harness on an evenly cut set.

**Amendment 9.5, December 5, 2026, after an Opus 5.5 red-team of Amendment 9.4 and before any fidelity gate result was computed.**
- Pilots. Pilot 3 produced no output and was stopped. Pilot 3b's three reference runs failed: in the CLI, `-o limit=` applies only to the preceding `-t`, and it does not reach suite members. Pilot 3b did score Qwen3 `proportional_repeat_00` (84M tokens, 139 s of model time on one H100) and Part 7 `p7a_grid_i4_d3`. Pilots 1 to 3b cost about $8.47.
- Gate pod. The fidelity gate now runs on a separate gate pod (2 H100s, at most about $9.50) before any main-run pod starts. So Part 9 spends about $18 before the main run, more than the `$10` pilot line. The `$500` Part 9 total is unchanged.
- Gate comparisons, revised:
  - The official reference runs every leaf task with `limit=100` (suites are expanded to leaves). The fast scorer runs the same leaves with the same `limit=100` and the same `random.Random(seed).sample`, so instance sets and `doc_id` order are identical.
  - The Delphi reference uses the full BPB51 list.
  - The Llama 200M/6B comparison stays as before: the full pilot 2 run against a full fast run, matched by `doc_id`.
- Gate criteria, revised:
  - (G0) Every reference instance is matched, with the same number of outputs.
  - (G1) Token counts are identical.
  - (G2) At least 98.5% of instances have the same primary metric.
  - (G3) The analysis macro differs by at most 0.5 points. Here MMLU and basic skills each count as one group.
  - The per-task 2-point rule is replaced. No task may have an exact two-sided sign test on discordant instances with p < 0.001.
  - (G4) No BPB task differs by more than 0.005 BPB.
  - The signed mean `sum_logits` difference and the `max_model_len` from the reference log are reported.
- Part 7 conversion gate. It compares full fast BPB with the full Part 7 OBE Easy files, not with the reference.
- Main-run mechanics:
  - Items go to GPU shards by a hash of the label, so a reference item and a fast item never share a checkpoint directory on two GPUs. Fetches are idempotent.
  - Each item carries a time estimate and is skipped if it cannot finish before the deadline.
  - Uploads retry, and the exit trap uploads all outputs.
- Wording. In 9.3, "all items and no subsampling" means each task's default harness sample, the same as the official path. For example, `hellaswag` has a default limit of 10,000. The 9.4 fallback "evenly cut set" means the same fraction of checkpoints, never instances.
- Cut rule if the cap stops a run. Swarm analyses use the longest prefix of the `rng 221` mixture order that is complete at both Llama scales (A, B, C), or in Qwen3 for Qwen3. Delphi and Part 7 analyses use only complete seed triples or complete arms.
- Known mixes, to disclose. Context length is 2,048 for Llama and Part 7 and 4,096 for Qwen3 and Delphi. Swarm task BPB comes from `mariner-data`; Delphi and Part 7 task BPB come from this scorer.

**Amendment 9.6, December 5, 2026, after the gate pod's results and before any main-run checkpoint.**

Gate results:

| Family | Result | Details |
|---|---|---|
| Delphi (`3e18-default`, 18,100 matched instances including BPB51) | Pass | G2 99.40%, G3 +0.46 points, minimum task sign p 0.012, maximum BPB difference 0.0032 |
| Part 7 (`p7a_grid_i4_d3`) | Pass | G2 99.35%, G3 -0.16 points, maximum BPB difference 0.0011 |
| Part 7 conversion gate | Pass | Both checkpoints, all differences at most 0.0012 |
| Llama 160M BPB gate against `mariner-data` | Pass | Both runs, all differences at most 0.0017 |
| Llama 200M/6B (full pilot 2 run, 68,830 instances) | Fail | G2 98.42% against 98.5%; LAMBADA sign test p = 1e-10 (5 up, 51 down) |

The first `p9_fidelity.py` run also mislabelled LAMBADA's BPB file as LAMBADA accuracy: a prefix match picked the wrong prediction file. The name match is now exact.

**Diagnosis.**
- LAMBADA: vLLM puts the actual token first in its prompt-logprob dictionary. Its `max` therefore counts a tie with the top token as greedy, while `argmax` broke ties by token id. The scorer now sets `is_greedy` when the gold logit equals the maximum, which matches vLLM's tie rule. This is a scorer bug fix.
- The rest of the G2 shortfall is concentrated in near-tie tasks. Winogrande's median option gap is 0.435 nats, against a median per-option difference of 0.047 nats between the two engines. The signed differences are unbiased: macro -0.04 points, mean `sum_logits` difference +0.003, Winogrande 317 up and 275 down (p = 0.09).
- The Llama comparison uses full task sizes, so large near-tie tasks weigh more in G2 than in the `limit=100` comparisons for the other families.

**Added criterion for the Llama family, fixed before measuring it.**
- Run the official harness twice on `proportional_repeat_00` (the pilot 2 run, and a new run with `batching.chunk_size=512`) to measure the official engine's own run-to-run agreement.
- Rescore the checkpoint with the fixed scorer.
- Llama passes if:
  - fast-versus-official G2 is at least the official-versus-official G2 minus 0.5 points;
  - LAMBADA's sign test has p >= 0.001;
  - G0, G1, G3 and G4 hold as in 9.5.
- If the official engine agrees with itself perfectly, so this criterion reduces to G2 >= 99.5% or so, the Llama family fails and the 9.4 fallback applies.

Delphi and Part 7 passed every 9.5 criterion. Their main run starts now with the tie fix, which does not change any non-LAMBADA metric. The Qwen3 reference is being rerun with `max_model_len=4096` and `gpu_memory_utilization=0.9`, after vLLM failed to allocate its KV cache.

**Amendment 9.7, December 5, 2026, after the 9.6 check and before any Llama main-run checkpoint.**

The Llama family fails the fidelity gate, so it uses the 9.4 fallback.
- Two official runs of Llama 200M/6B `proportional_repeat_00` agree on 100% of 68,830 instances. They ran on different pods, with `batching.chunk_size` 2048 and 512, and their largest `sum_logits` difference is 0.24 nats on one continuation. The 9.6 bar is therefore 99.5%.
- The fast scorer, with the tie fix, agrees with each official run on 98.505% of instances. That fails 9.6, even though it clears the 9.5 bar of 98.5%. LAMBADA is no longer one-sided, and the macro difference is +0.01 points.
- For disclosure only: on the `limit=100` sample that the other families' gates used, Llama fast-versus-official agreement is 99.04% over 7,708 matched instances.

Fallback design:
- Llama checkpoints use the official harness, with one vLLM engine per H100 at 0.85 memory and `batching.chunk_size=2048`. That is about 1,440 s per checkpoint.
- The pilot 2 output is the 200M/6B `proportional_repeat_00` result.
- Queue `pod/p9/queue_main_llama_off.json` (495 items). Shards are assigned round-robin by queue position, so all GPUs work on one prefix. The order is:
  1. the remaining 200M/6B repeats;
  2. the ten 160M repeats;
  3. the mixtures in the rng-221 order, with 160M and 200M/6B next to each other.
- Analysis uses the longest complete prefix, as in 9.5.
- Budget: Part 9 spend before the Llama pods is at most $229, counting the two running main pods at their hard limits. The account allows 16 concurrent GPUs, and only 6 were free, so Llama runs on two 4-H100 pods.
  - Pod changes before any Llama checkpoint finished:
    - The first two pod A attempts (`76ozkh9qk3iron`, `p5z9g49bsq3swn`) were stopped before scoring because of Hugging Face API rate limits. One full task load makes about 283 API calls, and the limit is 1,000 per 5 minutes. The runner now spaces Hub-heavy task loads at least 310 s apart on each pod and retries rate-limited fetches and loads.
    - The third attempt (`jg318b392tev1f`) showed that the OLMo-Eval worker sets `CUDA_VISIBLE_DEVICES` from its own GPU plan. Every per-GPU official run therefore went to physical GPU 0, and three of four crashed for lack of memory.
  - A 4-GPU pod (`ice8zb0ubp0h7f`) then ran one official process with `-P 4`. The default harness ignores `-P`, so the process used one engine at 48 items/s. I stopped it before its first checkpoint finished and cleared its claims.
  - Final Llama design: four 1-H100 pods, each running one single-engine official process, which is the configuration the gate validated. The pods are `rk9uswsuyzg14m`, `3y3put30w4tj6z`, `yhzgqlq6crkw7y` and `lpxuk65wofaghj`.
    - Each has a hard limit of 43,200 s ($52.70).
    - Starts are staggered by 300 s, so task loads stay under the API limit.
    - The pods share the ordered queue `queue_main_llama_off.json` through claim files in `dbuddha/marin-p9-work/claims/llama_off/`.
    - The account's 16-GPU limit was full, so no more pods fit until the Qwen3 pod ends.
    - At about 1,480 s per checkpoint, four pods give about 115 checkpoints in 12 hours.
    - A claimed item with no output, which can happen at a pod's deadline, ends the usable prefix.
  - I expect about 120 checkpoints in total: all 19 repeats plus about 50 mixtures per scale.
- Scorers differ by family: official for Llama, fast for Qwen3, Delphi and Part 7. Every cross-family table states this, and no Llama analysis mixes scorers. The Llama fast-scorer gate files are not analysis inputs.
- Analysis C (deletions) runs on Qwen3 only, because the Llama deletion runs do not fit in the budget.

**Amendment 9.8, December 5, 2026, 17:40 UTC, before any Llama accuracy outcome was read (deadline).** Deepak needs the final report ready by 05:00 UTC on December 6. All Llama pods stop at 01:00 UTC, and the analysed set is the longest complete prefix of the ordered queue at that time. Two more 1-H100 Llama pods start when the Delphi and Part 7 pod ends (about 20:10 UTC), with hard limits at 01:00 UTC. The cut depends only on the clock, not on any outcome. Expected Part 9 total: about $470.

**Amendment 9.9, December 5, 2026, 18:45 UTC, before any Llama accuracy outcome was read (Deepak moved the deadline to 02:00 UTC; Deepak approved the throughput test).**
- The Llama cut moves to 00:00 UTC. The analysed set is the longest complete prefix of the ordered queue at that time.
- The official harness is CPU-bound for these models. One process scores about 57 items/s, uses about 2 CPU cores, and keeps the GPU mostly idle.
- New Llama pods run two official processes on one H100, each with `gpu_memory_utilization=0.42`, sharing the claim queue.
- Gate, fixed now: the first item on the first such pod rescores Llama 200M/6B `proportional_repeat_00` while the second process runs. Its per-instance metrics must match the pilot 2 official run on 100% of instances, as the two official runs did in 9.6.
- If the gate fails, that pod's outputs are discarded, and the pod is stopped.

**Record, December 5, 2026, 20:50 UTC (no change to the plan).**
- The Amendment 9.9 gate failed. On pod `9axowv2avjrnv3`, two official processes on one H100 at memory 0.42 each produced outputs with only 1,561 of 68,830 instances (`proportional_repeat_00_dual` and `run_00175`). I stopped the pod at 19:06 UTC, deleted its 10 claims so the single-process pods rescore those items, and excluded its outputs. The analyses keep only outputs with all 68,830 instances.
- Two more single-process 1-H100 Llama pods (`y7nc15kgz8j8n2`, `shdyivz3zxn3df`) started at 19:33 UTC with the same 00:00 UTC stop.
- Correction to the wording of 9.8 and 9.9: "before any Llama accuracy outcome was read" should read "before any Llama mixture outcome was read". The Llama repeat-based task filter and analyses D and E had been computed at 17:35 UTC (commit `69f20c2`); no mixture comparison had been run.
- Review fixes (Opus 5.5, xhigh): pooled correlations use Fisher SE $1/\sqrt{df-2}$; the Delphi coupling uses the same-code seed pair with permutation p-values, as in 9.1; the bootstrap for analysis A drops pairs of duplicated mixtures, as in 9.0; a sensitivity check applies the filter with the single-run item SE (18 groups).

**Order and integrity.** Commit this section; run the pilot; record the pilot gate in `results.md`; red-team the protocol and pilot (Opus 5.5; the Neon subagent is not available in this session, so that audit is owed); then run the queue. Each pod is named `marin-p9-*`, has a wall-clock self-terminate set from the cap, and a local watchdog that terminates it by API at the same deadline. Code fixes after the first scoring are amendments with commits.

## Part 10: hinted GSM8K on swarm models, a gate pilot

Written December 8, 2026, before any swarm model was scored with a hint. Deepak approved the GPU run on December 8. Cost cap $50.

**Question.** At swarm size (Qwen3 360M, 1.6B tokens), do hinted GSM8K scores separate data mixtures more than they separate training repeats of one mixture?

**Inputs.**
- Checkpoints: `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b` at `978e52e5`. The 10 `proportional_repeat_*` runs and 20 mixtures: the first 20 of `numpy.random.default_rng(221).permutation(arange(2, 240))`, as `run_%05d`.
- Problems and reference solutions: `tatsu-lab/hinted-scaling-laws` at `c0490e5`, 256 GSM8K problems.
- Hint: logit mixing at teacher weight H in {0.7, 1.0, 1.4, 2.0}, 16 rollouts per problem, union of each side's top 16 tokens, temperature 0.4, at most 512 new tokens, graded by the number after `####`.
- Code: `pod/p10/hinted_pilot.py`, my implementation of the released mixing rule in `transformers`. It checks the vectorised rule against a direct one before scoring.

**Deviations from the paper, fixed now.**
- Teacher: `allenai/Llama-3.1-Tulu-3-8B` at `66694379` with its own chat template, not Llama-3.1-8B-Instruct. The account has no access to Meta's gated repositories. Absolute scores are not comparable with the released Delphi rows.
- 16 rollouts, not 32. A generation also stops after the first complete `####` number, which does not change the grade.
- Masking is left out: on the released data, Delphi 3e18 stays at or below 1.4% under masking.

**Sanity gate.** `delphi-3e18` (default seed) at H = 1.0 must score between 8% and 90% (released: 29% with the paper's teacher). Otherwise the run stops.

**Pilot gate.** The pilot passes if at least one H has (a) a mean over the 20 mixtures between 10% and 90% and (b) SD of the 20 mixture scores at least 2 times the SD of the 10 repeat scores, with all 30 runs scored. I report all four levels, a bootstrap interval for the ratio and the correlation of mixture scores between two halves of the problems. A pass says only that hinted scores separate mixtures at this size. It says nothing about ranking larger models.

**Amendment 10.1, December 8, 2026, 08:20 UTC, before any score.** The first pod (`5pl3u7humrw6g1`) ran out of GPU memory inside the sanity cell and removed itself. Problems per batch drop from 32 to 16 (256 sequences), with expandable CUDA segments. Rollout seeds depend on the batch's first problem, so the draws differ; nothing else changes.

**Amendment 10.2, December 8, 2026, before any score, after a review of the runner and plan.** The pilot gate is unchanged. The runner now uploads after every cell, skips cells that already exist, can run the queue from the end so that a second pod can share it, and checks batched logits against unpadded logits for each checkpoint. The report adds an F interval and a median-absolute-deviation version of the ratio, whether the repeat mean lies inside the mixture range, and the largest share of generations that hit the length limit. Limits to state with any result: with 10 and 20 runs, an SD ratio of 2 has a 95% F interval of about 1.0 to 3.4, and equal spreads would still pass at one of four levels in up to 7% of cases; the Qwen3 repeats change only the data seed; all runs share the same rollout random seeds.

**Amendment 10.3, December 8, 2026, 08:32 UTC, after the sanity cell and before any swarm score was read.** The sanity cell (`delphi-3e18`, H = 1.0) scored 80.6%, against 29% in the released data with the paper's teacher, so the Tulu teacher carries far more at the same weight. It took 384 s, so four levels on 30 runs would cost about $57. The levels become H in {0.5, 0.7}. Two pods share the queue from both ends, each with a 4.5 hour hard stop, which keeps the total under $50. The pilot gate is the same rule over these two levels. Any swarm cell already finished at H = 0.7 is kept, since its seeds and code are unchanged.

### Amendment 10.4: one loader for all 30 swarm runs

The 20 mixture checkpoints were saved by transformers 5.12.1 and the 10 repeats by 4.57.5. The pinned 4.57.5 cannot load the mixtures' tokenizer class and would ignore their `rope_parameters` field. Every swarm run now takes the tokenizer from `proportional_repeat_00` (the `tokenizer.json` blob is identical in all 30) and the same explicit rope settings. No mixture had been scored when this changed; the repeat cells already saved are unaffected.

## Part 12: is the hinted score given by math BPB? (CPU)

Written after the Part 10 pass and before any correlation with BPB was computed. Data: the Part 10 hits at H = 0.7 (20 mixtures, 10 repeats) and `mariner-data` Qwen3 360M rows for the same runs. x is accuracy at H = 0.7. m is minus the mean BPB of the seven `minerva_math` tasks. Reliability of each is 1 - var(repeats) / var(mixtures). Report Pearson r over the 20 mixtures, r divided by the square root of the two reliabilities, and a 95% interval from 10,000 bootstrap draws of mixtures. "Redundant" if the lower bound of the corrected r is above 0.75, "distinct" if the upper bound is below 0.8, else "unresolved". Also report Spearman r, and r of x and of m with the mixture's math data share. No further GPU run follows from this alone.

Part 12 note: this text was written before the correlation was computed and committed after it.

## Part 13: initialization against data order on Marin's stack (CPU, public W&B)

Written December 8 after a quick look at `eval/macro_bpb` for these runs (arm `c` lower in all 8 matched pairs; trainer seed 1 lower in all 8), before any other metric or any variance split was computed.

Data: W&B group `delphi_3e18_seed_replicates_20261023` (public `marin-community/marin`, 16 finished runs, Calvin Xu, tags `issue-6611`, `two-phase-vs-tied`). Two arms (`b1`, `c`) that differ in data mixture and in per-device parallelism (16 against 32), each crossed over data seeds 10230000 to 10230003 and trainer seeds 0 and 1. One run per cell.

Primary metric: `eval/paloma/macro_loss` (Belay's gate metric). Secondary: `eval/macro_bpb`, `eval/paloma/macro_bpb`, and any uncheatable macro present.

1. Per arm, two-way ANOVA without replication (4 data seeds by 2 trainer seeds): data-seed variance, trainer-seed variance, residual (interaction plus nondeterminism, not separable here). Report shares of a single run's variance, with method-of-moments components truncated at 0.
2. Pooled over arms: is the trainer-seed effect the same sign and size in both arms (arm by trainer interaction)?
3. The arm difference: SD of the 8 paired differences (same data and trainer seed) against the unpaired SD, sqrt(var_b1 + var_c); and how many seeds per arm an unpaired and a paired comparison need to resolve the observed gap (two-sided 0.05, power 0.8).
4. Compare the shares with Q6 (Part 7, PyTorch): Q6 put most variance in the interaction.

Reading: with 8 runs per arm and 1 to 3 df per component, report point values and say plainly that the split is uncertain. "Consistent with Q6" if the residual is the largest component in both arms; "differs" if a main effect is larger than the residual in both arms; else "mixed". The arm comparison is a check of pairing, not a judgment of Calvin's mixtures.

Part 13 correction after review: the arms do not differ in per-device parallelism. Only run `sdrep_b1_d10230000_t0` used 16 (TPU v6e-8); the other 15 used 32 (v5p-8). The rule above was written after the trainer effect was seen, so Part 13 is exploratory.

## Part 14: hinted GSM8K across the Llama swarm sizes (GPU, cap $500 for the whole study)

Written December 8 before any Llama hinted cell is run. Question: does a hinted GSM8K score at Llama 160M/1.2B rank mixtures the way the same score at Llama 200M/6B does? These are the only public swarms with the same 238 mixtures at two sizes, and both use the teacher's Llama 3 vocabulary.

Method: the Part 10 runner (`pod/p14/hinted_p14.py`), one level H = 0.7, teacher Tulu 3 8B, 256 problems, 16 rollouts, checkpoints from `Calvin-Xu/mariner-swarm-llama-160m-1p2b@718721b6` and `...-llama-200m-6b@e211cb4b`, loaded with their saved config (transformers 4.57.5, the version that saved them). Outputs return over the pod's HTTP port; nothing is uploaded.

Stage 1 (about $35, two pods): at each size, the 10 proportional repeats and the 20 mixtures of Part 10 (seed 221). Gate per size, the Part 10 rule: repeat mean between 10% and 90%, and mixture SD over repeat SD at least 2. Also report the ratio without `run_00101` and `run_00196`, the F interval, and the share of capped generations.

Stage 2 runs only if both sizes pass: 100 more mixtures, the first 100 of `np.random.default_rng(14).permutation` over the remaining sampled runs, at both sizes (about $140). Primary: decision accuracy (Kendall, as in Part 3) of 160M hinted against 200M/6B hinted, each scored on a different half of the 256 problems (odd and even problem index), with a mixture bootstrap interval; compared with 0.5 and with the repeat noise ceiling (the same statistic for two independent halves at 200M/6B). Secondary: the same for 160M math BPB, 160M OlmoBaseEval Easy BPB and 160M Uncheatable BPB against the 200M/6B hinted score, and their paired differences from hinted. Mirrors at $0: each BPB at 160M against itself at 200M/6B.

Outcomes: "hinted transfers" if the primary interval is above 0.5 and the point is at least half the noise ceiling; "no transfer" if the interval includes 0.5; otherwise "weak". Hinted beats BPB only if the paired difference interval is above 0. Stage 3 (Qwen3 column) is dropped: its repeats vary only the data seed, so it has no valid noise floor.

Stop rules: any stage 1 size fails, stop and report. Spend past $250 needs a written reason in this file first.

### Part 14 amendments (filed December 8 after a red-team review, before any stage 1 score was read)

- 14.1 Stage 1 gate per size: mixture mean and repeat mean both between 10% and 90%, mixture SD over repeat SD at least 2, all 30 cells present. Missing cells are rerun unchanged. A fail is not evidence of no signal; report the F interval with it.
- 14.2 The two Part 10 labels name different mixtures here (Llama and Qwen3 swarms share no mixture). Replace that clause: report the lowest ratio after removing any one and any two mixtures, and the ratio on the logit scale.
- 14.3 Stage 2 set: `rest` = sampled runs not in stage 1, ascending; take `np.random.default_rng(14).permutation(rest)[:100]`. The primary uses only these 100. Stage 1 cross-size agreement (20 mixtures) is exploratory.
- 14.4 Problem halves by 0-based row parity. The primary is the mean over both assignments (160M on even and 200M/6B on odd, and the reverse). Decision accuracy as in `swarm_select.py` (Kendall, (1 + tau) / 2); intervals from 2000 mixture resamples, seed 221.
- 14.5 Noise ceiling = 0.5 + asin(sqrt(r160 * r200)) / pi, with r = max(0, 1 - var(repeats) / var(mixtures)) on that size's half, interval from resampled repeats. Labels: "transfers" if the interval is above 0.5 and the point is at least 0.5 + (ceiling - 0.5) / 2; "weak" if the interval is above 0.5 but the point is lower; "no transfer" if the interval includes 0.5; "reversed" if it is below 0.5. Also report the value without halves.
- 14.6 The BPB comparison is renamed "predicts the 200M/6B hinted score better than BPB does". Add the full table: 160M predictors (hinted, minus math BPB, minus OlmoBaseEval Easy BPB, minus Uncheatable BPB) against 200M/6B targets (the same four), each with its ceiling. Only this table can show a stronger small-size signal for a target other than hinted itself.
- 14.7 Always state with any result: repeats vary the trainer seed while sampled runs use trainer seed 0 and data seed equal to the run index at both sizes, so cross-size agreement includes a shared data seed; one task (GSM8K), one teacher (Tulu 3 8B), our own mixing rule, shared rollout seeds across runs; archived Llama swarms; a size step of 1.3 times the parameters and 5 times the tokens. A true ratio of 2.13 at both sizes passes both gates only about 38% of the time.
- 14.8 No student-only anchor exists in this runner. If a size fails, check its repeat mean against the Part 10 Qwen3 repeat mean before reading it as no signal.

Part 14 record, December 8, 17:30 UTC. The 200M/6B pod scored all 30 cells. The 160M pod stopped after 13 cells: Hugging Face rate-limited its anonymous download of `run_00219`, and the runner did not retry. Under 14.1 the 17 missing 160M cells are rerun unchanged on one pod, with a download retry added to the runner (no change to scoring). Stage 2 does not run whatever the 160M result is, because 200M/6B fails the gate with all cells present.

Part 14 correction, December 8 (after stage 1). Amendment 14.2 is wrong that the Llama and Qwen3 swarms share no mixture. In `mariner-data`, a run label names the same mixture in all three swarms: the median largest weight difference between a Llama 160M run and the Qwen3 run of the same label is 0.0002 (rounding); only `mixture_id`, a hash, differs. So `run_00101` and `run_00196` are the same mixtures as in Part 10, and the swarms give three sizes with the same mixtures. The replacement checks in 14.2 were still reported; no stage 1 result changes.

## Part 15: which small-size score ranks larger swarms (CPU, $0)

Written December 8 before the new cells are computed. Question for Calvin's mixture optimizer: for each skill family scored at a larger swarm, which BPB aggregate at a smaller swarm ranks the 238 sampled mixtures best, and how fast does that fall with the size step?

Data: `Calvin-Xu/mariner-data` revision `836a894` (local copy, as Part 3). Sizes: S = Llama 160M/1.2B (1.1e18 FLOPs), M = Qwen3 360M/1.6B (3e18), L = Llama 200M/6B (7.2e18). A run label names the same mixture in all three. The 238 sampled runs only; repeats only for noise ceilings.

Already seen, so not blind: S to L for OBE Easy, Uncheatable and math BPB (Part 3, `p14_bpb_mirrors.json` on 100 mixtures). Not yet computed: any cell with M, and the family cells below.

Scores (lower BPB is better, so rankings use minus BPB), equal-weight mean of task BPB within each family from `tasks.csv`: QA (25 OBE Easy question answering tasks), Math (7), Code (`codex_humaneval`, `mbpp`; the 17 `mt_mbpp_*` translations as a separate Code-translations score), Broad language (3 Uncheatable), Scientific (2), Uncheatable code (2), plus the published `bpb__obe_easy` and `bpb__uncheatable` aggregates. 9 scores.

Statistic: decision accuracy (1 + Kendall tau) / 2 over all mixture pairs, 2000 mixture resamples with seed 221 for intervals. Noise ceiling and labels as amendment 14.5, using each size's 10 repeats.

Tables: for each step (S to M, M to L, S to L) a 9 by 9 table, predictors at the smaller size against targets at the larger size.

Prespecified readings:
- R1 (same family): for each target at L, is the same-family score at M better than the `obe_easy` aggregate at M? Paired bootstrap difference; "better" if its interval is above 0.
- R2 (size step): for each target at L, same-family accuracy from S against from M (paired, same mixtures).
- R3 (data seed): S and L share the data seed per mixture (seed = run index); M uses another (7141000 + index). So S to L agreement includes shared data order and R2 is confounded. Report it; do not read R2 as a pure size effect.
- R4 (accuracy, descriptive): from Part 9 per-run accuracy (M on all 238; S and L on about 50 mixtures), the same table with the accuracy macro as an extra target. Wide intervals; descriptive only.

Not tested: transfer to 1e21 or any Marin ladder; architectures beyond Llama and Qwen3; whether the optimizer's chosen mixture is better. All results exploratory in the sense that no Marin decision rule is fixed by them.

Part 15 correction after review (December 8). "Not yet computed: any cell with M" was false: Part 3 (November 22) reported S to M and M to L for the OBE Easy aggregate, and `transfer_checks.py` had S to L for QA and code. Seen before this protocol: both aggregates for all three steps, and S to L math, QA and code. The ceilings have no interval, which 14.5 asked for. The QA family includes 6 `basic_skills` tasks. S, M and L are ordered by FLOPs only (parameters 157M, 358M, 201M; tokens 1.2B, 1.6B, 6.0B), so R2 is not a size effect.

## Part 16: does the Llama 160M hinted score rank a larger swarm's accuracy better than BPB does? (GPU, cap $250)

Written December 8, 2026, before any Part 16 cell is run. Deepak approved the run on December 8. A design review on the same day forecast a null and advised holding the run; the forecast is in 16.17.

Relation to Part 14. The Part 14 stop stands. Its test of hinted against hinted across sizes is not run, and no 200M/6B cell is scored here. Part 16 asks another question at the size that passed its gate, with the same runner, teacher, level and score.

### Claim and sizes

- 16.1 Claim. On mixtures never scored with a hint, the Llama 160M/1.2B hinted GSM8K score ranks the Qwen3 360M/1.6B accuracy average better than Llama 160M OBE Easy BPB does.
- 16.2 Sizes. S = Llama 160M/1.2B (1.1e18 FLOPs), `Calvin-Xu/mariner-swarm-llama-160m-1p2b@718721b6`. M = Qwen3 360M/1.6B (3e18). L = Llama 200M/6B (7.2e18). A run label names the same mixture in all three swarms (Part 14 correction). Only S is scored with a hint.

### Mixtures

- 16.3 Calibration set: the 20 mixtures of Parts 10 and 14, `default_rng(221).permutation(arange(2, 240))[:20]`. Their hinted scores have been read at all three sizes. They are used for calibration only (reliability, the sentinel, the choice in 16.6). They enter no Part 16 test.
- 16.4 Fresh set: the other 218 sampled runs. No hinted score exists for them at any size. Order:

```python
CAL = [f"run_{i:05d}" for i in np.random.default_rng(221).permutation(np.arange(2, 240))[:20]]
rest = sorted(set(f"run_{i:05d}" for i in range(2, 240)) - set(CAL))
perm = [str(x) for x in np.random.default_rng(14).permutation(rest)]
U = json.load(open("results/p9_units.json"))
PRI = [k for k in perm if f"llama_160m_1p2b/{k}" in U or f"llama_200m_6b/{k}" in U]
ORDER = PRI + [k for k in perm if k not in set(PRI)]
STAGE1, STAGE2 = ORDER[:100], ORDER[100:]
```

  `perm` is the permutation of amendment 14.3. `PRI` has 31 mixtures: the fresh mixtures with Part 9 accuracy at S (29), at L (30) or both (28). They are positions 20 to 50 (0-based) of the rng-221 queue of Part 9, a random subset fixed by the Part 9 clock cut. They go first so that the L accuracy target and the S accuracy comparator are complete after stage 1. Stage 1 is `ORDER[:100]`, stage 2 is `ORDER[100:]` (118). sha256 of the comma-joined lists: `ORDER` `ecf4de645389ea3497783b7b53096ebdb54915791c107b7a9948ec1855357463`, `STAGE1` `228a723e3abb246f3b8e7b437d38501e4b829e96bfa0aa97fea7037373aa5cda`, `STAGE2` `3a4ca54cbcb40595e63c1d4ab023e735267b7d39f7aadcfaffa50c1f8c004fa9`. The lists are at the end of this part.

### Runner and scores

- 16.5 Runner: `pod/p14/hinted_p14.py`, byte for byte (sha256 `c7d8a84d190784fcc14dfe4697cc32b68b35938142bfa9a80561b6d50ed7080f`), with `P14_SIZE=160m` and `P14_RUNS` set to a comma list. One level, H = 0.7. Teacher `allenai/Llama-3.1-Tulu-3-8B@66694379`. 256 problems from `tatsu-lab/hinted-scaling-laws@c0490e5`, 16 rollouts, temperature 0.4, union of each side's top 16 tokens, at most 512 new tokens, transformers 4.57.5. Rollout seeds are the runner's: the same for every checkpoint. No other level, teacher, temperature, rollout count or task is run.
- 16.6 Scores, from the 4,096 saved generations of a run.
  - A generation has a final number if the runner's `correct` reaches a float: `STRICT = r"####\s*(-?[$0-9.,]+)"` matches the text before the first `Question:`, and the match, with `$` and `,` removed, stripped, and trailing `.` removed, parses as a float. It is correct if that float equals the gold answer.
  - Strict accuracy = correct / 4,096. This is the runner's `acc` and the score of Parts 10 and 14. Primary.
  - Answered share = generations with a final number / 4,096.
  - Conditional accuracy = correct / generations with a final number, pooled over the run (0 if none). Secondary.
  - Change from the design review, made before any fresh cell. The review named conditional accuracy as the score, because the answered share at S varies as much over repeats (SD 0.030) as over mixtures (SD 0.026). Three checks on the calibration cells on December 8 moved it to secondary. (a) Non-answers fall on hard problems: over the 30 Part 14 cells at S, the hardest third of problems is answered 88% of the time and the easiest third 97%. So conditional accuracy rises when a model answers less (r = -0.52 over the 10 repeats, -0.64 over the 20 mixtures). (b) Strict accuracy is the score that Parts 10 and 14 registered (the paper's grading by the number after `####`), and the one that passed the S gate in Part 14 (ratio 2.21). (c) On the calibration mixtures strict accuracy ranks the target at 0.68 and conditional accuracy at 0.48 (paired difference 0.20, interval 0.04 to 0.39; 20 mixtures, exploratory). The cost is a lower repeat reliability: 0.80 against 0.90.

### Target, comparator, statistic

- 16.7 Primary target T: the Part 9 accuracy macro at M. For run `r` it is the mean of `units[u][0]` over the 20 `kept_units` of `results/p9_swarm.json`, from `results/p9_units.json` key `qwen3_360m_1p6b/r`. Part 9 scored all 238 mixtures at M, so T exists for every fresh mixture. It is the only accuracy target that does. The unit filter was fixed in Part 9 from the L repeats. No math unit is in the macro.
- 16.8 Primary comparator C: minus `bpb__obe_easy` at S, from `mariner-data@836a894`.
- 16.9 Statistic. Decision accuracy A(p, t) is the share of mixture pairs that p and t order the same way, with a tie counted 0.5 (`kendall_acc` in `size_transfer.py`). Primary: D = A(strict, T) - A(C, T). Interval: 2,000 mixture resamples from `default_rng(221)`, pairs of one mixture with itself dropped, the same resamples for both terms, percentiles 2.5 and 97.5.

### Known before data

- 16.10 All values below use public data or calibration cells. They were computed on December 8 before any Part 16 cell.

| Predictor at S | A against T, 218 fresh | A against T, stage 1 list |
|---|---|---|
| OBE Easy BPB (C) | 0.696 (0.653 to 0.735) | 0.689 (0.626 to 0.752) |
| QA BPB, 25 tasks | 0.793 (0.762 to 0.821) | 0.795 |
| Uncheatable BPB | 0.673 | 0.672 |
| Math BPB, 7 tasks | 0.562 | 0.563 |

  - On the 29 fresh mixtures with S accuracy: the S accuracy macro ranks T at 0.805, C at 0.781, QA BPB at 0.845.
  - Calibration, 20 mixtures, seen: strict 0.679, conditional 0.479, C 0.689, QA BPB 0.779. D = -0.011 (-0.256 to 0.253) for strict and -0.211 (-0.525 to 0.118) for conditional.
  - Reliability, 1 - var(repeats) / var(mixtures): strict 0.80 and conditional 0.90 (calibration cells), T 0.885 (238 mixtures; the M repeats change only the data seed, so this is an upper bound). Ceiling 0.5 + asin(sqrt(r1 r2)) / pi: about 0.82 for strict and 0.85 for conditional.

### Stages and gates

- 16.11 Stage 1: the 100 mixtures of `STAGE1` at S, plus 4 sentinel cells. Look 1 is run once, when stage 1 is complete (16.19). It computes D1, the primary statistic on the stage 1 mixtures. Futility rule: if D1 <= 0, the study stops. If D1 > 0, stage 2 runs. Look 1 never supports the claim, whatever its interval.
  Stage 2: the 118 mixtures of `STAGE2` at S, plus 5 sentinel cells. The final test uses every fresh mixture with a complete cell (up to 218). The claim is supported only if the interval of D is above 0. Stopping for futility cannot raise the false-positive rate of this test.
  There is no stage 3.
- 16.12 Why no 200M/6B stage. Hinted cells at L could serve three tests. (a) S hinted against L hinted: the hinted score predicts itself. BPB does that at 0.85 to 0.91, and a pass would change no decision. It is also the Part 14 test, which stopped when L failed its gate. (b) L hinted against L accuracy: same size, so not a transfer claim, and L accuracy exists for 30 fresh mixtures only. (c) L hinted against M accuracy: a larger model predicting a smaller one. The one useful L claim, S hinted against L accuracy, needs no L hinted cell: it uses the stage 1 cells and those 30 mixtures, and is reported as descriptive (16.15). Making L a full accuracy target would need 188 more checkpoints on the official harness at about 1,440 s each, about $330, which is over the cap. So the $104 planned for L cells is not spent.

### Readings

- 16.13 Primary labels at the final test: "supported" if the interval of D is above 0; "comparator better" if it is below 0; "not shown" if it includes 0. Add "advantage below 0.05" if the upper bound is under 0.05. At look 1 the label is "continue to stage 2" or "stopped for futility", with D1, its interval and the same 0.05 flag. The margin 0.05 is the half-width the full sample gives.
- 16.14 Secondary readings. Each is labelled secondary in every report. None can change the primary label. A secondary interval that excludes 0 when the primary is not supported is a lead, not a finding. No multiplicity correction is applied.
  - K1, strong comparator. D_QA = A(strict, T) - A(QA BPB, T). QA BPB is minus the mean of the 25 OBE Easy question answering task BPBs at S (the `qa` score of Part 15). These are the BPB forms of the tasks in T. Wording rule: "the hinted score beats BPB" with no qualifier is allowed only if D and D_QA both have intervals above 0. If only D does, the text says "beats the OBE Easy aggregate, not same-task BPB".
  - K2, score. The primary statistic with conditional accuracy in place of strict accuracy.
  - K3, math target. T_math is accuracy on `basic_skills_arithmetic` at M (1,047 items, chance 0.10). It is the only math unit in `p9_units.json` with a mixture signal: `mmlu_stem` sits at chance (mean 0.250 at M, reliability 0.41). The Part 9 filter dropped the arithmetic unit because the proportional repeats score below chance (0.080 at L, 0.077 at M). Over the 238 M mixtures its mean is 0.136, its range 0.050 to 0.262, 77% are above chance, and its reliability is 0.94. Comparator: minus the mean of the 7 `minerva_math` BPBs at S, which ranks T_math at 0.846 on the fresh set (known). Report A(strict, T_math) with its interval and a rank label ("ranks" if the interval is above 0.5, "reversed" if below, else "no ranking shown"), and D_math = A(strict, T_math) - A(math BPB, T_math). The same for conditional accuracy.
  - K4, adds to BPB. Partial Kendall tau of strict accuracy with T given C: (t_hT - t_hC t_CT) / sqrt((1 - t_hC^2)(1 - t_CT^2)), with t = 2A - 1 and the resamples of 16.9. "Adds to the aggregate" if the interval is above 0. The same given QA BPB.
  - K5, final test only. D on the stage 2 mixtures alone, which the futility look did not select.
- 16.15 Descriptive, no labels beyond the interval. A table of A with intervals for predictors at S (strict, conditional, answered share, C, QA BPB, Uncheatable BPB, math BPB, math data share) against targets (T, T_math, OBE Easy BPB and math BPB at M and at L). The same predictors against the L accuracy macro and L arithmetic accuracy on the fresh mixtures that have them (up to 30; known: C 0.634, QA BPB 0.687 for the macro, math BPB 0.838 for arithmetic). The S accuracy macro as a predictor of T on the fresh mixtures that have it (up to 29). Reliability of each hinted score (10 Part 14 repeats against the fresh mixtures) and the ceilings, as point values: with 10 repeats they are context, not a bar. Split-half correlation over problems. Range of the answered share, its correlation with conditional accuracy, and the largest capped share.

### Power and forecast

- 16.16 Power, from a simulation with the real T and C on the 218 fresh mixtures and a synthetic predictor (T plus independent noise; a version that also loads on C gives the same picture).
  - Half-width of the interval of D: 0.07 to 0.08 at 100 mixtures, 0.045 to 0.05 at 218. The design review gave 0.08 and 0.05.
  - Chance of "supported" with the futility rule: 0.01 at a true D of 0; about 0.1 at +0.02; 0.7 to 0.8 at +0.054; 0.97 or more at +0.074 and above.
  - Chance of a stop at look 1: 0.99 at D = -0.10; 0.87 at -0.05; about 0.3 at 0; 0.07 at +0.02; 0 at +0.05 and above.
  - A null on 218 mixtures gives "advantage below 0.05" in about half of runs at D = 0 and in all runs at D = -0.05.
  - 80% power needs a true D near +0.06, so A(strict, T) near 0.755 against a ceiling near 0.82. Under a bivariate normal model that is a true-score correlation of about 0.86 with T. Same-task BPB has 0.85 and the OBE Easy aggregate 0.62.
- 16.17 Forecast, written before data. These are judgments, not rules. Primary: not supported. A stop at look 1 has a chance of about 0.5; "supported" is under 0.05. K1: same-task BPB ranks T better than the hinted score. K3: math BPB is better by 0.3 or more, and the hinted score may rank T_math in reverse (calibration: strict 0.41, conditional 0.26, math BPB 0.84; D_math = -0.43, interval -0.62 to -0.19). K4: a small positive partial tau is possible (calibration: 0.37, interval 0.03 to 0.64).

### Reporting

- 16.18 Every outcome, a null included, reports: the number of mixtures and pairs; A(strict, T) and A(C, T) with intervals; D with its interval and label; K1 to K4 (and K5 at the final test); the 16.15 table; each score's mean and SD; sentinel differences; missing and excluded cells by name; spend; the 16.17 forecast beside the outcome; and the 16.21 list. A null is written as "not supported" with the interval, never as "no signal". Per-run scores go into the results JSON. Generations stay local.

### Integrity

- 16.19 Rules.
  1. Order of work: commit this part; commit `analyze_p16.py` with its dry run on the calibration cells; then launch stage 1.
  2. No decision accuracy of any fresh hinted score is computed before its stage is complete. While pods run, only cell counts, `sec`, `capped`, the `PADDING_OK` lines and the sentinel are read. The run log prints each cell's accuracy; no such value is set against a target before the look.
  3. A cell is complete if its JSON has the right `run`, `h` = 0.7, `k` = 16 and 256 `hits`, its text file has 4,096 generations, and the hits recomputed from the texts equal the saved hits.
  4. Sentinel. Each pod first scores `proportional_repeat_00` at S, which Part 14 scored at 3,449 of 4,096 (0.8420). The seeds are the same, so the value should repeat. If a pod's sentinel differs by more than 0.02, all cells of that pod are held out and go to the rerun pod (item 5). One fresh draw of the rollouts has an SD of about 0.005, so 0.02 is about 3 SD of a difference. Sentinel differences are reported.
  5. Missing or held cells get one rerun pod per stage, with the runner unchanged and the sentinel first. A cell that is still missing is excluded and named. A checkpoint that fails the runner's own assertions twice is excluded and named.
  6. A look needs at least 90 of 100 complete cells (look 1) or 197 of 218 (final test). Otherwise the result is "incomplete": the complete cells are reported with intervals and no label, and no further stage runs.
  7. Each look is run once. Its JSON is committed before any later pod starts.
  8. No level, teacher, task, score, target or comparator is added after data. Any change is an amendment dated before the cells it affects.

### Pods and budget

- 16.20 Pods.
  - One H100 80 GB per pod, with the image and settings of `pod/p14/launch.py`. `P14_HARD_SEC=18000` (5 h) inside the pod, and a local watchdog that removes the pod by API at the same time.
  - Stage 1: 4 pods. Pod j (0 to 3) runs `proportional_repeat_00`, then `STAGE1[j::4]` (25 mixtures). Stage 2: 5 pods. Pod j (0 to 4) runs the sentinel, then `STAGE2[j::5]` (24, 24, 24, 23, 23 mixtures).
  - Time: 26 cells at 431 s (mean of the 30 Part 14 cells at S; range 395 to 501 s) is 3.1 h, plus startup.
  - Outputs leave by the pod's HTTP port to `local/p16/s<stage>_pod<j>/` (rerun pods: `local/p16/s<stage>_rerun/`). Nothing is uploaded to Hugging Face.
  - When `FINISHED` appears and every file is pulled, the pod is removed by API and checked gone.
  - Cost. Generation alone is $0.51 per cell (7 min at $4.39 per hour): $51 for stage 1 and $60 for stage 2. With startup and sentinels the plan is $0.58 per cell (Part 14 stage 1: $35 for 60 cells): about $60 for stage 1 (104 cells) and $71 for stage 2 (123 cells), $131 and about 30 H100-hours in all. Worst case at the hard stops: $88 and $110, plus $22 for each of two rerun pods, $242.
  - Cap $250. No pod starts unless the spend so far, plus every running and requested pod at its hard stop, is at most $250. Spend is rate times uptime per pod and goes in the ledger.

### State with any result

- 16.21
  - The hint is logit mixing with a teacher (Tulu 3 8B, H = 0.7, my own implementation). Marin's hinted evals (PR 11905) use masking and truncation with no teacher. A result here does not describe them.
  - One task (GSM8K, 256 problems), one teacher, one level. Scores sit near 80%, so the teacher sets most of the score.
  - All runs share the same rollout seeds.
  - Seeds. S sampled runs use trainer seed 0 and data seed equal to the run index. M sampled runs use trainer seed 0 and data seed 7141000 plus the index, so the predictor and the primary target share no data seed. The L targets do share it with S. Each mixture has one run per size, so every ranking carries seed noise on both sides. The S repeats change the trainer seed; the M repeats change only the data seed, so target reliability and ceilings are upper bounds.
  - S and L are archived Llama swarms. M is the main swarm. S to M is 2.7 times the FLOPs with a change of family (Llama 157M to Qwen3 358M parameters, 1.2B to 1.6B tokens). It is not a size effect and says nothing about 1e21.
  - T is a question answering macro of 20 units. The math target is one unit of 1,047 items that sits below chance for the proportional mixture.
  - The comparator's value was known before data. The OBE Easy aggregate is the weaker BPB comparator: same-task BPB ranks T at 0.79.
  - The calibration mixtures were used to choose the primary score. M accuracy comes from the batched scorer, S and L accuracy from the official harness.

### Not tested

- 16.22 Hinted against hinted across sizes (Part 14, stopped). L accuracy beyond 30 mixtures. Any size above 7.2e18 FLOPs. Marin's own hinted protocol. Another task, teacher or level. Whether the hint adds to the student alone (the runner has no student-only cell).

### Lists

Calibration (20): `run_00130,run_00211,run_00112,run_00146,run_00139,run_00128,run_00195,run_00027,run_00219,run_00007,run_00205,run_00010,run_00101,run_00087,run_00108,run_00196,run_00175,run_00126,run_00096,run_00120`

Stage 1 (100, in order): `run_00020,run_00085,run_00114,run_00221,run_00181,run_00176,run_00203,run_00164,run_00157,run_00115,run_00047,run_00229,run_00071,run_00147,run_00218,run_00127,run_00184,run_00150,run_00084,run_00215,run_00094,run_00194,run_00016,run_00138,run_00107,run_00129,run_00086,run_00051,run_00189,run_00025,run_00054,run_00119,run_00037,run_00069,run_00095,run_00199,run_00165,run_00222,run_00065,run_00055,run_00239,run_00012,run_00113,run_00197,run_00172,run_00091,run_00092,run_00105,run_00043,run_00207,run_00040,run_00180,run_00004,run_00200,run_00056,run_00058,run_00035,run_00161,run_00068,run_00124,run_00154,run_00082,run_00132,run_00178,run_00206,run_00076,run_00024,run_00228,run_00191,run_00140,run_00134,run_00110,run_00014,run_00145,run_00204,run_00074,run_00045,run_00135,run_00039,run_00077,run_00186,run_00063,run_00182,run_00072,run_00122,run_00170,run_00220,run_00121,run_00136,run_00198,run_00232,run_00088,run_00202,run_00041,run_00078,run_00212,run_00233,run_00049,run_00142,run_00093`

Stage 2 (118, in order): `run_00231,run_00079,run_00148,run_00155,run_00213,run_00160,run_00183,run_00163,run_00034,run_00044,run_00167,run_00143,run_00097,run_00081,run_00022,run_00111,run_00118,run_00038,run_00064,run_00042,run_00102,run_00073,run_00052,run_00030,run_00050,run_00185,run_00131,run_00151,run_00217,run_00234,run_00187,run_00209,run_00089,run_00009,run_00117,run_00166,run_00033,run_00008,run_00210,run_00106,run_00067,run_00080,run_00159,run_00021,run_00026,run_00227,run_00156,run_00003,run_00046,run_00168,run_00133,run_00031,run_00053,run_00090,run_00013,run_00201,run_00061,run_00103,run_00224,run_00006,run_00225,run_00192,run_00098,run_00226,run_00193,run_00109,run_00137,run_00238,run_00158,run_00062,run_00060,run_00173,run_00099,run_00153,run_00023,run_00100,run_00032,run_00125,run_00048,run_00144,run_00011,run_00149,run_00015,run_00177,run_00223,run_00190,run_00216,run_00236,run_00083,run_00057,run_00174,run_00017,run_00152,run_00230,run_00214,run_00059,run_00162,run_00104,run_00019,run_00208,run_00075,run_00018,run_00029,run_00169,run_00171,run_00123,run_00237,run_00141,run_00028,run_00116,run_00235,run_00005,run_00002,run_00188,run_00036,run_00070,run_00179,run_00066`

Analysis script: `analyze_p16.py <look> <repo> <root> <problems> <out>`, look in 1, 2, dry; spec as in the draft analysis section, kept with the script.

## Part 17: seed noise against mixture gaps on Calvin's ladder (CPU, $0)

Written December 9, 2026, before the script below existed or ran. Deepak approved this $0 step on December 9.

**Question.** A first step suggested in Marin discussion for small-scale mixture and batch-order work is 3 to 4 seeds of one fixed mixture at 1e19 or 3e19 FLOPs, because signal may be very expensive; the data-mixing team names strong signal from small runs as the hard part. On Calvin's own mixing ladder, how large is training-seed noise for a fixed mixture next to the gaps between the mixtures his optimizer produces, and does the small-rung ranking match the large rungs?

### Marin alignment

| Item | Marin | Ours |
|---|---|---|
| Runs | Calvin's mixing ladder, `Calvin-Xu/mariner-data` `ladder/ladder.csv` (revision `836a894`): 6 mixtures (mariner and olmix, each optimized for Uncheatable or OBE Easy; proportional; unimax8) at 3e18, 2e19, 3e20 and 1e21 FLOPs | Same rows, no new runs |
| Seeds | 3e18: three trainer seeds for each of the 6 mixtures, plus 10 data seeds of proportional (`proportional_noise_3e18_*`). One run per mixture at 2e19 and above | Same |
| Metrics | Calvin's objectives (#6602): `bpb__uncheatable` and `bpb__obe_easy`, as stored | Same columns |
| Suggested step | 3 to 4 seeds of one fixed mixture at 1e19 or 3e19 | Not available: no repeats above 3e18 on this ladder. 3e18 repeats stand in, and Delphi seeds 42 and 62746 (Uncheatable, `results/delphi_ppl_coupling.json`) show how seed noise changes from 3e18 to 1e22 on another recipe |

Deviations approved by Deepak on 2026-12-09: no new runs; 3e18 repeats stand in for the suggested 1e19 to 3e19 repeats.

**Seen before writing.** I printed the two objective columns for all 44 rows while checking the data. I saw that the 3e18 order of the 6 mixtures looks the same as at 1e21 on both objectives, and that trainer-seed spread at 3e18 looks near 0.001 to 0.004. This part is therefore descriptive. It confirms and sizes what was seen; it does not test a hypothesis blind.

**Analysis** (`ladder_seed_signal.py`, output `results/ladder_seed_signal.json`):
- Seed SD at 3e18, per mixture (trainer seeds, n = 3) and for proportional (data seeds, n = 11 including the base run), on each objective. Pooled trainer-seed SD over the 6 mixtures (12 df).
- Mixture gaps: every pair of the 6 mixtures at each rung (15 pairs), in units of the pooled 3e18 SD.
- Seeds per arm for 80% power at two-sided 0.05 to detect a gap g: n = 2 (1.96 + 0.84)^2 SD^2 / g^2, for the observed 2e19 and 1e21 gaps and for gaps of 0.001, 0.002 and 0.005 BPB.
- Rank transfer: Kendall decision accuracy of the 3e18 order (mean over seeds, and single seed 0) against 2e19, 3e20 and 1e21. Bootstrap over the three seeds is not meaningful with n = 3, so the single-seed accuracy is shown for each of the three seeds.
- Delphi: |seed 42 minus seed 62746| / sqrt(2) on Uncheatable at each of 11 rungs, as the change of seed SD with scale. Another recipe and data; context only.
- Limits to state: 6 mixtures chosen to differ, so gaps are large by design; one run per mixture above 3e18; the target rungs carry their own seed noise; this says nothing about small effects such as batch order, which need the seed counts in the table.

Correction, December 9, 2026, after the first run: proportional has one trainer-seed run at 3e18 (its other 10 runs vary the data seed), so the pooled trainer-seed SD uses the other 5 mixtures, 10 df, not 6 mixtures and 12 df. Proportional's single-seed rank uses its one run.
