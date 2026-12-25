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

Added December 1, 2026, before any GPU run on Calvin's repeat checkpoints. Amended December 1 before the full 30-checkpoint sweep following two independent red-team audits.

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

Added December 1, 2026, before any GPU run on the 27 checkpoints from `3e18` to `6e20` or on the two new blind tasks. Amended December 1 before launching `small_all` following two independent red-team audits.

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

Added December 2, 2026, before any Part 6 GPU run, incorporating two independent red-team audits. The CS221 report remains frozen at `e9c34e2` (zero risk to the December 4 submission).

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

Added December 2, 2026, before any Part 7 GPU run, incorporating two independent red-team audits. All runs execute on a single pinned PyTorch/CUDA container and identical GPU SKU (zero codebase/hardware drift), using locally pretokenized mmap pools from ungated `HuggingFaceFW/fineweb-edu` and `mlfoundations/dclm-baseline-1.0` with the Llama-3 128k tokenizer and Liger fused linear cross-entropy.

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

**Amendment 9.5, December 5, 2026, after an independent red-team of Amendment 9.4 and before any fidelity gate result was computed.**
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
- Review fixes (independent review): pooled correlations use Fisher SE $1/\sqrt{df-2}$; the Delphi coupling uses the same-code seed pair with permutation p-values, as in 9.1; the bootstrap for analysis A drops pairs of duplicated mixtures, as in 9.0; a sensitivity check applies the filter with the single-run item SE (18 groups).

**Order and integrity.** Commit this section; run the pilot; record the pilot gate in `results.md`; red-team the protocol and pilot (one independent review; a second audit is owed); then run the queue. Each pod is named `marin-p9-*`, has a wall-clock self-terminate set from the cap, and a local watchdog that terminates it by API at the same deadline. Code fixes after the first scoring are amendments with commits.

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

## Part 18: public seed repeats in Marin's W&B (CPU, $0)

Written December 9, 2026, after listing run names and before reading any metric value of these runs. Deepak approved this free check on December 9.

**Question.** A first step suggested in Marin discussion is 3 to 4 seeds of one fixed mixture at 1e19 to 3e19 FLOPs before trusting small-scale mixture or batch-order signal. Which seed repeats of fixed mixtures already exist in Marin's public W&B, at what compute, and how large is their seed spread next to the mixture differences in the same experiments?

### Marin alignment

| Item | Marin | Ours |
|---|---|---|
| Runs | Finished training runs in W&B `marin-community/marin` and `marin-community/marin_moe` whose names differ only by a seed token: Will Held's d512 MoE mixture runs (`h100-d512-mix-*-seed*`, `h100-d512-mixprior-*-seed*`), Calvin's mixture runs (`branch_*`, `prefix_*`, `fiberrep_*`, `optfiberrep_*`, `wsd80_repeat_*`, `propvar_*`), Michael Ryan's curation runs at 2e19, Rohith's Delphi seed repeats, David Lundgren's d768 duplicate | Same runs, read only |
| Metrics | Each run's own logged final eval: Uncheatable macro BPB and Paloma macro BPB where logged (key names vary by code version) | Same keys; a group is used only if all its runs log the same key at the same final step |
| Compute | From each run's config and summary (parameters, tokens) | 6 N D estimate when FLOPs are not logged, labeled as an estimate |

Deviations: none.

Sources checked: W&B `marin-community/marin` and `marin-community/marin_moe` (run names, 6,490 runs matching seed or repeat patterns); Hugging Face `Calvin-Xu/mariner-data`, `marin-community/delphi-*`, `open-athena/Marin-Mochi-Ladder-*`; GitHub #9541, #11870, #11871, #12553, PR 10555.

**Analysis** (`wandb_seed_groups.py`, output `results/wandb_seed_groups.json`):
- Groups: runs whose display names match after removing seed tokens, with the same user and project, finished, and with a config that differs only in seed fields, run id and paths. Groups with any other config difference are listed separately with the differing keys and are not used for the seed SD.
- Per group: n, compute estimate, mean and SD of each metric.
- Where one experiment has several mixture groups with repeats (Will's d512 runs, Calvin's branch and prefix runs), the gaps between group means in units of the pooled within-group SD, and seeds per arm for 80% power (known-SD formula as in Part 17, with the t-test count beside it).
- Descriptive. No claim is made for a group with fewer than 3 runs beyond its listed values.

## Part 19: OBE Easy BPB seed spread on the Delphi seed checkpoints (CPU, $0)

Written December 9, 2026, before computing any OBE Easy aggregate from these files. This is plan item A. Deepak approved it as a GPU run (about $10); the per-task BPB of all 33 Delphi checkpoints is already in `results/p9_units.json` (Part 9 scorer), so no GPU is needed.

**Question.** At the suggested scale (Delphi budgets 9e18 to 9e19, plus the rest of the ladder), how large is the seed spread of Calvin's OBE Easy objective, next to the Uncheatable spread already known? This gives the seed counts for OBE Easy that Part 17 could only take from 3e18.

### Marin alignment

| Item | Marin | Ours |
|---|---|---|
| Models | Delphi ladder, seeds 42 and 62746 (same code), seed 0 (older code at 8 of 11 budgets), PR 10555 | Same 33 public checkpoints |
| Objective | Calvin's `bpb__obe_easy`: mean of 51 task BPBs; the 4 MMLU groups are item-weighted means of their subjects | Same formula from Part 9 per-task BPB, MMLU weights from the test split counts (`mmlu_test_counts.json`) |
| Scorer | Marin eval harness (Calvin's swarms) | Part 9 batched scorer, gated against Calvin's values within 0.002 BPB per task |

Deviations: none in the target; the scorer is ours, as in Part 9.

Sources checked: W&B `marin-community/marin` (`rohithk` `delphi-seed-repeats-*`); Hugging Face `marin-community/delphi-*`, `Calvin-Xu/mariner-data`; GitHub PR 10555, #6602.

**Checks before use.** Recompute the same aggregate for the Part 7 checkpoints in `p9_units.json` and compare with their true 51-task OBE Easy BPB in the ledger; report the max absolute difference. If it exceeds 0.003, report it and do not use the Delphi values.

**Analysis** (`delphi_obe_seed.py`, output `results/delphi_obe_seed.json`): per budget, the same-code SD (seeds 42 and 62746, 1 df) and the 3-seed SD; pooled same-code SD over 9e18 to 9e19 (5 budgets, 5 df) with a chi-square 95% interval; the ratio to the Uncheatable SD on the same pairs; seeds per arm for gaps of 0.002, 0.005 and 0.01 BPB.

**Amendment 19.1 (December 9, before any Delphi aggregate was computed).** The preregistered check cannot run: the Part 7 rows of `p9_units.json` hold only 3 BPB tasks, not 51. Replacement check: the Part 9 scorer gate on Delphi `3e18-default` against the official harness (RC plus BPB51, max per-task BPB difference 0.0032, results.md Part 9). Sensitivity: report the pooled SD also with unweighted MMLU subject means, since the item-weighted group mean is our reading of Calvin's aggregate.

## Part 20: BPB two-stage baseline against Marin's hinted fits (CPU, $0)

Draft written December 9, 2026, before any two-stage forecast with a Paloma input, and before any Mix25 or Snowflake two-stage forecast, was computed. This is plan item C. Deepak approved it on December 9 as a GPU run on Delphi GSM8K (about $20 to $40). No GPU is needed. Part 20B changes the testbed and needs his yes.

**Correction to the plan first.** The plan says that #11870 lists the BPB two-stage baseline on Delphi GSM8K as not done. That is wrong.

- On Delphi GSM8K the baseline is done. The paper has it (`experiments/forecasting/two_stage.py`). Marin reproduced it on November 20 with `hinted_fit.py` (logbook 67, `scripts/reproduce_paper.py`), and the merged test `test_two_stage_baseline_reproduces_paper_on_delphi` pins it: absolute error at 1e23 of 0.1628, 0.2300, 0.2304, 0.2347 and 0.2364 for 9 down to 5 fitted rungs. The hinted ensemble has 0.017 at 9 fitted rungs.
- "Not done" in the #11870 status of December 2 is about Marin's decision testbeds: OlympiadBench at H = 0 on Mix25 (target Mochi base) and Snowflake (target Snowball base). The logbook fit scripts pass `bits_per_byte=None` there, so `fit_ladder` skips the baseline.
- Marin's logbook states that Delphi only validates code and that conclusions come from the hero ladders.

**Question.** With `fit_two_stage_baseline` exactly as merged: (A) on Delphi GSM8K, does the baseline behave the same with the Paloma BPB input that #11867 and #11870 name as with the reference-solution BPB that Marin and the paper ran? (B) On Marin's #11870 testbeds, what does the baseline forecast for the held-out rung and for the big model, next to Marin's posted hinted and sigmoid forecasts?

### Marin alignment

| Item | Marin | Ours |
|---|---|---|
| Fit code | `lib/marin/src/marin/scaling_laws/hinted_fit.py` at `608b301284` (PR [#11891](https://github.com/marin-community/marin/pull/11891), unchanged on main `74fcb047`): `fit_ladder`, `fit_joint_law` (162 starts), `fit_sigmoid_baseline`, `fit_two_stage_baseline` (power law with exponent 0 to 2 and L_inf 0 to 1, 4 starts; unbounded sigmoid link, 4 starts; unweighted least squares on cell accuracies), `bootstrap_forecasts` | The same file at the same commit, imported unchanged (numpy and scipy only) |
| 20A data | Paper rollouts, `tatsu-lab/hinted-scaling-laws@c0490e53` (GitHub): `gsm8k__no_hint.csv`, `gsm8k__mask.csv`, `gsm8k__truncate.csv`, `models.csv`, `bpb_delphi.csv`. 12 rungs, 34 checkpoints, first 256 test problems, 64 rollouts at H = 0, 32 at each of H = 0.1 to 1.0 | The same files, fetched at run time (the repo has no license, so nothing is copied). Capability from `models.csv`, as Marin |
| 20A target and rungs | Unhinted accuracy of the 1e23 rung (original seed, 0.2587). Hinted and sigmoid fits: 12 rungs, seed means, smallest t = 7 to 11 rungs fitted. Two-stage: original seed, the ten rungs with released BPB, smallest t = 5 to 9 fitted ([#11868](https://github.com/marin-community/marin/issues/11868), logbook `scripts/reproduce_paper.py`) | The same two ladders and the same t. Added: the two-stage fit on the 12-rung seed-mean ladder at t = 7 to 11, which W&B BPB allows |
| 20A BPB input | Run: `bpb_delphi.csv` (BPB of the GSM8K reference solutions, ten original-seed models). Named but not run: Paloma BPB ([#11867](https://github.com/marin-community/marin/issues/11867), [#11870](https://github.com/marin-community/marin/issues/11870) body) | Step 1 reproduces Marin's run. Step 2 uses Paloma BPB from each training run's W&B summary |
| 20B testbed | OlympiadBench at H = 0 (PR [#12569](https://github.com/marin-community/marin/pull/12569), draft). Mix25 d512, d768, d1024, d1536 fitted, target Mochi base step 390251. Held-out check: d512 to d1024 fitted, target d1536. Snowflake d512, d768, d1024 fitted, target Snowball base. Held-out check: d512 and d768 fitted, target d1024 (#11870 status of December 2; logbook `olympiadbench/fit_olymp.py`, `fit_snowflake.py`) | The same four forecasts, baseline column only |
| 20B capability | log10 of logged training FLOPs, constants in the fit scripts: Mix25 1.00161e19, 5.48053e19, 2.73590e20, 1.83131e21; Mochi 2.79981e24; Snowflake 1.5639e20, 8.7136e20, 1.2120e21; Snowball 1.650e23 | The same constants. The Mix25 values equal W&B `throughput/total_gflops` of `h100-mix25-20260912-d*` |
| 20B accuracy | Per-problem pass strings in Marin's S3 (not public), 655 or 658 problems, 32 rollouts | Posted cell accuracies, 3 decimals: Mix25 0.006, 0.012, 0.017, 0.035; Snowflake 0.008, 0.015, 0.026; observed Mochi base 0.3766 and Snowball base 0.3615 |
| 20B BPB | Not run (`bits_per_byte=None`). Named input: Paloma BPB | W&B `eval/paloma/macro_bpb` at the evaluated step of the four Mix25 runs (`marin-community/marin_moe`). Snowflake: no public run found, so those rows do not run |
| Intervals | `bootstrap_forecasts` over problems; #11870 plans paired intervals for baseline error minus hinted error | 20A: the same function. 20B: not possible without per-problem records; a rounding band and a sampling band replace it |
| Use | Gate for Stage 2 in #11870: the hinted Mochi forecast must beat both baselines. Marin decided on December 2 (Stage 2 went ahead; levels are not forecast reliably) | Fill the missing baseline column. No new gate |

Deviations: 20A has none in code, data, target or rungs. Deviations approved by Deepak on 2026-12-09 for 20B (chat: "1. approve"): (1) the testbed is Mix25 and Snowflake on OlympiadBench, not the Delphi GSM8K testbed he approved; (2) inputs are posted 3-decimal accuracies, not Marin's per-problem records; (3) no problem bootstrap, bands instead; (4) the BPB key is our choice, because Marin names "Paloma BPB" and has not run it (primary `eval/paloma/macro_bpb`). After his yes, replace this line with `Deviations approved by Deepak on YYYY-MM-DD` and the list.

Sources checked: W&B `marin-community/marin` (Delphi `isoflop-*`, `delphi-seed-repeats-*` and `adamh-scaling-ladder-nemotron-optimal-1e+23-v5-27f2fb`: all log `eval/paloma/macro_bpb`) and `marin-community/marin_moe` (`h100-mix25-20260912-d512` to `d1536`, `h100-mix25-dup-seed1-d768`, `hinted-lce*`, and, added after an independent review, `mochi-tail-ab-390251-20261125` in group `moe-hero-ep-checkpoint-eval` with Mochi base Paloma BPB; no Snowflake rung under `snowflake`, `snowball-overtrained`, `overtrained`, `lce-262k`); Hugging Face `open-athena/Marin-Mochi-Ladder-Mix25-*`, `open-athena/Snowflake-d*-Base-262K-2026.10.19` (cards give a GCS path and no W&B link), and no Hugging Face dataset `tatsu-lab/hinted-scaling-laws` exists (the data is the GitHub repo); GitHub marin #9541, #11866 to #11871, #12552, #12553, PRs #11891 and #11905 (merged), #12569 (draft), #12530 (closed), `tests/scaling_laws/test_hinted_fit.py`, branch `dml/contam-hinted` (last commit December 3), marin-logbooks branch `codex/67-hinted-scaling-laws` at `939b2ed8`, `tatsu-lab/hinted-scaling-laws@c0490e53`.

### Seen before writing

- All of Marin's and the paper's numbers named above, and Marin's posted forecasts (20.6).
- Inputs only: `eval/paloma/macro_bpb` of the four Mix25 runs (1.3635, 1.2628, 1.1441, 1.0358), of the duplicate d768 run (1.2694), of two Delphi 9e18 runs and of the 1e23 run (0.8549). No forecast was computed from them.
- Cell accuracies of the public Delphi rollouts (Part 21 table).

### 20A: Delphi GSM8K (code-validation testbed)

- 20.1 Ladders. L10: original seed, rungs 3e18, 9e18, 2e19, 3e19, 9e19, 2e20, 3e20, 1e21, 1e22, 1e23. L12: all 12 rungs, score = mean over the rung's seeds, 1e23 has the original seed only. Target for both: unhinted accuracy at 1e23.
- 20.2 Gate, before any new number is read. With `bpb_delphi.csv` on L10 the two-stage absolute errors must equal 0.1628, 0.2300, 0.2304, 0.2347, 0.2364 (t = 9 to 5) to 4 decimals. On L12 the sigmoid and ensemble absolute errors must equal `PAPER_DELPHI_FORECAST` of `reproduce_paper.py` (t = 7 to 11: sigmoid 0.1931, 0.2081, 0.2184, 0.2210, 0.1165; ensemble 0.0735, 0.0355, 0.0171, 0.0606, 0.0189). A miss stops the part until the code is fixed.
- 20.3 BPB inputs from W&B summaries, one value per training run. Primary: `eval/paloma/macro_bpb`. Also reported: `eval/paloma/c4_en/bpb` (the default key of `isoflop_analysis.py`) and `eval/uncheatable_eval/macro_bpb`. L10 uses the original-seed run of each rung. L12 uses the mean over the same seeds as the accuracy. The target's BPB is not an input: the power law forecasts it.
- 20.4 Table. For each ladder and t: absolute error at 1e23 of masking, truncation, the ensemble, the sigmoid baseline and the two-stage baseline with each BPB input (and with `bpb_delphi.csv` on L10).
- 20.5 Primary metric. D = |two-stage error| minus |ensemble error| on L12 at t = 9 (Marin's headline row: rungs 3e18 to 6e20 fitted), two-stage with `eval/paloma/macro_bpb`. Interval: 100 problem resamples with seed 0 (the count and seed of `reproduce_paper.py`), the same draw for every cell and for the target, percentiles 2.5 and 97.5; the 90% interval that Marin prints is shown beside it. Labels: "two-stage worse" if the interval is above 0, "two-stage better" if below, else "not separated". Secondary, same rule: L10 at t = 9, L12 at t = 11, and D against masking alone, truncation alone and the sigmoid baseline. Stage split at t = 9: error of the power law against the observed 1e23 BPB, and error of the link at the observed BPB.

### 20B: Mix25 and Snowflake on OlympiadBench (the item #11870 lists as not done)

- 20.6 Marin's posted forecasts at H = 0 (observed; masking, truncation, ensemble, sigmoid). Mix25 held-out d1536: 0.035; 0.028, 0.010, 0.019, 0.028. Mochi base: 0.377; 0.333, 0.499, 0.416, 0.321. Snowflake held-out d1024: 0.026; 0.024, 0.010, 0.017, 0.017. Snowball base: 0.362; 0.117, 0.114, 0.116, 0.359 (interval 0.19 to 0.73).
- 20.7 Input gate. Refit `fit_sigmoid_baseline` from the posted accuracies and constants. It must return Marin's posted sigmoid forecast within 0.003 for the held-out rungs and within 0.02 for the big models. If it does not, the posted precision is too coarse: report the two-stage rows with their bands, label them "inputs unverified", and give no comparison label.
- 20.8 Forecasts. `fit_two_stage_baseline(capability, bits_per_byte, accuracy).predict(target)` for the four cases of the alignment table. Snowflake rows run only if `eval/paloma/macro_bpb` of the three rungs is found in public W&B; no other metric is substituted. Sensitivity for Mix25: `eval_dropless/paloma/macro_bpb`, `eval/paloma/c4_en-llama3/bpb`, `eval/uncheatable_eval/macro_bpb`, `eval/macro_bpb`.
- 20.9 Identification. The power law has 3 parameters and the link has 2. Mix25 to Mochi has 4 rungs (1 degree of freedom in the power law), the Mix25 held-out fit and Snowflake to Snowball have 3 (none), the Snowflake held-out fit has 2 (fewer points than parameters). For each case print the forecast and cost of all 16 start pairs. Label a forecast "not identified" if two start pairs whose costs are within 1e-10 of the best differ by more than 0.01 in the forecast. A forecast that is not identified gets no comparison label.
- 20.10 Bands, in place of Marin's bootstrap. Rounding band: each posted accuracy drawn uniformly within plus or minus 0.0005, 1,000 draws, minimum and maximum of the forecast. Sampling band: each accuracy drawn as Binomial(655, p) / 655, 1,000 draws, percentiles 2.5 and 97.5. One Bernoulli per problem is at least as wide as a problem bootstrap of 32-rollout pass rates, so this band is an upper bound. Both are labelled as not Marin's interval.
- 20.11 Reading. For an identified forecast: "closer than the hinted ensemble" if the whole rounding band of the absolute error is below the ensemble's posted absolute error, "farther" if the whole band is above, else "not separated". The same against masking and against the sigmoid baseline. No significance is claimed.

### Cells, cost, stop rules

- No GPU cell. Every hinted cell that Marin's Delphi fit uses is public: masking and truncation at H = 0.1 to 1.0 and H = 0 for all 34 checkpoints. Our local copy lacks `gsm8k__truncate.csv` and `bpb_delphi.csv`; both are at the pinned commit.
- A GPU path for 20B does not exist inside the cap: the per-problem OlympiadBench records are in Marin's S3, the Mix25 rungs need Marin's vLLM fork, and Mochi base was scored on 32 H100s.
- Cost $0. About 300 bootstrap refits of `fit_ladder`; time measured on the first one. If one refit takes more than 60 s, cut to 50 resamples (Marin's count in `fit_olymp.py`) and record it.
- Stop rules: 20.2 fails; or 20.7 fails (then 20.7 applies). Script `two_stage_baseline.py`, output `results/two_stage_baseline.json`; the script is committed with the 20.2 gate output before 20.3 runs.

### Forecast, written before data

Judgments, not rules. 20A: "two-stage worse" at t = 9 with Paloma BPB, absolute error 0.15 to 0.24, chance about 0.8. The link is fitted on unhinted accuracies below 0.08, so the BPB source matters little. 20B: the Mochi forecast is identified but moves by more than 0.1 inside the sampling band; the 2-rung Snowflake forecast is not identified.

### What result would change what Marin does

- 20A: nothing in Marin's plan depends on Delphi. It tells Marin whether the Paloma input of #11867 gives the same answer as the input its test pins.
- 20B, identified and closer than the ensemble on Mochi (ensemble error 0.039): a second baseline that the hinted level forecast does not beat, on the testbed of the #11870 gate. It supports the logbook's planned refit with bits per byte in place of compute.
- 20B, far off or not identified: the baseline cannot be used on 3-rung and 4-rung ladders. Marin can drop it from the gate or state the number of rungs it needs.
- In both cases Marin's Stage 2 decision is already made. The result completes the record of #11870; it does not reopen the decision. Marin can run the same lines on its per-problem records in minutes, with the real bootstrap.

### State with any result

- 20B uses rounded public numbers and no problem bootstrap. Accuracies of 0.006 to 0.035 on 3 or 4 rungs carry little information for a 5-parameter baseline.
- Delphi original seeds come from February runs and seeds 42 and 62746 from September at 8 of 11 budgets.
- `models.csv` gives 1e21 and 1e22 as capability; W&B logs 9.39e20 and 9.35e21 for those runs. We keep Marin's values.
- Not tested: BPB as the capability axis of the joint law (logbook next action (d)); MATH-500; agentic evals; the SFT recipe test of #11871.

## Part 21: Marin's hinted GSM8K on swarm checkpoints, a floor and noise gate (GPU, cap $40)

Draft written December 9, 2026, before any swarm checkpoint is scored with Marin's protocol. This is plan item D. Deepak approved on December 9: PR 11905 masking at H = 1, 10 repeats and 20 mixtures, stop if mixture spread is not above seed spread, on base swarm models. The other deviations below are new and need his yes.

**Question.** For Calvin's use (ranking pretraining mixtures from small runs): with Marin's merged hinted GSM8K protocol, is masking at H = 1 off the floor on swarm checkpoints? If it is, do 20 mixtures differ more than 10 seed repeats?

### Known before data ($0, public Delphi rollouts of the paper, computed December 9)

Accuracy in percent, 256 problems. Seeds in the order 42, 62746, original (0 at 5e19).

| Delphi rung (parameters, tokens) | Unhinted | Masking H = 1 by seed | Mean | Seed SD | Truncation H = 1 |
|---|---|---|---|---|---|
| 3e18 (447M, 1.2B) | 0.5 | 1.0, 1.9, 1.2 | 1.4 | 0.5 | 0.2 |
| 9e18 (550M, 2.9B) | 0.9 | 8.6, 38.9, 23.6 | 23.7 | 15.2 | 3.3 |
| 2e19 | 1.7 | 42.6, 44.3, 29.2 | 38.7 | 8.2 | 3.6 |
| 3e19 | 1.5 | 43.2, 47.8, 52.6 | 47.9 | 4.7 | 4.3 |
| 5e19 | 1.7 | 46.9, 35.5, 62.4 | 48.3 | 13.5 | 5.4 |
| 1e21 | 2.1 | 79.7, 82.2, 80.7 | 80.9 | 1.3 | 11.7 |
| 1e22 | 7.4 | 88.5, 98.7, 96.2 | 94.5 | 5.3 | 31.8 |

- Masking at H = 1 shows the full reference solution (all words kept, no answer redaction). It is the easiest cell of the merged protocol. Truncation is lower at every rung, so it is not run.
- Swarm sizes: Llama 160M/1.2B is 1.1e18 FLOPs, Qwen3 360M/1.6B is 3e18, Llama 200M/6B is 7.2e18. At equal FLOPs the swarm models have fewer parameters than Delphi.
- So the main swarm (Qwen3, 3e18) is expected at the floor. Llama 200M/6B lies between a floor rung and a rung where three seeds span 8.6% to 38.9%.
- Context. Marin serves with 4,096 tokens. Qwen3 360M has 4,096. The Llama swarm models have `max_position_embeddings` 2048. A masking H = 1 prompt has 3,083 to 6,755 characters (median 4,815), about 1,340 to 1,720 tokens at the median. With the 512-token output, an estimated 20% to 68% of the 256 problems pass 2,048 tokens, and for up to 13% the prompt alone may pass it. Step 21.2 measures the exact counts.

### Marin alignment

| Item | Marin | Ours |
|---|---|---|
| Method | PR [#11905](https://github.com/marin-community/marin/pull/11905), merged December 3 at `a699d50007`: protocols `gsm8k-hinted-none`, `-masking`, `-truncation` (`experiments/evaluation/benchmarks/hinted.py`). Prompts from `taskcompendium.importers.tatsu_lab.hinted.gsm8k_rows`: a `Hint:` line on every exemplar and on the target; masking keeps a seeded random ceil(H x words) words; no teacher | The same functions at the same commit. Prompts built once on CPU and stored with their sha256. Cells: H = 0 and masking H = 1 |
| Task | GSM8K `openai/gsm8k@740312ad`, first 256 test problems, 5-shot (lm-eval seed 1234 exemplars) | Same |
| Sampling | Temperature 0.4, top-p 1, top-k 1000 with a hint and off at H = 0, 512 output tokens, stops `Question:`, `</s>`, `<|im_end|>`, 64 trials at H = 0 and 32 at H > 0, no seed. The client lowers `max_tokens` in steps of 64 (not below 64) when the prompt does not fit the context | The same values and the same rule |
| Scorer | `taskcompendium/importers/tatsu_lab/gsm8k_grader.py`: first `####` number, numeric equality (the paper's rule) | The same file |
| Serving | Marin's vLLM fork through `marin-serve iris`, bf16, `--max-model-len 4096`, one H100 per model; direct client `replication/sample_hinted_gsm8k.py` (logbook 67), one request per prompt with `n` rollouts | Stock vLLM (one pinned release) on one RunPod H100, bf16, a client with the same request fields. `--max-model-len` 4096 for Delphi and Qwen3, 2048 for Llama 200M/6B |
| Models and sizes | Delphi base ladder, 3e18 to 1e23 (code gate #11868). Mix25 d512 to d1536, 1.0e19 to 1.8e21 FLOPs, and Snowflake rungs: base, LCE and SFT ([#11869](https://github.com/marin-community/marin/issues/11869), [#11871](https://github.com/marin-community/marin/issues/11871)) | Calvin's base swarm checkpoints: Qwen3 360M/1.6B (`mariner-swarm-qwen3-360m-1p6b@978e52e5`) and Llama 200M/6B (`mariner-swarm-llama-200m-6b@e211cb4b`). Delphi 9e18 as sentinel |
| Use | Forecast a big model's unhinted level (#11870). Detect SFT data-recipe changes at one size (#11871): masking at H = 1 on OlympiadBench moves 2 to 17 points, one seed pair differs by 1.6 points | Rank pretraining mixtures at one small size |
| Statistic | Change against clean SFT at the same size; forecast error | SD over 20 mixtures divided by SD over 10 repeats, the rule of Parts 10 and 14 |

Deviations: needs Deepak's approval, except (1) and the masking cell of (2), which he approved on 2026-12-09. (1) Base swarm checkpoints at 3e18 and 7.2e18 and the mixture-ranking use; Marin uses ladder rungs of 1e19 and more and SFT recipe changes. (2) Two of the 21 cells: H = 0 and masking H = 1; no truncation and no other level. (3) GSM8K, the only merged hinted task; Marin's recipe signal is on OlympiadBench (#12569, draft). (4) Stock vLLM on RunPod, not Marin's fork and cluster; the sentinel covers this. (5) Llama 200M/6B is served at its own limit of 2,048 tokens, so Marin's `max_tokens` rule acts on many problems, and problems that leave fewer than 64 output tokens are dropped for that swarm. (6) The SD-ratio gate is ours, not a Marin statistic. After his yes, replace this line with `Deviations approved by Deepak on YYYY-MM-DD` and the list.

Sources checked: W&B `marin-community/marin` (no run with a hinted metric) and `marin-community/marin_moe` (`hinted-lce*` training runs of the ladder rungs only; no swarm run); Hugging Face `Calvin-Xu/mariner-data`, `Calvin-Xu/mariner-swarm-llama-200m-6b@e211cb4b` (config: 2,048 positions), `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b@978e52e5`, `marin-community/delphi-9e18-550Mparams-2.9Btokens`; GitHub marin #9541, #11866, #11868, #11869, #11870, #11871, #12553, #6602, PRs #11905 (merged) and #12569 (draft), marin-logbooks `codex/67-hinted-scaling-laws` at `939b2ed8` (`replication/sample_hinted_gsm8k.py`, `serve_delphi.sh`, `delphi_compare.csv`), `tatsu-lab/hinted-scaling-laws@c0490e53`; no hinted result on swarm models).

### Steps and gates

- 21.1 Order of work: Deepak's yes on the deviations; this part committed; the analysis script committed with a dry run on the sentinel values of 21.3; then launch. Independent review before launch, as for Part 16.
- 21.2 CPU, $0, before launch. Build the 512 prompts (256 at H = 0, 256 at masking H = 1) with Marin's `gsm8k_rows`. Each H = 0 prompt must equal the paper's `exemplar_prefix` plus question from `gsm8k_delphi.jsonl`, byte for byte, and each target hint must equal `full_hint` of `gsm8k_solution_hints.jsonl`. Count tokens with each model family's tokenizer. Write to this file, as amendment 21.A: prompt length quantiles, the number of problems with `max_tokens` below 512, and the number dropped (fewer than 64 output tokens). Rule: if more than 26 problems (10%) are dropped at Llama 200M/6B, its cells do not run and the part covers Qwen3 only. Dropped problems are dropped for every checkpoint of that swarm.
- 21.3 Sentinel, first on every pod. `marin-community/delphi-9e18-550Mparams-2.9Btokens` (original seed), H = 0 with 64 trials and masking H = 1 with 32. Paper: 0.0067 and 0.2358. Marin's own rollouts: 0.0060 and 0.2264 (`delphi_compare.csv`). Pass: Marin's gate statistic, the paired z over the 256 problems against the paper's per-problem pass rates, is within plus or minus 3 for both cells. A fail stops the pod before any swarm cell. Timing rule: if the two sentinel cells take more than 20 minutes, stop and write a new cost before any swarm cell.
- 21.4 Stage 0, one pod, 42 cells on 21 checkpoints (516,096 generations): the sentinel; `proportional_repeat_00` to `_09` of Qwen3 360M/1.6B; `proportional_repeat_00` to `_09` of Llama 200M/6B. Each checkpoint: H = 0 with 64 trials, then masking H = 1 with 32.
- 21.5 Gate G0, per swarm: m = mean over the 10 repeats of masking H = 1 accuracy. "Floor" if m < 0.10, "ceiling" if m > 0.90, else "in range" (the bounds of Parts 10 and 14). Also reported: the mean at H = 0, the hint lift (H = 1 minus H = 0) with a problem bootstrap interval, the repeat SD, and the number of problems that any repeat solves.
- 21.6 Stop rule. If no swarm is in range, the part stops. No other level, method, task, checkpoint set or serving setting is tried: masking at H = 1 is the easiest merged cell, so no merged cell is then off the floor at these sizes.
- 21.7 Stage 1, only for a swarm that is in range: one pod, the sentinel plus 20 cells, masking H = 1 with 32 trials on the 20 mixtures of Parts 10, 14 and 16 (`run_00130, run_00211, run_00112, run_00146, run_00139, run_00128, run_00195, run_00027, run_00219, run_00007, run_00205, run_00010, run_00101, run_00087, run_00108, run_00196, run_00175, run_00126, run_00096, run_00120`). No H = 0 cell.
- 21.8 Primary metric, per swarm: R = SD of the 20 mixture accuracies divided by SD of the 10 repeat accuracies, masking H = 1, Marin's scorer. Pass: R at least 2, mixture mean between 0.10 and 0.90, all 30 cells complete. Reported with it: the F interval (R times 0.52 to 1.70), a bootstrap interval, the lowest R after removing any one mixture and any one repeat, R on the logit scale, and split-half reliability over problems. A fail is "not shown", not "no signal".
- 21.9 Power. A true SD ratio of 1 passes 2% of the time, 1.5 passes 19%, 2 passes 53%, 2.5 passes 80%, 3 passes 94% (F with 19 and 9 degrees of freedom).
- 21.10 Seeds. Llama 200M/6B repeats change the trainer seed. Qwen3 repeats change only the data seed, so R at Qwen3 is an upper bound; a pass there is written "against data-seed noise only".
- 21.11 A pass says that mixtures differ more than seeds at one size. It says nothing on transfer to a larger size. This part has no stage 2. Any next step is a new protocol.
- 21.12 Integrity. A cell is complete if every kept problem has a pass string of exactly 64 or 32 characters and the hits recomputed from the saved completions equal the saved hits. Missing cells get one rerun pod per stage, runner unchanged, sentinel first. No swarm score is set against another before its stage is complete. The first token id of each family's prompt must equal the config's BOS id. Completions stay local; nothing is uploaded.

### Cells and cost

| Stage | Cells | Generations | Time | Cost at $4.39/h | Hard stop |
|---|---|---|---|---|---|
| 0: sentinel, 10 + 10 repeats, H = 0 and masking H = 1 | 42 | 516,096 | 3.0 h | $13 | 4.5 h, $20 |
| 1: sentinel, 20 mixtures, masking H = 1, per swarm in range | 22 | 188,416 | 1.6 h | $7 | 3 h, $13 |

- Time basis: Marin's Delphi runs took 38 to 46 minutes for 180,224 generations on one H100, 65 to 79 generations per second. That is about 6 minutes for both cells of a checkpoint and 2 minutes for masking alone, plus 2 minutes of download and server start per checkpoint and 12 minutes of pod start. The throughput is Marin's on its cluster; the 21.3 timing rule checks ours.
- Expected spend: $13 if the part stops at stage 0, $20 with one stage 1. Cap $40 for the part: stage 0 at its hard stop ($20), one stage 1 at its hard stop ($13) and one rerun pod with a 1.5 h hard stop ($7). No pod starts unless spend so far plus every running pod at its hard stop is at most $40. Pods are removed by API when `FINISHED` appears and all files are pulled, and checked gone.
- New code needed: `pod/p21/` (prompt build, vLLM runner, launcher) and `analyze_p21.py`. Building the prompts needs Marin's `taskcompendium` at the pinned commit in a throwaway environment: ask Deepak first.

### Forecast, written before data

Judgments, not rules. Qwen3 360M: floor, chance 0.95. Llama 200M/6B: floor, chance 0.65; if in range, the repeat SD is 5 points or more and R is below 2, chance 0.75. The part stops at stage 0 with chance about 0.6 to 0.65. A pass of 21.8 at Llama 200M/6B: chance about 0.08.

### What result would change what Marin does

- Floor at both swarms (expected): Marin's merged hinted eval cannot be a swarm objective at 3e18 to 7e18. With the Delphi table, a usable score starts near 2e19 per run, where the SD over three seeds is still 5 to 15 points at H = 1; 238 runs at 2e19 are 4.8e21 FLOPs. For Calvin this rules out a hinted column in `mariner-data` at the current sizes. Marin's logbook already notes that the 3e18 Delphi rung barely responds, so this mostly confirms.
- In range but R below 2: seed noise is larger than mixture effects at this size; a hinted objective would need repeats per mixture.
- Pass at Llama 200M/6B: a hinted score separates mixtures on an archived swarm, with a context deviation. Worth a note to Calvin; no column is offered without a target that he names.
- The Delphi table above is new for Marin's noise floor in #12553, which rests on one SFT seed pair (1.6 points): on base Delphi models, the SD over three training seeds is 5 to 15 points at masking H = 1 from 9e18 to 5e19 (the original seed is older code at most budgets; the same-code pair at 9e18 is 8.6% against 38.9%). It costs $0 and does not need this part.

### State with any result

- One task, one cell, base models. Marin's reported signal is on SFT ladders and OlympiadBench.
- Stock vLLM, checked on one Delphi checkpoint only.
- Llama 200M/6B runs with a 2,048-token context; its levels do not compare with Marin's.
- Llama swarms are archived. Sampled runs use trainer seed 0, so a mixture cell and a repeat cell differ in trainer seed as well as mixture.
- Not tested: transfer across sizes, truncation, other hint levels, OlympiadBench, SFT, any size above 7.2e18.

**Status (December 9).** 20A runs now (no deviations, $0, approved as item C). 20B and Part 21 wait for Deepak's approval of their listed deviations; nothing in them runs before that.

**Amendment 18.1 and 19.1b (December 9, after results, from the independent review).** Part 18 now reads `eval_dropless/uncheatable_eval/macro_bpb` for MoE runs (Marin's MoE recipe names the dropless eval as held-out; the capacity-limited `eval/` value carries eval jitter of about 0.0013). Will's d512 repeats branch from step 393 of one trunk run; they are reported as data-order branches, not full seeds. Part 19 adds the same-pair Uncheatable ratio that this protocol promised and the 2e20 to 1e22 window. These are post hoc corrections, labeled as such in results.md.

## Part 22: four full seeds of one Calvin ladder mixture at 2e19 (GPU)

Draft written December 9, 2026, from a CPU and reading scout. No pod was started and no model was trained. Deepak approved on December 9, on the condition that public runs do not contain the suggested first step (Part 18): a reproduction check (about $20), then 4 seeds of one mixture at 2e19 (about $250), cap $300, RunPod H100 at $4.39 per hour. The scout found costs and deviations that this approval does not cover. They are listed below and need his yes.

**Question.** A first step suggested in Marin discussion is 3 to 4 seeds of one fixed mixture at 1e19 or 3e19 FLOPs. On Calvin's ladder recipe at his 2e19 rung, how large is the full-seed SD (trainer seed and data seed both changed) of `eval/uncheatable_eval/bpb` for the proportional mixture? Is it nearer the 3e18 value (0.0013 trainer seed, 0.0009 data seed, Part 17) or the Delphi pairs (about 0.001, Parts 17 and 18)?

### Known before data ($0, read December 9)

- Calvin's run `proportional_2e19-c5dbac` (W&B `marin-community/marin`, June 24, 2026): Qwen3-style model, hidden 1280, 13 layers, 10 heads, MLP 5120, 669,160,448 parameters; 9,902 steps of batch 128 at sequence length 4,096 (5,191,499,776 tokens); TPU v5p-16 (8 chips), 434k tokens per second, MFU 45%, 3.6 hours. Final `eval/uncheatable_eval/bpb` 0.9022358. This key equals `bpb__uncheatable` in `ladder.csv` to 7 decimals, and the per-set keys equal `bpb__uncheatable/<set>`.
- Calvin's run `proportional_3e18-ebc4aa`: hidden 896, 10 layers, 7 heads, 358,306,688 parameters; 3,007 steps of batch 128 (1,576,534,016 tokens); TPU v5p-8, MFU 46%, 1.1 hours. Final value 1.038342. The 11 proportional runs at 3e18 (this run and `proportional_noise_3e18_a` to `_j`, data seeds 660700 and 669400 to 669409, trainer seed 0) have mean 1.03816 and SD 0.00087.
- W&B stores no git commit for these runs (`commit` is empty, no `wandb-metadata.json`; the program is the Iris callable runner). The launcher `experiments/domain_phase_mix/launch_delphi_baseline_mixtures.py` is not on `main`. It is on branch `calvin/swarm-olmo3-regmix-test`, first committed in `e68866d43` (June 25, 14:41 PT), 39 hours after the runs started (June 24, 06:42 UTC). `lib/` is identical between `e68866d43` and the branch state at launch (`c8b623ef4`, which merges `main` at `468e4695`).
- Installed versions in the run: jax and jaxlib 0.10.0, optax 0.2.6, equinox 0.13.2, marin-levanter 0.2.0, Python 3.12.13.
- Data. The mixture has 39 top-level domains: 26 Dolma 3 Common Crawl domains (13 topics, low and high quality), `dolma3_stack_edu`, `dolma3_arxiv`, `dolma3_finemath_3plus`, `dolma3_wikipedia` and 9 Dolmino domains. Weights are proportional to token counts (largest: `dolmino_common_crawl_hq` 18.9%, `dolma3_cc/finance_and_business_high` 7.8%, `dolmino_synth_qa` 7.5%). At 2e19: Common Crawl 3,343M tokens, Dolmino 1,700M, Stack-Edu 100M, FineMath 25M, arXiv 21M, Wikipedia 3M. At 3e18: 1,015M, 516M, 30M, 8M, 6M, 1M.
- Marin's caches are private (`gs://marin-us-east5/tokenized/...`). The sources are public: Hugging Face `allenai/dolma3_pool` (18.9 TB, `jsonl.zst` shards of about 70 MB and about 35M tokens, not parquet) and `allenai/dolma3_dolmino_pool` (4.6 TB), plus `allenai/dolma` (arXiv, Wikipedia), `HuggingFaceTB/finemath` and `HuggingFaceTB/stack-edu` (identifiers only; text needs hydration from Software Heritage).
- Marin's data order cannot be rebuilt from a subset. With `simulated_epoch_subset_seed` empty, Levanter shuffles each full cache with a Feistel permutation keyed by the data seed and then keeps the first `experiment_budget / target_budget` part (0.082% at 2e19; `target_budget` is 6,325,183,647,689). A run therefore draws 4,096-token windows from all 8.8T tokens of the pool. An exact copy needs every cache (about 35 TB of token ids) in Marin's document order.
- H100 speed for this code path (`train_lm` with the Qwen3 model) is not measured in public. Marin's public H100 runs log MFU from 8% to 84% by code path: 8% to 17% for MoE runs, 13% to 24% for canary and `pblk` runs, 55% to 84% for tuned dense Grug runs (`fasttrack-dense-d1280`, 126k tokens per second per H100 on a smaller model). The H100 peak in Marin's counter is 989 TFLOP/s, so one H100-hour gives 3.56e18 FLOPs times MFU.

### Marin alignment

| Item | Marin | Ours |
|---|---|---|
| Runs | Calvin's baseline ladder, issue [#6607](https://github.com/marin-community/marin/issues/6607): `proportional` and `unimax8` at 3e18, 2e19, 3e20, 1e21. Reference rows in `Calvin-Xu/mariner-data` `ladder/ladder.csv` (revision `836a894`) | One 3e18 run and 4 runs at 2e19 of `proportional` |
| Code | Branch `calvin/swarm-olmo3-regmix-test`, launcher `launch_delphi_baseline_mixtures.py`, Levanter `train_lm` through Iris; nearest commit `e68866d43` | Levanter `train_lm` at `e68866d43`, called directly with the config taken from each run's public W&B `config.yaml` |
| Model | Qwen3-style: 3e18 hidden 896, 10 layers; 2e19 hidden 1280, 13 layers; SiLU, untied embeddings, `max_seq_len` 4096, gradient checkpointing, scan layers | Same fields |
| Optimizer | AdamH (`adamh_scaling_v6`): 2e19 `learning_rate` 0.0071557, `adam_lr` 0.00064379, beta 0.9 and 0.9998, epsilon 1.885e-8, weight decay 0.1, clip 0.1; warmup 10%, constant to 80%, linear decay to 0. 3e18: 0.01, 0.0011683, epsilon 1.039e-8 | Same values |
| Batch, length, precision | Batch 128, sequence 4,096, parameters f32, compute bf16; 3,007 steps (3e18), 9,902 steps (2e19) | Same; microbatches on the GPU sum to batch 128 |
| Tokenizer | `marin-community/marin-tokenizer`; stored caches report `append_bos` false and `max_length` 131072; `enforce_eos` true | Same tokenizer; the two cache settings set to the stored values |
| Mixture | 39 domains, weights proportional to tokens, two equal phases, `mixture_block_size` 2048, Feistel shuffle, restart strategy, hierarchical Dolmino domains | Same weights and settings |
| Data | Private caches of the full pool; a 0.082% (2e19) or 0.025% (3e18) window sample chosen by the data seed | Shards from Hugging Face, chosen per partition with a fixed seed in proportion to tokens, tokenized with Marin's `marin.processing.tokenize`; each cache holds 1.25 times the need and `target_budget` is 1.25 times `experiment_budget` |
| Seeds | 2e19: one run, trainer seed 0, data seed 660700. 3e18 repeats: trainer seeds 0 to 2 with the data seed fixed, and 10 data seeds for `proportional` | 2e19: trainer seeds 0 to 3 with data seeds 660700 to 660703 and four disjoint shard sets |
| Evals | In training, every 1,000 steps and at the end: Paloma (16 sets) and Uncheatable Eval (7 sets), full sets. Reported: `eval/uncheatable_eval/bpb` and per-set `bpb`. OBE Easy (51 tasks) from a separate OLMoBaseEval job | Uncheatable Eval in training with the same keys. Paloma only if the gated data is on the pod. OBE Easy after training with the Part 9 scorer |
| Hardware | TPU v5p-8 (3e18) and v5p-16 (2e19), Splash attention, MFU 45% | RunPod H100 80 GB, JAX CUDA build, Transformer Engine attention or the JAX fallback |
| the suggested first step | 3 to 4 seeds of one fixed mixture at 1e19 or 3e19 | 4 seeds at 2e19, or 3 by rule 22.9 |

Deviations: need Deepak's approval. He approved on 2026-12-09 only: RunPod H100 in place of Marin's TPUs, a reproduction check, then 4 seeds of one mixture at 2e19, cap $300. Not yet approved: (1) The data is a shard sample tokenized by us, not Marin's caches, so the reproduction check measures data sample, data order, tokenization and hardware together. (2) The launch path is `train_lm` with a config rebuilt from W&B, because Calvin's launcher reads a scaling-fit file from private storage. (3) The code is `e68866d43`; the true run-time tree is not recorded. (4) `dolma3_stack_edu` (1.9% of tokens) needs Software Heritage hydration with Marin's `hydrate_stack_edu`; if that fails in stage 0, the part stops and asks. (5) Uncheatable Eval uses the dumps that Marin's download step selects today (the latest per set); Marin's dump dates are not public. Gate E tests this. (6) OBE Easy comes from our scorer. (7) Both seeds change in each 2e19 run, so trainer-seed and data-seed parts cannot be split; Marin's 3e18 repeats change one at a time. (8) Logs stay local; nothing goes to Marin's W&B. (9) The seed count may fall to 3 by rule 22.9. (10) Cost: at the central speed estimate the full plan is about $390, above the approved $300. After his yes, replace this line with `Deviations approved by Deepak on YYYY-MM-DD` and the list.

Sources checked: W&B `marin-community/marin` (`pinlinxu` ladder runs: config, summary, `requirements.txt`, `output.log`; all 17 runs tagged `FLOPs=2.0e+19` have `trainer_seed=0`; no `pinlinxu` run after November 21; no seed-named run at 1e19 to 3e19 after November 25 except Michael Ryan's isoflop sweep, which has no repeats) and `marin-community/marin_moe` (226 `belay-*-seed*` configs since November 1, none with two seeds; `h100-mix25-dup-seed1-d768`; H100 MFU values); Hugging Face `Calvin-Xu/mariner-data`, `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b` (`baseline_proportional`, `proportional_repeat_00` to `_09`), `allenai/dolma3_pool`, `allenai/dolma3_dolmino_pool`; GitHub marin #6607 and its comments, #6602, #6608, #11953, PR #10555, title searches for seed, seeds, noise, variance, replicate and data mixing since October 1 (no issue or PR plans this step), branches `calvin/swarm-olmo3-regmix-test` at `17d907ef` and `calvin/mariner-release`.

### Steps and gates

- 22.1 Order of work: Deepak's yes on the deviations and on the cost; this part committed; the analysis script committed with a dry run on Calvin's 3e18 values; an independent review; then stage 0. A person must be available for stages 0 to R. These stages are not run while Deepak is away.
- 22.2 Stage 0, port and smoke, one H100 pod. Install the monorepo at `e68866d43` with the `gpu` extra (`jax[cuda13]==0.10.0`; the host driver must support CUDA 13). Download the 3e18 shard set (330 shards, about 23 GB) and the Uncheatable Eval dumps. Tokenize with Marin's pipeline on Fray's local backend. Run 50 training steps of the 3e18 config and one eval. Pass: finite loss, eval keys present, measured tokens per second recorded. Two failed attempts stop the part.
- 22.3 Gate E, eval pipeline, no training. Load the public checkpoint `baseline_proportional` from `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b` and run Levanter's eval on our Uncheatable caches. First confirm on CPU which `mariner-data` row this checkpoint is. Pass: `eval/uncheatable_eval/bpb` within 0.001 of the row's `bpb__uncheatable`, and each of the 7 sets within 0.003. A fail stops the part: the eval data or tokenization differs from Marin's, and the fix needs Marin's dump list.
- 22.4 Gate R, reproduction. Train `proportional` at 3e18 once: 3,007 steps, trainer seed 0, data seed 660700, shard set S0. Statistic: d = our final `eval/uncheatable_eval/bpb` minus 1.03816, the mean of Calvin's 11 proportional runs at 3e18.
- 22.5 Pass rule. Under a faithful port, d has SD about 0.0016: full-seed SD sqrt(0.0013^2 + 0.0009^2) from Part 17, plus 0.0003 for the reference mean. |d| at most 0.002: match. |d| from 0.002 to 0.004: pass, and the bias is reported with every later number. |d| above 0.004 (2.5 SD, 0.4% of the level, about one quarter of the median mixture gap): fail and stop. Also required: every one of the 7 sets within 0.010 of Calvin's 11-run mean for that set, and the eval values at steps 1,000 and 2,000 inside Calvin's 11-run range widened by 0.010 on each side.
- 22.6 What the gate can and cannot show. A faithful port fails by chance about 1 time in 100. A bias of 0.004 passes half the time; a bias of 0.006 fails 9 times in 10. A constant bias does not change an SD, so a weak pass still supports the SD at 2e19. The gate does not show that our seed SD equals Marin's: shard sampling can add spread that Marin's window sampling does not have.
- 22.7 No rescue. After a fail of E or R, no setting is changed and no second reproduction is run. One rerun is allowed for a pod or storage failure with the runner unchanged.
- 22.8 Speed. r = FLOPs per H100-hour measured over steps 500 to 3,007 of gate R (Levanter's counter). Projected cost of n seeds at 2e19: n times 2e19 / r times $4.39, plus $11 for data.
- 22.9 Seed count. With S = spend so far: launch 4 seeds if S plus the projection for 4 is at most $285. Else launch 3 if S plus the projection for 3 is at most $285. Else stop and report r. With S near $24, 4 seeds need r of at least 1.40e18 (MFU 39%) and 3 seeds need 1.05e18 (MFU 30%). At the central estimate (MFU 28%) the rule gives 2 seeds. No other rung or model size runs without a new approval, because Calvin's ladder has no rung between 3e18 and 2e19.
- 22.10 Stage S, seeds. `proportional` at 2e19, 9,902 steps, config from `proportional_2e19-c5dbac`. Seed i in 0 to 3: trainer seed i, data seed 660700 + i, shard set A to D (disjoint, 5.19B tokens needed each; with the 1.25 margin 26B tokens in all, about 70 GB of shards). One H100 per seed, pods in parallel, checkpoint every 10 minutes to the pod volume, resume on restart.
- 22.11 Monitoring and stops per pod: loss finite (`crash_on_nan`), GPU use above 80% after step 50, tokens per second within 15% of gate R's rate scaled to the model, eval at each 1,000 steps present. A seed that fails is rerun once. Each pod has a hard stop at 1.25 times its projected time. No pod starts unless spend so far plus every running pod at its hard stop is at most $300. Pods are removed when `FINISHED` appears and files are pulled, and checked gone.
- 22.12 Primary result: SD of the final `eval/uncheatable_eval/bpb` over the seeds, with the chi-square 95% interval (n = 4: 0.57 to 3.73 times the SD; n = 3: 0.52 to 6.28). Also: the 7 per-set SDs, the macro BPB, the mean against Calvin's 0.9022358, the SD at each 1,000-step eval, and the OBE Easy SD from the Part 9 scorer. Seeds per arm for gaps of 0.001, 0.002 and 0.005 BPB by the Part 17 formula.
- 22.13 Integrity: each run logs 9,902 steps and 5,191,499,776 tokens; final learning rate near 0; realized mixture shares within 0.2% of the weights; configs diffed against the W&B config with only paths, seeds, tracker and device fields different. No run is compared with another before all are complete.

### Cells and cost

Speed basis: one H100-hour gives 3.56e18 FLOPs times MFU. Central assumption MFU 28% (1.0e18 FLOPs per H100-hour), range 20% to 45%. This is an assumption until stage 0 measures it.

| Stage | Cells | H100-hours | Cost at $4.39/h | Hard stop |
|---|---|---|---|---|
| 0: install, 23 GB download, tokenize 1.6B tokens, 50 steps | 1 smoke | 2 | $9 | 3 h, $13 |
| E: eval of one public checkpoint | 1 | 0.4 | $2 | 1 h, $4 |
| R: `proportional` 3e18, 3,007 steps | 1 | 3.0 (1.9 to 4.2) | $13 ($8 to $19) | 5.5 h, $24 |
| Data for seeds: 70 GB download, tokenize 26B tokens (assumed 3M tokens per second on 32 vCPU, not measured) | 4 shard sets | 2.5 | $11 | 3.5 h, $15 |
| S: `proportional` 2e19, 9,902 steps | 4 seeds | 80 (50 to 112) | $352 ($219 to $493) | rule 22.9 |

- Total at MFU 28%: about $387 with 4 seeds, $299 with 3 seeds, $211 with 2. At 20%: $534, $410, $287. At 45%: $249 with 4. The approved $300 holds 4 seeds only at MFU of about 39% or more.
- Wall time with one H100 per seed in parallel: stages 0, E and R about 6 to 8 hours in sequence, data 2.5 hours, seeds 20 hours at MFU 28% (12.5 to 28). About 28 to 38 hours in all. This is not an overnight run. Two H100s per seed halves the seed time at the same cost if multi-GPU scaling holds, and needs 8 H100s at once.
- Reproduction stages 0 to R: about $24 to $30, cap $40. This is above the $20 named in the approval.
- At the community H100 price of $2.69 per hour (read November 18) the 4-seed plan is about $240 at MFU 28%.
- New code needed: `pod/p22/` (shard choice, download, tokenize, config build from W&B YAML, runner) and `analyze_p22.py`. Disk: about 105 GB of token ids for the seeds plus 70 GB of shards.

### Forecast, written before data

Judgments, not rules. Stage 0 works within two attempts with a person present: 0.6; with no person: 0.25. Gate E passes given stage 0: 0.6 (the dump dates and the BOS setting are the main risks). Gate R passes given E: 0.75. Measured MFU at least 38%: 0.15; at least 28%: 0.45. All of it, 4 seeds at 2e19 inside $300 in one night with no person: about 0.02. Gate R passed inside $40 with a person present: about 0.3. If the seeds run: SD between 0.0008 and 0.0025, chance 0.7.

### What result would change what Marin does

- SD near 0.001 at 2e19: of the five adjacent gaps between Calvin's six mixtures at 2e19 (0.0006, 0.0065, 0.010, 0.013, 0.018), four are 6 SDs or more and one run each separates them; a gap of 0.002 needs about 4 seeds per arm (known-SD formula). This agrees with the Delphi pairs and gives Marin a first direct number on the mixing recipe.
- SD of 0.003 or more: single-run ladder comparisons at 2e19 are not safe for gaps under 0.01, and the concern about cost holds more strongly.
- With 4 or 3 seeds the interval spans a factor of 7 or 12, so the result sizes the SD and does not rank small effects.
- Marin can get the same number at lower cost: the launcher already takes trainer seeds (`unimax8_3e18_t1`), and 4 seeds at 2e19 are about 4 runs of 3.6 hours on v5p-16 with the real caches.

### State with any result

- Our data is a shard sample of the public pool, not Marin's caches. Hardware, attention kernel and launch path differ. A pass of gate R bounds the bias at one size; it does not prove equal seed noise.
- One mixture, one rung, 3 or 4 seeds, both seeds changed together.
- OBE Easy values are from our scorer.
- Not tested: other mixtures, 1e19 or 3e19, batch-order effects alone, downstream accuracy.

**Status (December 9).** Draft only. Nothing in this part runs before Deepak approves the deviations and the cost, the part is committed, and the review is done.

**Status (December 9).** Held. The feasibility scout found 10 deviations that need Deepak's approval, a likely cost above $300 for 4 seeds (about $387 at an assumed 28% MFU, range $249 to $534), and a wall time of 28 to 38 hours. Nothing launched.


**Decisions (December 9, Deepak in chat).** 20B approved with its four listed deviations. Part 21 (D) dropped: nothing in it runs. Part 22 stays held.

## Part 23: port gate on Calvin's 3e18 seed grid, fixed per review item M2 (GPU, cap $40)

Written December 9, 2026, before any pod. No pod was started. This is the Part 22 port gates, redesigned after the independent review (M2): Gate R compares against the mean of the 8 arm-C runs, not one logged value, and each later stage is mapped to the gate that covers it. Stage 0 of Part 22 is folded into the two pods below. Deepak approved stage 1 on December 9 with 4 plus 7 deviations; the new deviations N1 to N13 below need his yes.

**Question.** Does our port (Marin's Levanter on RunPod H100, our tokenization of the public pool) reproduce (E) Marin's Uncheatable BPB of a public checkpoint, and (R) the result of one cell of Calvin's 3e18 seed grid within seed noise?

### Known before data ($0, read December 9)

- Gate E checkpoint. `runs.csv` in `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b@978e52e5` maps `baseline_proportional` to observation id `fit_000_baseline_proportional-90c474`, which is the W&B run id (`pinlinxu`, July 15, data seed 7141000, trainer seed 0, step 3006, jax 0.10.1, Uncheatable caches `uncheatable_eval/<set>-llama3/2026.06.28`, no `bpb_schema_version` key, so schema v1). Logged: `eval/uncheatable_eval/bpb` 1.0379076, `macro_bpb` 1.0365562; sets ao3 1.23096, arxiv_cs 1.00224, arxiv_physics 1.09403, bbc 1.04231, cpp 0.90688, python 0.87865, wikipedia 1.10084. Its mixture `mix_f7604acc697e70dd` has the ladder `proportional` weights (largest difference 1e-16). The file is f32, 1,433,239,408 bytes.
- `proportional_repeat_00` in the same repository is W&B `proportional_noise_3e18_a_3e18-2ed485` (July 3, data seed 669400, jax 0.10.0, the June hashed Uncheatable caches, v1): bpb 1.0374037, macro 1.0360082.
- Arm C of Calvin's grid (`delphi_3e18_seed_replicates_20261023`): 8 runs `sdrep_c_d1023000{0..3}_t{0,1}`, October 24, jax 0.11.1, `eval/bpb_schema_version` 2 (total bits over total bytes, commit `1a9835365`, September 15). Final `eval/uncheatable_eval/macro_bpb`: mean 0.9987272, SD 0.0009991, range 0.996786 to 1.000215. Variance parts (balanced 4 by 2): data seed 8.38e-7, trainer seed 2.74e-7 (1 df), residual 1.23e-7. The cell we retrain, `sdrep_c_d10230000_t0-4650eb`, logged 0.9990420.
- Ladder 3e18 `proportional`: 11 runs (`proportional_3e18-ebc4aa`, `proportional_noise_3e18_a` to `_j`), `bpb` mean 1.0381635, SD 0.000868, all trainer seed 0, v1.
- Config diff, arm C against ladder 3e18 (W&B configs, pinned in `pod/p23/cfg_C.json` and `cfg_P.json`): the same model, optimizer values, batch, steps, schedule, training caches and hierarchical domains. They differ in mixture weights, phase switch (step 2400 against 1488), eval interval (600 against 1000), eval cache paths, code (October tree `71147d1e9` against June tree `e68866d43`) and BPB schema (v2 against v1). The 2e19 ladder rung (the suggested first step) also differs in model size (hidden 1280, 13 layers, 9,902 steps).
- Levanter (both trees) shuffles each full cache with a Feistel permutation keyed by the data seed, then keeps the first `experiment_budget / target_budget` part (0.0249%; `simulated_epoch_subset_seed` empty). The part is the same share for every domain in both configs, so one set of our caches serves arm C and the ladder: 140 caches from 364 source partitions, 1.83B tokens with a 1.05 margin (`pod/p23/partitions.json`).
- Tokenization in Marin's code (`BatchTokenizer`, both trees): BOS id, then BPE of the text plus a space plus the EOS token, full document. CPU check: "Hello world." gives `[128000, 9906, 1917, 13, 220, 128001]`.
- Uncheatable source: the upstream `Jellyfish042/uncheatable_eval` no longer serves data. The fork `ziqing-huang/uncheatable_eval@185c4638` has one dump per set (`*_20250901to20250914.json`), 973 to 1,081 documents and 0.58M to 1.09M tokens per set, 6.33M in all. The git blob hashes are pinned and checked on the pod.
- CPU checks done December 9: the rebuilt configs decode in both trees, and a round trip shows only the fields in N8 and N12 changed. A CPU smoke run of `eval_lm` on `baseline_proportional` with our caches (one batch of 2 sequences) ran end to end and wrote all 9 keys. The readers for every source kind (Dolma 3 CC, Stack-Edu with Software Heritage, FineMath, arXiv, Wikipedia, Dolmino CC, olmOCR, STEM crawl, synthetic) returned documents. No timing was measured.

### Marin alignment

| Item | Marin | Ours |
|---|---|---|
| Gate E | Checkpoint `baseline_proportional` (W&B `fit_000_baseline_proportional-90c474`) in [`Calvin-Xu/mariner-swarm-qwen3-360m-1p6b@978e52e5`](https://huggingface.co/Calvin-Xu/mariner-swarm-qwen3-360m-1p6b), Uncheatable values logged at step 3006 | The same file, scored with Levanter `eval_lm` at `e68866d43`; also `proportional_repeat_00` (W&B `2ed485`) |
| Gate R | Arm C of the 3e18 seed grid, [#6611](https://github.com/marin-community/marin/issues/6611): 4 data seeds by 2 trainer seeds, W&B group `delphi_3e18_seed_replicates_20261023` | Cell data seed 10230000, trainer seed 0, compared with the 8-run mean |
| Code | Levanter `train_lm` through Iris, October tree (jax 0.11.1); ladder and swarm runs on the June and July trees (jax 0.10.0 and 0.10.1) | [`71147d1e9`](https://github.com/marin-community/marin/commit/71147d1e9) for R, [`e68866d43`](https://github.com/marin-community/marin/commit/e68866d43) for E, `--extra gpu` |
| Model and optimizer | Qwen3-style, hidden 896, 10 layers, 7 heads, untied; AdamH lr 0.01, adam_lr 0.0011683; batch 128 of 4,096; 3,007 steps; params f32, compute bf16 | The W&B config field for field; attention `jax_flash` |
| Tokenizer | `marin-community/marin-tokenizer`, Marin's `BatchTokenizer` | The same class at the same tree, full document |
| Data | Private caches of the full pool, a 0.0249% window sample by the data seed | Our sample of the public pool, 1.05 times the slice per partition, same weights, Feistel shuffle and slicing code |
| Evals | Paloma and Uncheatable in training every 600 steps (arm C) and at the end; arm C v2, ladder and swarm v1 | Uncheatable only, same keys and schema as each reference |
| Hardware | TPU v5p-8, 32 sequences per chip | 8 H100 at 16 per device (R); 1 H100 (E) |
| Logging | W&B `marin-community/marin` | Local JSON logs, outputs to the private `dbuddha/marin-p9-work` |

Deviations approved by Deepak on 2026-12-10: N1 to N13, Secure Cloud at $4.39 an hour, a $60 cap, and a run with no person present (Amendment 23.A). Approved by Deepak on 2026-12-09, earlier in the day: (A1) RunPod H100 in place of TPU v5p; (A2) Marin's training code; (A3) Calvin's config rebuilt from W&B; (A4) our own tokenization of the public pool. Approved by Deepak on 2026-12-09 for stage 1: (B1) code tree `71147d1e9`; (B2) `train_lm` called directly; (B3) a new document sample at trainer seed 0; (B4) a GPU attention kernel (`jax_flash`); (B5) 8 H100 at 16 sequences per device; (B6) `jax[cuda12]` only if the host driver is below 580; (B7) local logging only, Paloma only if its gated data is on the pod (it is not, so Paloma is skipped). Approved by Deepak on 2026-12-10: (N1) Gate E runs on `e68866d43` (June tree, v1), not `71147d1e9`, because the reference values are v1; Calvin's July tree is not recorded (jax 0.10.1 against our 0.10.0). (N2) Gate E also scores `proportional_repeat_00` (E2), about 3 GPU minutes; it does not gate R-C. (N3) Uncheatable dumps from the fork `ziqing-huang/uncheatable_eval@185c4638`; the dumps behind Marin's `2026.06.28` caches are not public. (N4) Eval caches built by us with Marin's `BatchTokenizer`; Marin's eval caches have no metadata, so BOS and EOS handling is assumed; Gate E tests it. (N5) Gate E on one H100 at eval batch 128 (128 per device), `max_eval_length` 4,096; if it runs out of memory, one infra rerun at 64, which changes the v1 batch partition and is reported. (N6) `eval_lm` loads the f32 file in the bf16 compute dtype; training eval casts f32 weights to bf16, so the result should be the same. (N7) Sample method: per partition, shards in a seeded random order, each read from its start until 1.05 times the slice (whole documents), sized from Marin's `DOLMA3_AVAILABLE_TOKEN_COUNTS` and `DOLMINO_AVAILABLE_TOKEN_COUNTS`, not the real cache lengths. Marin's slice is a uniform window sample of the full cache. (N8) `target_budget` set to 1.05 times `experiment_budget` and each hierarchical `token_counts` set to our child counts, so the slice length equals Calvin's. (N9) Source pins: `allenai/dolma3_pool@3a611089` (head on December 1; Marin reads `main` unpinned; later commits touch only olmOCR files), `allenai/dolma3_dolmino_pool@091589c5` (Marin's pin), `HuggingFaceTB/stack-edu@eeec5caa`, `HuggingFaceTB/finemath@e92b25a6`, `allenai/dolma@7f481405` (v1.7 URL list). Stack-Edu text from Software Heritage S3 by our code, with the same fetch and decode as Marin's `hydrate_stack_edu` and no filter. (N10) `synth_qa/wiki_to_rcqa` is in two caches (`dolma3_stack_edu` and `dolmino_synth_qa`); we sample it twice with different seeds. (N11) Training caches move from the Gate E pod to the Gate R pod through the private dataset `dbuddha/marin-p9-work` (`outputs/p23/caches`, public data only). (N12) Local checkpoint paths, no HF export, profiler upload, jaxpr or HLO logs; run id prefixed `p23-`. (N13) Coverage of the suggested first step: see 23.6; running it on `71147d1e9` with the ladder config is a further deviation and is not part of this approval. After his yes, replace this line with `Deviations approved by Deepak on YYYY-MM-DD` and the list.

Sources checked: W&B `marin-community/marin` (configs, summaries and eval histories of the 8 arm-C runs, the 11 ladder `proportional` 3e18 runs, `proportional_2e19-c5dbac` and `fit_000_baseline_proportional-90c474`, read anonymously on December 9 and pinned in `pod/p23/ref_p23.json` by `refs_p23.py`); Hugging Face `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b@978e52e5` (`runs.csv`, the `baseline_proportional` and `proportional_repeat_00` folders), `allenai/dolma3_pool`, `allenai/dolma3_dolmino_pool`, `HuggingFaceTB/stack-edu`, `HuggingFaceTB/finemath`, `allenai/dolma` (commit lists and file trees); GitHub `marin-community/marin` at `71147d1e9` and `e68866d43` (Levanter data, tokenizer, cache and eval code; `experiments/domain_phase_mix/dolma3_dolmino_top_level_domains.py`, `experiments/pretraining_datasets/dolma3_pool.py` and `dolma3_dolmino_pool.py`, `lib/marin/src/marin/transform/stack_edu/hydrate.py`, `lib/marin/src/marin/datakit/download/uncheatable_eval.py`), `ziqing-huang/uncheatable_eval` commits and `data/` listing.

### Steps and gates

- 23.1 Order: Deepak's yes on N1 to N13; this part committed; Deepak present for both pods (the launcher refuses unless `P23_PERSON_PRESENT=deepak`, the deviation line above is approved and `protocol.md` is committed); pod E; pod R only if E1 passed. The launch hook checks only the last part of this file (Part 24), so `launch_p23.py` makes its own checks.
- 23.2 Pod E, one H100, tree `e68866d43`. Build the Uncheatable caches for both cache path families, score E1 and E2, score with `score_p23.py`. If E1 passes, the same pod builds the training caches (`p23_prep.py train`) and uploads them.
- 23.3 Gate E1 (gates the part). Statistic: our final keys minus the W&B values of `fit_000_baseline_proportional-90c474`. Pass: `bpb` and `macro_bpb` each within 0.001, and each of the 7 sets within 0.003. Fail: the part stops; eval data or tokenization differs from Marin's. A run on the fallback eval batch 64 can pass only with the same bands.
- 23.4 Gate E2 (reported; gates only work on the June tree). The same bands against `proportional_noise_3e18_a_3e18-2ed485`. It tests the June hashed cache family that the ladder runs, and the suggested first step, use.
- 23.5 Gate R-C. Pod of 8 H100, tree `71147d1e9`, config `sdrep_c_d10230000_t0-4650eb` (data seed 10230000, trainer seed 0, 3,007 steps), our caches. Statistic: d = our final `eval/uncheatable_eval/macro_bpb` minus 0.9987272, the arm-C 8-run mean (v2 against v2). Bands: |d| at most 0.0010: match. |d| from 0.0010 to 0.0021: pass, and the bias is carried with every later number. |d| above 0.0021: fail and stop. Also required (secondary): each of the 7 sets within 0.010 of the arm-C mean for that set, and the evals at steps 600, 1,200, 1,800, 2,400 and 3,000 inside the arm-C range widened by 0.010. If the eval history is missing from our log, the step check is reported as not available; it does not fail the gate.
- 23.6 Pass probabilities. Under a faithful port, our run is a new draw: Var(d) = one-run variance (1.235e-6) plus the variance of the 8-run mean (data/4 + trainer/2 + residual/8 = 3.62e-7), so SD 0.00126. If our trainer-seed-0 init equals Calvin's (same init key), the trainer part is shared: SD 0.00115. The naive SD (0.0009991 times sqrt(1 + 1/8)) is 0.00106. Normal model, pass if |d| at most 0.0021:

| True bias (BPB) | 0 | 0.001 | 0.002 | 0.003 | 0.004 |
|---|---|---|---|---|---|
| Pass, SD 0.00126 (not shared) | 0.904 | 0.802 | 0.531 | 0.237 | 0.066 |
| Pass, SD 0.00115 (init shared) | 0.932 | 0.827 | 0.534 | 0.217 | 0.049 |
| Pass, SD 0.00106 (naive) | 0.952 | 0.849 | 0.538 | 0.198 | 0.037 |

  One run meets both targets (faithful at least 0.90, bias 0.003 at most 0.30). If the true SD is 1.5 times the estimate (the SD of 8 runs is uncertain), a faithful port passes 0.73 of the time. Probability of the match band under a faithful port: 0.57. The secondary checks add less than 1% false fails.
- 23.7 What Gate R-C covers. It covers arm C's config on the October tree with v2 BPB: stage 2a style extensions of the 3e18 grid. It does not cover the suggested first step as Part 22 planned it (ladder `proportional` at 2e19 on the June tree, v1, June eval caches, hidden 1280 and 13 layers). The training caches are shared, so the data sample is covered for both. Options for the suggested first step, for Deepak: (a) run it on `71147d1e9` with the ladder 2e19 config (no extra gate; the 2e19 result is then v2 and is compared with its own 4 seeds, not with Calvin's v1 0.9022358); (b) add Gate R-P: retrain `proportional_3e18-ebc4aa` (data seed 660700, trainer seed 0) on `e68866d43` with the same caches, d against the 11-run mean 1.0381635, the same bands. R-P costs about the same as R-C (about $18) and with E2 covers the June tree, v1 and the June eval caches. Its error rates depend on the trainer seed: all 11 references use trainer seed 0, so if our init equals Calvin's (SD 0.00097) a faithful port passes 0.97 and a 0.003 bias 0.18; if not (SD 0.00208) 0.69 and 0.33, and no number of extra runs fixes that, because the reference mean carries one trainer-seed offset. E, R-C and R-P together are about $39 expected but $62 at the hard stops, so they do not fit the $40 cap. No gate trains the 2e19 model size; its code path differs only in dimensions. Recommendation: (a), because R-C meets the error targets with no assumption about the init.
- 23.8 No rescue. After a fail of E1 or R-C, no setting is changed and no second run is made. One rerun is allowed only for a pod, download or storage failure with the scripts unchanged; `launch_p23.py` refuses a third launch of a mode and needs `--infra-rerun` for the second.
- 23.9 Integrity: R-C logs 3,007 steps; the run config (`config_used.json`) differs from `cfg_C.json` only in the N8 and N12 fields and the approved B fields; the cache token counts are in `counts.json`.

### Cost and hard stops

RunPod community H100 at $2.69 per GPU-hour (read November 18; the launcher refuses a higher rate). 3e18 FLOPs on 8 H100 (989 TFLOP/s each) take 25 minutes at MFU 25% and 42 minutes at 15%; MFU is not measured.

| Pod | Work | Expected | Hard stop on pod (plus 5 min watchdog) |
|---|---|---|---|
| E, 1 H100 | install, Uncheatable caches, E1 and E2, then the 1.83B-token sample and upload | about 1 h, $2.7 | 1.5 h, $4.3 |
| R, 8 H100 | install, cache download, 3,007 steps, score | 45 to 65 min, $16 to $23 | 1.25 h, $28.7 |

Worst case $33 against the $40 cap. The launcher takes the spend so far and refuses any pod whose hard stop would pass $40, so an infra rerun of R fits only if the first R pod stopped early. Each pod removes itself at the end, and a local watchdog (`pod/p9/watchdog.sh`) terminates it at the hard stop.

### Launch

- Pod E: `P23_PERSON_PRESENT=deepak RUNPOD_API_KEY=... python pod/p23/launch_p23.py E 0`. Outputs: `outputs/p23/E/` in `dbuddha/marin-p9-work` (`E1_score.json`, `E2_score.json`, logs, `counts.json`).
- Pod R: `P23_PERSON_PRESENT=deepak P23_ARM=C RUNPOD_API_KEY=... python pod/p23/launch_p23.py R <spend so far>`. It checks that E1 passed. Outputs: `outputs/p23/RC/` (`R_score.json`, `eval_results.json`, `config_used.json`, logs).

### Forecast, written before data

Judgments, not rules. Pod E installs and runs inside its hard stop: 0.75. E1 passes given that: 0.6 (dump content and EOS handling are the main risks). The sample builds inside the hard stop: 0.7 (Software Heritage and HF streaming speed are not measured). R-C passes given E1: 0.7. All of it inside $40 in one session: about 0.3.

### State with any result

- One cell, one run. A pass bounds the bias of the port on arm C at 3e18; it does not show equal seed noise, because our document sample differs from Marin's window sample.
- E1 tests eval data and tokenization, not training.
- Not tested: the June tree in training (unless R-P runs), the 2e19 model size, Paloma, downstream accuracy.

**Status (December 9).** Draft. Nothing runs before Deepak approves N1 to N13 and is present.

**Amendment 23.A, December 10, 2026, before any pod.** Deepak, in chat: approved N1 to N13, and approved running Part 23 tonight with no person present. Changes: Secure Cloud at $4.39 per GPU-hour in place of Community at $2.69 (Community had no H100 stock on December 9); cap $60 in place of $40. Worst case with the same hard stops: pod E (5,400 s plus 300 s watchdog, 1 GPU) $6.95, pod R (4,500 s plus 300 s, 8 GPUs) $46.83, total $53.78. 23.1 changes: no person present; the launcher takes `P23_UNATTENDED=deepak-2026-12-10` in place of `P23_PERSON_PRESENT`. Unchanged: the order (E, then R only if E1 passes), 23.8 (no rescue; one infra rerun only for a pod, download or storage failure with scripts unchanged), the forecasts and all gate bands. Pod R starts only when at least 8 GPUs are free under the account limit of 16, because other pods may be running. With no person present, a setup failure that needs a code change ends Part 23 as "not run (setup)", not as a gate fail.


**Amendment 23.B, December 10, 2026, after the setup failure and before any eval value.** The first pod E produced no eval value, so nothing of the gate result has been seen. Deepak, in chat on December 10 ("2ok", to the recommendation "the eval check only, today, unattended"), approved one more Gate E pod with a setup fix. Changes to `run_p23.sh`: after `uv sync`, install `nvidia-cudnn-cu12==9.19.0.56` with `--no-deps`. The lockfile's 9.10.2, pulled in by torch 2.10.0, was loaded where jax 0.10.0 needs 9.12 or later; 9.19.0.56 is the version of the lockfile's own `nvidia-cudnn-cu13`. The setup check now also compiles a small convolution on the GPU twice, once with only jax and once with `torch` and `levanter` imported first, and fails on any XLA "Loaded runtime CuDNN library" line. `launch_p23.py` requires `P23_AMEND=23.B`, counts only launches made under 23.B for the one-launch rule, and refuses mode R unless `P23_R_APPROVED` is set after a new yes from Deepak. New deviation N14: `nvidia-cudnn-cu12` 9.19.0.56 in place of the 9.10.2.21 that the lockfile resolves for `--package marin-levanter --extra gpu`. The lockfile pins 9.19.0.56 for `marin-core[gpu]`. Both cuDNN wheels write the same 8 files under `nvidia/cudnn/lib/`, so the one unpacked last is loaded; on the first pod that was 9.10.2. The cache build is off (`P23_PREP=0`): this pod runs E1 and E2 only. Cost: pod E worst case $6.95 (5,700 s at $4.39), Part 23 total at most $7.83, or $14.78 with the one allowed infra rerun, against the $60 cap. Unchanged: the E1 and E2 bands, the forecasts, and 23.8 for this pod (no rescue after a fail; one infra rerun for a pod, download or storage failure). Gate R needs Deepak's yes after E1. If the pod again gives no eval value (setup check or eval crash), Part 23 ends "not run (setup)" and no further fix is tried without Deepak.

**Amendment 23.C, December 10, 2026, after the E1 fail of the 23.B pod (a rescue).** Deepak, in chat on December 10 ("1 (b)"), approved one E1 rerun with the checkpoint's RoPE keys fixed, after seeing the E1 fail and the post hoc diagnosis in `results.md` Part 23. 23.8 forbids a rescue; this run is an exception to 23.8 approved by Deepak, and it is reported as a rescue. The registered label of Part 23 stays E1 fail; a pass here is labelled E1 pass after rescue (post hoc). Change to `p23_run.py`: after the checkpoint download, if `config.json` has `rope_parameters` and no `rope_theta`, write `rope_theta` and `rope_scaling` from `rope_parameters` into the local copy, and log the values used. The E2 checkpoint has the old keys, so nothing changes for it; E2 runs again as a control. On CPU with transformers 4.57.5, the fixed E1 config reads the same RoPE values as the E2 config (`rope_theta` 500,000, llama3 scaling). New deviation N15: the local checkpoint config is edited before load. `launch_p23.py` takes `P23_AMEND=23.C` with a hard stop of 1,800 s: worst case $2.56, Part 23 total at most $3.94, or $6.50 with the one infra rerun that 23.8 allows. Outputs go to `outputs/p23/E-23C/`; the 23.B outputs stay at `outputs/p23/E/`. Unchanged: the E1 and E2 bands, the cache build off, mode R refused without a new yes. Forecast, before the run: E1 passes, 0.85 (E2 matched within 0.00014, and Calvin's two reference values differ by 0.0006 BPB); E2 gives the 23.B values within 1e-4, 0.9 (a kernel autotune can pick other block sizes). If E1 fails again, Part 23 ends as a fail, with no further rescue.

**Amendment 23.D, December 10, 2026, after the E1 pass after rescue and before any training value.** Deepak, in chat on December 10 ("i recommend yes too do as you recommend"), approved Gate R-C as recommended: a cache-build pod, then the R-C pod, unattended, inside the $60 cap. Changes. (1) Cache-build pod: mode E under `P23_AMEND=23.D`, tag `E-23D`, `P23_PREP=1`, one H100, hard stop 7,200 s (23.2 had 5,400 s, which included the cache build). It runs E1 and E2 again with the 23.C RoPE fix, and builds and uploads the training caches only if its own E1 passes (the 23.2 code path, unchanged). Its E1 and E2 values are reported as a third and second repeat; they do not change the Part 23 label. (2) `run_p23.sh` caps the sampling processes at 32 (`nproc` in a container can report the host's CPUs); each partition's sample depends only on its own seed, so the process count does not change the sample. (3) `launch_p23.py` takes `23.D`, refuses mode R unless `P23_AMEND=23.D` and `P23_R_APPROVED=deepak-2026-12-10`, and before an R pod checks that E1 passed in both `outputs/p23/E-23C/` and `outputs/p23/E-23D/` and that `outputs/p23/caches_counts.json` exists. (4) Pod R-C as in 23.5, unchanged: 8 H100, tree `71147d1e9`, hard stop 4,500 s, bands, secondary checks and 23.8 (no rescue; one infra rerun only for a pod, download or storage failure with scripts unchanged). Cost: Part 23 so far at most $2.52; cache pod worst $9.15 (7,500 s at $4.39); R pod worst $46.83; total worst $58.50 against $60, so an infra rerun fits only if an earlier pod stopped early (the launcher checks). Pod R starts only when 8 GPUs are free under the account limit of 16. No new deviation from Marin's setup. Forecast, before the run: the cache pod builds and uploads the sample inside its hard stop, 0.75 (download speed of Software Heritage and the HF pools is not measured); the R pod finishes 3,007 steps and the final eval inside its hard stop, 0.65 (about 3.3e18 to 3.6e18 FLOPs with attention, so with about 15 minutes of setup the run needs an MFU of about 12% or more on 8 H100; MFU is not measured); R-C passes given a finished run, 0.7 (23.6). If the R pod stops at its hard stop before the final eval, Part 23 ends "Gate R not run (time)", not a fail.

**Amendment 23.E, December 10, 2026, after the pre-launch review of 23.D and before any pod of 23.D.** The review found no crash bug but four $0 fixes, now in `run_p23.sh`: (1) the cache build retries up to 3 times (each partition's sample is saved and resumed, so a retry gives the same sample); (2) the uploader loop stops before the final upload, which retries up to 3 times, and the R pod copies `ckpt/eval_metrics.jsonl` into the uploaded folder; (3) the setup check needs a `DEV_OK` line, printed only after `jax.devices()` shows the right number of GPUs, so a CPU fallback fails closed; (4) on the October tree, setup reinstalls `nvidia-nccl-cu13==2.31.2` (both NCCL wheels write `nvidia/nccl/lib/libnccl.so.2`, and the jax CUDA 13 plugin needs 2.27.7 or later). New deviation N16: `nvidia-nccl-cu13` reinstalled after `uv sync` on the October tree, so its file is the one loaded. `score_p23.py` now skips a log line that is not valid JSON. Probe, as the review recommended: after `PREP_OK`, the cache pod switches `/opt/marin` to `71147d1e9`, runs the same setup with one GPU, builds the arm-C Uncheatable caches and runs `p23_run.py train C` on one GPU (8 microbatches of 16 per step) for at most 900 s, outside the uploaded folder. Go rule for pod R, written before the probe: `probe_speed.py` on `probe.log` must show at least 20 logged steps from step 5 on, with a median `throughput/tokens_per_second` of at least 70,000 on one GPU. At 70,000 per GPU and 90% scaling on 8 GPUs, 3,007 steps take about 3,130 s, which leaves about 1,370 s of the 4,500 s hard stop for setup, cache download, compile, evals and upload. If the probe setup fails or the rule fails, pod R is not launched and Part 23 ends "Gate R not run (setup)" or "Gate R not run (speed)", with about $47 not spent. The probe does not test NCCL or 8-GPU scaling. It adds about 25 minutes to the cache pod, inside its 7,200 s hard stop; the worst cases are unchanged. The first cache pod (`xcgtzbj4w1tcsy`, launched under 23.D at 19:49:11 UTC) was terminated by us 42 seconds later, during setup and before any output: `build_cfg` sets 128 sequences per device for one GPU, so the probe would have run the whole batch of 128 at once and likely run out of memory. Fix: `p23_run.py train` sets `per_device_parallelism` and `per_device_eval_parallelism` to 16, the values the 8-GPU pod R already had, so the probe runs 8 microbatches of 16 and pod R is unchanged. Launches now take only `P23_AMEND=23.E` (cache pod tag `E-23E`, hard stop 7,200 s), and pod R checks E1 in `outputs/p23/E-23C/` and `outputs/p23/E-23E/`. Part 23 spend so far is at most $2.60.

**Amendment 23.F, December 10, 2026, before any output of the 23.E pod.** The independent review re-review found that the probe would crash before any step: `p23_run.py train` writes `config_used.json` into its output folder without creating it, and the probe's folder `/workspace/p23/probe` did not exist (pod R uses `$O`, which exists). The 23.E cache pod (`4pt8haal0b9lfh`, 19:50:31 to 19:56:14 UTC, in setup) was terminated by us before any output. Fix: `p23_run.py train` creates its output folder. Launches now take only `P23_AMEND=23.F` (cache pod tag `E-23F`, hard stop 7,200 s), and pod R checks E1 in `outputs/p23/E-23C/` and `outputs/p23/E-23F/`. Part 23 spend so far is at most $3.05; worst case with the cache pod and pod R is $59.03 against $60. Nothing else changes. Added before any probe value, from the final re-review (GO for pod R after a passing probe): the setup check also needs `/opt/marin` at the requested tree, so a failed checkout fails closed (pod R only; the running cache pod has the earlier script, so its `probe_setup.log` must show `tree 71147d1e935c` for the probe to count); `launch_p23.py` runs `probe_speed.py` on `outputs/p23/E-23F/logs/probe.log` and refuses pod R unless the go rule holds. The go rule stays at 70,000 tokens per second. Early stop, to save money: pod R uploads `train.log` every 5 minutes; if, from the second upload that shows training steps, the step rate projects step 3,007 plus 300 s for the final eval and upload past the hard stop, we terminate pod R and Part 23 ends "Gate R not run (time)", the same label the hard stop would give.

**Amendment 23.G, December 10, 2026, before any training value.** The 23.F cache pod (`bi82is33r2qt3s`, 19:56:44 to 20:11:09 UTC) passed E1 and E2 again (reported with the other repeats), then the cache build stopped twice on one network error: a Software Heritage S3 request gave "connection reset by peer", and one error in any worker stopped the whole pool, so each retry restarted the 15 Stack-Edu partitions. We terminated the pod during its second build attempt. Fix in `p23_prep.py`: each Software Heritage request is tried up to 4 times with backoff (a blob still failing is dropped and logged, as a non-200 blob already was), and each partition is retried up to 4 times inside its worker, from its own seed, so the sample is the same. Launches now take only `P23_AMEND=23.G` (cache pod tag `E-23G`); pod R checks E1 in `E-23C` and `E-23G` and the probe in `E-23G`. The cache pod hard stop is 7,000 s, so that the worst case stays inside the cap: Part 23 so far at most $4.15, cache pod $8.90, pod R $46.83, total $59.88 against $60. Nothing else changes.

## Part 24: does Llama 160M accuracy or BPB better rank Qwen3 360M accuracy? (GPU, cap $230)

Written December 9, 2026, before any new checkpoint is scored. The design was decided by Deepak on December 9 (Llama 160M decides, Qwen3 360M accuracy is the target, 189 fresh mixtures, about $200), with the design of an independent review (M4). It asks whether corpus perplexity is enough to choose mixtures for downstream accuracy at the next size (question P1).

**Question.** On mixtures whose small-size accuracy has never been scored or seen: does Llama 160M/1.2B downstream accuracy, or Llama 160M/1.2B BPB, better predict which mixture wins on Qwen3 360M/1.6B downstream accuracy? Predictor and target use task halves that share no problems. Llama 160M is an archived swarm; Qwen3 360M is Calvin's main swarm.

### Known before data

Computed December 9 with `p24_analysis.py` on public data and Part 9 outputs (`results/p24_analysis.json`, sections `known_before_data`, `dry_run_seen`, `planning`). A is decision accuracy, averaged over the 3,432 task-half splits of 24.4; intervals as 24.6.

| Predictor at Llama 160M | A on 189 fresh mixtures | A on 49 seen mixtures | Ceiling (fresh) |
|---|---|---|---|
| Uncheatable BPB (primary comparator) | 0.634 (0.597 to 0.669) | 0.660 (0.589 to 0.725) | 0.875 |
| OBE Easy BPB | 0.646 (0.607 to 0.683) | 0.716 (0.640 to 0.780) | 0.870 |
| Same-skill BPB, half A tasks | 0.669 (0.634 to 0.703) | 0.727 (0.663 to 0.782) | 0.862 |
| Same-task BPB, half B tasks (shares problems with the target) | 0.760 (0.735 to 0.783) | 0.798 (0.751 to 0.838) | 0.861 |
| QA BPB, 25 tasks (shares problems) | 0.734 (0.703 to 0.762) | 0.779 (0.725 to 0.827) | 0.868 |
| Accuracy, half A (the open row) | not scored | 0.675 (0.605 to 0.735) | 0.801 (seen) |
| Accuracy, all 20 units (shares problems) | not scored | 0.753 (0.683 to 0.807) | 0.825 (seen) |

- Seen set, not a test: D (24.5) = 0.015 (-0.054 to 0.090), full width 0.144. Against OBE Easy BPB -0.041 (-0.107 to 0.031); against same-skill BPB -0.052 (-0.098 to -0.012).
- Earlier results (review item M4 list). Against the full 20-unit target on Part 16's 218 fresh mixtures: Uncheatable BPB 0.673, OBE Easy BPB 0.696, QA BPB 0.793 (16.10; recomputed here exactly). On the 29 of those with 160M accuracy: the accuracy macro 0.805, OBE Easy BPB 0.781, QA BPB 0.845. Part 9 analysis A (160M to Llama 200M/6B accuracy, 48 mixtures, same tasks on both sides): accuracy 0.714, Uncheatable 0.571, OBE Easy 0.574. `transfer_checks.py` (same step, random task halves): accuracy 0.62, Uncheatable 0.55, difference -0.02 to 0.15. Part 9 analysis B (same size, Qwen3, 238 mixtures): Uncheatable agrees with accuracy on 0.702 of pairs, OBE Easy BPB on 0.733. Part 15 R4: Qwen3 accuracy ranks Llama 200M/6B accuracy at 0.63. The open number is the accuracy row on fresh mixtures with disjoint halves.
- The primary comparator (Uncheatable) was fixed in the script before the dry run was computed. Reason: it is corpus perplexity, which is the question asked, and it is the first Part 9 contrast. The dry run then showed that OBE Easy BPB is the stronger BPB comparator on the seen mixtures. It stays secondary.

### Marin alignment

| Item | Marin | Ours |
|---|---|---|
| Swarms | Calvin's MARINER swarms: code in PR [#2393](https://github.com/marin-community/marin/pull/2393) (open, marked stale December 4), mixture objective in [#6602](https://github.com/marin-community/marin/issues/6602); checkpoints `Calvin-Xu/mariner-swarm-llama-160m-1p2b@718721b6` and `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b@978e52e5`; rows in `Calvin-Xu/mariner-data@836a8947` | The same pinned checkpoints and rows, as in Part 9 |
| Sizes | Llama 160M/1.2B (1.1e18 FLOPs, archived); Qwen3 360M/1.6B (3e18, the main swarm that Calvin's optimizer fits) | Llama 160M decides; Qwen3 360M accuracy is the target |
| BPB objectives | `bpb__uncheatable` and `bpb__obe_easy` (#6602), per-task `bpb__*` in `mariner-data` | The same columns as stored |
| Accuracy harness | `allenai/OLMo-Eval@b0cb464f` (Calvin's pin), the accuracy (`rc`) versions of the OlmoBaseEval Easy tasks that `ladder_accuracy` scores | The same pin and the 16 Part 9 specs (`RC` in `pod/p9/p9_runner.py`): no math or code, 68,830 instances. Llama: the official vLLM path, BF16, one engine per H100 at memory 0.85, `batching.chunk_size=2048` (Amendment 9.7). Qwen3 target: the Part 9 batched scorer, which passed the 9.5 gate |
| Use | Rank mixtures by BPB at swarm size and fit a surrogate; downstream accuracy only on the 6-mixture ladder (`ladder_accuracy`) | Test whether small-size accuracy ranks a larger swarm's accuracy better than small-size BPB does |
| Instance sets (added by Amendment 24.A) | `ladder_accuracy` scores 51 tasks, math and code included; per-task instance counts as in that table | 25 units, no math or code, 20 kept. 22 units have Calvin's instance counts. Three do not (inherited from Part 9): CoQA 2,130 against 7,728, Winogrande 10,000 against 1,267, HellaSwag 10,000 against 10,042 |
| Hardware | TPU (Calvin's evals) | RunPod H100 SXM, community cloud (Part 9 used secure cloud) |

Deviations approved by Deepak on 2026-12-05 (the Part 9 items: harness subset of `ladder_accuracy` with no math or code, the three instance-set differences above, the batched scorer for the Qwen3 target, RunPod H100) and on 2026-12-09 (the design: accuracy at swarm size, Llama 160M deciding, Qwen3 360M accuracy as the target). Approved by Deepak on 2026-12-09 (chat: "1. yes 2. ok"): (1) community cloud; (2) the $250 cap (P24_CAP=250, hard stop 47,000 s). Amendment 24.B (2026-12-09, before any data): Community Cloud had no H100 SXM stock at launch (SUPPLY_CONSTRAINT, no pod created, $0). Deepak said "just use the pods we've always been using", so the run uses Secure Cloud as in Part 9 ($4.39 per hour), inside the approved $250 cap: P24_HARD_SEC=28,900 per pod, worst case $249.9 for 7 pods. Expected about 130 mixtures, so the 0.1 width rule may not be met; mixtures left in the queue can be scored later by more pods only with a new yes on the cap. Amendment 24.C (2026-12-09, before any Part 24 output exists): Deepak raised the Part 24 cap to $400 (chat: "1. yes"). Four more Secure Cloud pods (indices 7 to 10, queues identical to 0 to 6 with their own sentinel tag) join the same claim queue now, with the same P24_HARD_SEC=28,900, so that all 189 mixtures can finish in about the same 8 hours. Worst case for 11 pods: about $392. No analysis rule changes. Amendment 24.D (2026-12-09 19:40 UTC, before any accuracy is read; from the live independent review): (1) the rerun pod of 24.A6 uses index 11 (`queue_p24_l160_11.json`, same items, sentinel tag `_sent11`), launched with P24_CLOUD=SECURE, P24_CAP=400 and P24_HARD_SEC = 4,300 + 1,650 per missing mixture, only if the cap allows; (2) the Hugging Face commit cap (128 per hour) delays uploads with 11 pods, so the stall and sentinel rules are applied only after checking the pod in the RunPod API, and an "Entry Not Found" means a late upload, not a failed pod; no laptop commits to the work repo during the run unless 24.10 needs one. No analysis rule changes. Amendment 24.A replaced the earlier line "Deviations: none beyond Part 9". This part reuses the Part 9 harness, task list, unit filter, checkpoints, official runner (`pod/p9/p9_runner.py` and `run_p9.sh`, byte for byte) and scorer split (Amendments 9.3 to 9.9, approved by Deepak on December 5). Llama 160M accuracy for these mixtures was planned in the Part 9 queue (`queue_main_llama_off.json`) and cut by the clock.

Sources checked: W&B `marin-community/marin` (Calvin's swarm runs `singleavg_run_00146-7ab962`, Llama 160M, and `singleavg_fit_146_run_00146-f6e307`, Qwen3: the summaries log BPB only, no downstream accuracy key); `marin-community/marin_moe` not read in this stage (MoE and RL runs, no swarm run; Part 18 scan, December 9). Hugging Face `Calvin-Xu/mariner-data` (`836a8947`, last change November 10; accuracy only in `ladder_accuracy`, for the 6-mixture ladder), `Calvin-Xu/mariner-swarm-llama-160m-1p2b` and `-qwen3-360m-1p6b` (pins unchanged since November 10), Calvin's model and dataset lists (no new swarm or accuracy repo), and the private `dbuddha/marin-p9-work` (exactly 59 Llama 160M outputs, the same as in `p9_units.json`). GitHub marin issue and PR search for "mariner", "swarm accuracy", "perplexity downstream" and "downstream accuracy mixture" (only #11953 and PR #2393; #6602 closed September 25).

### Design

- 24.1 Roles. S = Llama 160M/1.2B decides. M = Qwen3 360M/1.6B accuracy is the target. A run label names the same mixture in both swarms (Part 14 correction). S sampled runs use trainer seed 0 and data seed equal to the run index; M sampled runs use data seed 7141000 plus the index, so predictor and target share no data seed.
- 24.2 Test set. The 238 sampled mixtures minus the 49 with any Llama 160M accuracy in `results/p9_units.json` (every 160M output in `dbuddha/marin-p9-work` is one of these 49). That leaves 189, in the Part 9 queue order: `default_rng(221).permutation(arange(2, 240))` filtered to the 189 (`FRESH` in `p24_analysis.py`; sha256 of the comma-joined list `5215b8370cc1dcd2dc05244e2025b6ba3ad87acb24f076cf83211719cb0f0213`; listed in `pod/p24/runs.txt`). The first is `run_00181`, the mixture where the Part 9 clock cut stopped. The M target was read in Parts 9, 15 and 16; no 160M accuracy of these 189 exists.
- 24.3 Scores. Units: the 20 `kept_units` of `results/p9_swarm.json` (the Part 9 filter, fixed from the Llama 200M/6B repeats). Accuracy on a set of units is the equal-weight mean of `units[u][0]`. BPB scores are minus the stored BPB, so higher is better on every score.
- 24.4 Task halves. The 20 units form 14 groups: ARC (easy, challenge), MMLU (other, social sciences), basic skills (5 units), and 11 single tasks. Units from one source benchmark stay in one half. This is the Part 15 rule that kept the 17 `mt_mbpp_*` translations apart from MBPP because they translate the same problems; the accuracy suite has no code generation task, so no MBPP task enters here. Every split of the 14 groups into 7 and 7 is used in both directions: 3,432 ordered splits (A, B). No randomness.
- 24.5 Statistic. A(p, t) is the share of mixture pairs that p and t order the same way, ties 0.5 (as `kendall_acc` in `size_transfer.py`). A_bar is A averaged over the 3,432 splits, with p on half A and t = M accuracy on half B. Primary: D = A_bar(S accuracy on half A, M accuracy on half B) minus A_bar(S Uncheatable BPB, M accuracy on half B).
- 24.6 Interval. 2,000 mixture resamples from `default_rng(221)`, pairs of a mixture with itself dropped, the same resamples for every term, the split average inside each resample; percentiles 2.5 and 97.5.
- 24.7 Answer rule. The answer counts if the full width of the 95% interval of D is 0.1 or less. Labels then: "accuracy ranks better" if the interval is above 0; "BPB ranks better" if below 0; "no difference outside the interval" if it includes 0. If the width is above 0.1: "not answered at the preregistered width", with D and its interval.
- 24.8 Secondary, labelled as such; none changes the primary label. The same rule for D against OBE Easy BPB and against same-skill BPB on half A (minus the mean BPB of the half A tasks: the BPB form of the predictor's own tasks, disjoint from the target's problems). Descriptive only, because they share problems with the target: same-task BPB on half B, QA BPB over 25 tasks, and the 20-unit accuracy. For each predictor: the 2.5 to 97.5 percent range over splits, and the noise ceiling 0.5 + asin(sqrt(r1 r2)) / pi, averaged over splits, with reliability r = 1 - var(10 repeats) / var(mixtures). The M repeats change only the data seed, so M reliability and every ceiling are upper bounds.
- 24.9 Analysed set. The longest prefix of the 24.2 order in which every mixture has a complete official 160M output (68,830 instances, scorer `official`). Outputs after a gap are counted and not used. The cut depends only on completion, not on any outcome. The 24.7 rule applies at whatever size the prefix has.

### Pre-registered analysis

`p24_analysis.py`, committed with this part before any new checkpoint is scored. It runs now on the existing data: it writes the known-before-data rows, the seen dry run and the planning widths, and exits with code 2 and the message "p24_units.json missing" because no new output exists. After the run, `pod/p24/pull.py [held pods]` writes `results/p24_units.json` from the pod outputs, and `p24_analysis.py` fills the `final` section. The analysis is run once. Its JSON is committed before any further GPU spend on P1.

### Power and forecast

- Planned full width of D: scaled from the dry run, 0.101 at 100 mixtures, 0.090 at 125, 0.082 at 150 and 0.073 at 189. A simulation with a synthetic predictor matched to the dry run's A, on the fresh BPB and target values: 0.113, 0.101, 0.092 and 0.085. So the 0.1 rule needs about 125 mixtures or more, and all 189 give a margin.
- Forecast, written before data (judgments, not rules): width at most 0.1, chance 0.85. Given that: "no difference outside the interval" 0.55, "accuracy ranks better" 0.35, "BPB ranks better" 0.10. Against same-skill BPB: same-skill BPB is at least as good (interval includes or is below 0), chance 0.8.

### Stop rules

- 24.10 Sentinel. The first item on every pod rescores `llama_160m_1p2b/proportional_repeat_00` (tag `_sent<j>`). `pod/p24/check_sentinel.py <j>` compares it with the Part 9 official output (`outputs/main_llama_off4/...`) with `p9_fidelity.compare`. Pass: 68,830 instances, every reference instance matched, token counts identical, per-instance agreement at least 99.5% (the 9.6 bar; two official runs agreed on 100%), and sentinel time at most 1,750 s (1.25 times the Part 9 mean). A pod that fails is terminated by API, its outputs are held (`pull.py <j>`), and its claims are cleared (`clear_claims.py <j>`).
- 24.11 Cap. No pod starts unless the Part 24 spend so far plus every running and requested Part 24 pod at its watchdog stop is at most $230 (checked by the launcher). A pod whose quoted rate is above the planned rate is terminated at once.
- 24.12 No rescue. No task, setting, harness, checkpoint or comparator changes after data. One rerun pod (queue 7, sentinel first) is allowed for missing or held items, only inside the cap, with the runner unchanged; items that still fail are named and excluded. A checkpoint that fails twice is excluded and named.
- 24.13 Reading while pods run: only heartbeats, item counts, durations, failures and the sentinel. No fresh 160M accuracy is pulled or set against any target before every Part 24 pod is gone.

### Pods and cost

- 24.14 Measured time: the 59 Llama 160M official checkpoints of Part 9 took 1,401 s on average (median 1,364, range 1,305 to 1,618) on one H100; whole-pod throughput with downloads was 1,417 s per item (118 items on 7 pods, from the runner logs in `dbuddha/marin-p9-work`). The harness is CPU-bound (Amendment 9.9), so the GPU is mostly idle, and two processes per GPU are not used (the 9.9 gate failed).
- 24.15 Pods: 7 pods of 1 H100 SXM 80 GB, the Part 9 image (`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`), one official process each, sharing the claim queue `claims/p24/`, created 300 s apart (Hugging Face API limits, as in 9.7). Each pod's queue is its sentinel and then the 189 mixtures in order (`pod/p24/queue_p24_l160_<j>.json`). Hard stop 43,500 s inside the pod and a local watchdog (`pod/p9/watchdog.sh`) 300 s later.
- 24.16 Cost. 196 items (189 plus 7 sentinels) at 1,417 s is 77 H100-hours, plus about 0.25 h of setup per pod: about 79 H100-hours and about 11.5 h of wall time per pod. On RunPod community cloud at $2.69 per hour (read December 9): about $212 expected, $229 with every pod at its watchdog stop. Secure cloud ($4.39, the Part 9 rate) would cost about $346 for all 189; inside $230 it would score about 120 mixtures, at a planned width of about 0.10. So the plan uses community cloud. The GPU model, image, harness and runner are Part 9's, and the sentinel checks each host.
- 24.17 Return route: the same as Part 9. Each pod uploads its outputs and logs to the private Hugging Face dataset `dbuddha/marin-p9-work` under `outputs/p24_l160_<j>/` (claims under `claims/p24/`); `pull.py` downloads them. Nothing goes to a public repo. Pods remove themselves when their queue is empty; each pod is checked gone by API (`pod: null`), and its spend (rate times uptime) goes into the ledger.

### What result would change a decision

- "Accuracy ranks better": at this step, small-size downstream accuracy is the better guide to which mixture wins downstream at the larger size, despite its higher seed noise. For Calvin, a downstream objective should enter the swarm fit when the goal is downstream accuracy; at about 23 minutes of H100 per checkpoint on the official harness that is about $1 per mixture. For P1, the answer at this step is that perplexity is not enough.
- "No difference outside the interval" or "BPB ranks better": corpus BPB, which training already logs, ranks the larger swarm's accuracy as well as small-size accuracy does, within the interval. Calvin's BPB objectives stand for this step. Part 9's 0.71 against 0.57 then came from the shared tasks and the Llama 200M/6B target, not from accuracy as such.
- Same-skill BPB at least as good as accuracy (secondary): the cheaper substitute for a downstream target is the BPB of that skill's tasks, not accuracy. This extends Part 15's same-skill result to an accuracy target.
- "Not answered": P1 stays at low to medium confidence, and no more GPU is spent on P1.

### State with any result

- Llama 160M is an archived swarm. Qwen3 360M is the main swarm. S to M is 2.7 times the FLOPs with a change of family (Llama 157M to Qwen3 358M parameters, 1.2B to 1.6B tokens). It is not a pure size effect and says nothing about 1e21.
- One run per mixture and size, so both sides carry seed noise. S repeats change the trainer seed, M repeats only the data seed.
- Scorers differ by family, as in Part 9: S accuracy from the official harness, M accuracy from the gated batched scorer.
- The target is a question answering macro of 20 units; no math or code accuracy.
- The BPB values and the target were known before data; only the 160M accuracy of the 189 mixtures is new.

### Not tested

Llama 200M/6B as the target (review item M4: the weaker design). Any size above 3e18 FLOPs. Math or code accuracy. Whether a mixture chosen by accuracy beats one chosen by BPB after optimization.

### Order of work

1. Commit this part, `p24_analysis.py` and `pod/p24/` before any pod.
2. Independent review of this part and the script, as the December 9 approval requires for every launch.
3. Launch from `pod/p24/` with the mixture venv: `launch_p24.py 0` (the argument is the Part 24 spend so far, in dollars), with `RUNPOD_API_KEY` set. It checks the runner hashes against the work repo, checks the cap, uploads the queues, creates 7 pods 300 s apart and starts the watchdogs.
4. About 30 minutes after each pod starts: `check_sentinel.py <j>`; act on 24.10.
5. Monitor heartbeats every 20 to 30 minutes; confirm each pod gone when its queue is empty.
6. After every pod is gone: `pull.py`, then `p24_analysis.py`; commit the JSON; record results and spend.

**Amendment 24.A (December 9, 2026, after an independent review of `672236d` and before any Part 24 pod or checkpoint).** No Part 24 output exists. Where this amendment and the text above differ, this amendment holds.

- 24.A1 Exclusions (F1). A mixture excluded under 24.12 (two failures with the runner unchanged) is written to the committed `pod/p24/excluded.txt` before any accuracy is pulled. The 24.9 prefix rule skips it. The output names every exclusion and every missing mixture.
- 24.A2 Claims and completeness (F2). `clear_claims.py held <j>` clears only claims made by pod j (each claim's text starts with the pod's mode). `clear_claims.py stalled <j>` clears pod j's claims that have no output from that pod, and keeps its outputs. `clear_claims.py after` runs after every pod is gone and after `pull.py`. It clears the claims of fresh mixtures that have no complete output. An output with fewer than 68,830 instances or a scorer other than `official` counts as missing. `pull.py` keeps a complete file over an incomplete one for the same mixture. Before the rerun, `pull.py` output is used for counts only; `p24_analysis.py` is not run.
- 24.A3 Labels (F3). A label other than "not answered at the preregistered width" needs a finite interval, a full width of 0.1 or less, and at least 100 mixtures. The planned width reaches 0.1 reliably at about 150 mixtures, not 125 (review: 0.081 to 0.106 at 125, 0.074 to 0.095 at 150).
- 24.A4 Deviations and alignment (F4). The Deviations line and two table rows above were changed by this amendment. Community cloud and the cap need Deepak's yes before launch.
- 24.A5 Readings and scope (F5).
  - Wording rule (as K1 of Part 16): "accuracy beats BPB" with no qualifier only if D against Uncheatable, against OBE Easy and against same-skill BPB all have labels "accuracy ranks better". If only the primary does: "accuracy beats corpus perplexity (Uncheatable), not every BPB". The script writes this as `wording`. Uncheatable was the weakest BPB comparator already known when it was chosen (16.10: 0.673 against 0.696 and 0.793). "Fixed before the dry run" is true of the dry run only; one commit holds both.
  - Null reading, replacing the second bullet of "What result would change": if the primary interval includes 0, the statement is "accuracy on other tasks ranks the larger swarm better than corpus perplexity by at most the upper end of the interval". It does not say that BPB objectives stand. The choice among BPB objectives is a separate result, already known: same-task BPB 0.760 and QA BPB 0.734 against 0.634 (Uncheatable) and 0.646 (OBE Easy) on the fresh set. The sentence on Part 9's 0.71 against 0.57 is withdrawn.
  - New registered secondaries, same rule and labels: 160M accuracy on half B (the target's own tasks; shares problems) against Uncheatable BPB, and against same-task BPB on half B. Seen set, not a test: 0.765 (0.709 to 0.815); +0.105 (0.040 to 0.180) and -0.032 (-0.082 to 0.012).
  - OBE Easy BPB is the mean of 51 tasks, and the 20 target units are among them. D against OBE Easy is marked "partly shares problems".
  - New row: Qwen3's own accuracy on half A ranks its half B at 0.670 (0.633 to 0.706) on the fresh set, 0.705 on the seen set. This is the practical ceiling of the design. The 0.80 to 0.87 ceilings assume a single trait.
  - Planning: the "synthetic predictor" of the forecast section is Qwen3's own half A accuracy with zero noise. The noise search stopped at its bound (A 0.671 against 0.675).
  - Scope, added to "State with any result": the interval covers mixture sampling only; the 14 task groups are fixed (the per-split range of D on the seen set is -0.061 to 0.091). Predictor and target share no problems but are the same skill family and answer format. 8 of the 20 units have a 160M repeat reliability of 0.16 or less (10 repeats, point values), so the 160M macro is diluted. "No 160M accuracy of these 189 exists" means QA accuracy; about 70 have a Part 16 hinted GSM8K score.
  - Forecast, replacing the one above (judgments): width at most 0.1, chance 0.85. Given that: "no difference outside the interval" 0.8, "accuracy ranks better" 0.1 to 0.15, "BPB ranks better" under 0.1. Same-skill BPB at least as good as accuracy: 0.8. Same-task accuracy better than Uncheatable: 0.9.
- 24.A6 Records and run procedure (F6).
  - `results/p24_analysis.json` (known before data, dry run, planning) is committed with this amendment.
  - The launcher refuses a first launch if `claims/p24/` or any `outputs/p24_l160_*` exists in `dbuddha/marin-p9-work`, and refuses any pod index that already has outputs.
  - Sentinel: its result is on Hugging Face 40 to 50 minutes after a pod starts. `check_sentinel.py` appends each result to `pod/p24/sentinel_log.jsonl`.
  - Stall rule: a pod with no finished item for 3,500 s (heartbeat `durations` and runner log) is terminated by API. Its finished outputs are kept, and `clear_claims.py stalled <j>` frees its open claims.
  - Fewer than 7 pods: if a pod cannot be created (no stock), the launcher stops and the pods already created keep running. The missing indices are retried with `launch_p24.py <spend> <j,...>` every 30 minutes for up to 2 hours, then the run continues with the pods it has. With 4 pods the prefix is about 112 to 128 mixtures and the width rule may fail; that is reported, not rescued.
  - Rerun: once, after every main pod is gone. Run `pull.py [held pods]`, then `clear_claims.py after`, then `P24_HARD_SEC=<4300 + 1500 m> launch_p24.py <spend> 7` for m missing mixtures (worst case about $7 for 3 and $15 for 10). It runs only if the cap check passes. At the default hard stop the launcher refuses a rerun once spend is above about $197 (cap $230) or $215 (cap $250).
  - The cap check now counts each running pod at its own logged watchdog cost, not at the current hard stop.
- 24.A7 Cap setting. `P24_CAP` must be set at launch to 230 or 250; there is no default. 230: hard stop 43,500 s per pod, worst case 7 pods $229.10. 250: hard stop 47,000 s per pod (watchdog 47,300 s), worst case $247.41. Expected cost at Part 9 speed is about $213 for both, because pods leave when the queue is empty. At $250 all 189 finish up to about 1,480 s per item (review queue model); at $230 only up to about 1,475 s, and slower hosts give a prefix of about 150 to 181.
- 24.A8 Token (F7). The launcher passes `P24_HF_TOKEN` to the pods and refuses to start if it is unset. It must be a fine-grained token with read and write access to `dbuddha/marin-p9-work` only, revoked after the run. The account token is no longer read.
- Launch command after this amendment, from `pod/p24/` with the mixture venv: `P24_CAP=<230|250> P24_HF_TOKEN=<scoped token> launch_p24.py 0`, with `RUNPOD_API_KEY` set.

## Part 28: does Qwen3 360M accuracy or BPB better rank Llama 200M/6B accuracy? (GPU, cap $450)

Written December 10, 2026, before any new checkpoint is scored and before any existing Llama 200M/6B accuracy was read for this part. Deepak approved it on December 10 (chat: "2 yes do it"), after the proposal: score downstream accuracy on Calvin's public Llama 200M/6B checkpoints for the mixtures not yet scored at that size, to test P1 one size step higher, about $350 to $420, cap $450. It answers P1 at a target above 3e18 FLOPs, the limit that Part 24 left open ("Not tested: any size above 3e18 FLOPs").

**Question.** On mixtures whose Llama 200M/6B accuracy has never been scored: does Qwen3 360M/1.6B downstream accuracy, or Qwen3 360M/1.6B corpus BPB (Uncheatable), better predict which mixture wins on Llama 200M/6B downstream accuracy? Predictor and target use task halves that share no problems. Qwen3 360M is Calvin's main swarm (3e18 FLOPs); Llama 200M/6B is an archived swarm at 7.2e18 FLOPs and 6B tokens.

### Known before data

- Part 24 (Llama 160M deciding, Qwen3 360M accuracy as the target, 179 fresh mixtures): D = -0.024 (-0.066 to 0.014), full width 0.080, "no difference outside the interval"; same-skill BPB beat accuracy by 0.055.
- Part 15 (descriptive, the 48 to 50 mixtures that have Llama 200M/6B accuracy, same tasks on both sides): Qwen3 accuracy ranks Llama 200M/6B accuracy at 0.63 (0.53 to 0.71); OBE Easy, Uncheatable, QA, math and code BPB at Qwen3 give 0.42 to 0.56.
- Part 9 analysis A (48 mixtures, same tasks on both sides, Llama 160M deciding): accuracy 0.714, Uncheatable 0.571, OBE Easy 0.574 against Llama 200M/6B accuracy.
- Part 3: Qwen3 360M to Llama 200M/6B is the step with the largest excess transfer error on OBE Easy BPB (30.3% observed, 4.2% noise), the 5x token-repetition jump.
- Part 9 E: the Llama 200M/6B accuracy macro has a seed SD of 0.0033 and an SNR of 2.2 (Qwen3 2.9).
- Every number above comes from the 50 mixtures that already have Llama 200M/6B accuracy. The primary analysis uses none of them (28.2). The dry run on those 50 (`dry_run_seen`) and the planning widths are computed by `p28_analysis.py` after this part is committed, and their JSON is committed before any pod. They cannot change the design.

### Marin alignment

| Item | Marin | Ours |
|---|---|---|
| Swarms | Calvin's MARINER swarms: code in PR [#2393](https://github.com/marin-community/marin/pull/2393), mixture objective in [#6602](https://github.com/marin-community/marin/issues/6602); checkpoints `Calvin-Xu/mariner-swarm-llama-200m-6b@e211cb4b` and `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b@978e52e5`; rows in `Calvin-Xu/mariner-data@836a8947` | The same pinned checkpoints and rows, as in Parts 9 and 24 (pins unchanged on December 10) |
| Sizes | Qwen3 360M/1.6B (3e18 FLOPs, the main swarm that Calvin's optimizer fits); Llama 200M/6B (201M parameters, 6.0B tokens, 7.2e18 FLOPs, archived) | Qwen3 360M decides; Llama 200M/6B accuracy is the target; Llama 160M/1.2B is a secondary predictor |
| BPB objectives | `bpb__uncheatable` and `bpb__obe_easy` (#6602), per-task `bpb__*` in `mariner-data` | The same columns as stored |
| Accuracy harness | `allenai/OLMo-Eval@b0cb464f` (Calvin's pin), the accuracy (`rc`) versions of the OlmoBaseEval Easy tasks that `ladder_accuracy` scores | The same pin and the 16 Part 9 specs (`RC` in `pod/p9/p9_runner.py`): no math or code, 68,830 instances. Llama 200M/6B target: the official vLLM path, BF16, one engine per H100 at memory 0.85, `batching.chunk_size=2048` (Amendment 9.7), as for its 60 Part 9 outputs. Qwen3 predictor: the Part 9 batched scorer, which passed the 9.5 gate |
| Use | Rank mixtures by BPB at swarm size and fit a surrogate; downstream accuracy only on the 6-mixture ladder (`ladder_accuracy`) | Test whether small-size accuracy ranks a larger swarm's accuracy better than small-size BPB does |
| Instance sets | `ladder_accuracy` scores 51 tasks, math and code included | As Part 24 (Amendment 24.A): 25 units, no math or code, 20 kept by the Part 9 filter, which was fixed from the ten Llama 200M/6B repeats. Three units differ from Calvin's instance counts (CoQA, Winogrande, HellaSwag) |
| Hardware | TPU (Calvin's evals) | RunPod H100 SXM, Secure Cloud at $4.39 an hour, as Parts 9 and 24 |

Deviations approved by Deepak on 2026-12-10 (this design, chat "2 yes do it": Llama 200M/6B accuracy as the target for the 188 sampled mixtures not yet scored at that size, Qwen3 360M as the predictor, Secure Cloud at $4.39 an hour, cap $450, pods given a token scoped to `dbuddha/marin-p9-work` only), on 2026-12-09 (Part 24: Secure Cloud, the design of accuracy at swarm size against BPB) and on 2026-12-05 (the Part 9 items: harness subset of `ladder_accuracy` with no math or code, the three instance-set differences, the batched scorer for Qwen3, RunPod H100). No other deviation: the runner, harness, task list, unit filter, checkpoints and scorer split are Part 9's, byte for byte (`pod/p9/p9_runner.py`, `p9_fast.py` and `run_p9.sh` are checked against the work repo at launch), as in Part 24.

Sources checked: W&B `marin-community/marin`, read December 10: the swarm runs of `pinlinxu` log BPB only (as in Part 24); his `run_*_lmeval_*` runs with `lm_eval/*/acc` keys score `ngd3dm2_qsplit240_300m_6b` checkpoints in GCS, an older 300M/6B swarm, not the MARINER Llama 200M/6B checkpoints, so no public accuracy exists for this target; `marin-community/marin_moe` not read for this part (no swarm run; Part 18 scan, December 9). Hugging Face, read December 10: `Calvin-Xu/mariner-swarm-llama-200m-6b` head `e211cb4b` (last change November 10, 290 run folders, every sampled mixture present), `-qwen3-360m-1p6b` head `978e52e5`, `Calvin-Xu/mariner-data` head `836a8947`, Calvin's model and dataset lists (no new swarm or accuracy repo), and the private `dbuddha/marin-p9-work` (66 Llama 200M/6B outputs: the 50 sampled mixtures and 10 repeats in `results/p9_units.json`, plus gate and pilot files of `proportional_repeat_00`; `run_00022` and `run_00057` were started at 200M/6B in Part 9 and cut by the clock with no output; no `claims/p28/` or `outputs/p28_*`). GitHub, December 10: marin issue search for "mariner", "swarm accuracy", "perplexity downstream" and "downstream accuracy mixture" finds only #11953; PR #2393 as read for Part 24. 

### Design

- 28.1 Roles. P = Qwen3 360M/1.6B decides. T = Llama 200M/6B accuracy is the target. L = Llama 160M/1.2B, a secondary predictor. A run label names the same mixture in all three swarms (Part 14 correction). P sampled runs use data seed 7141000 plus the index and trainer seed 0; L and T sampled runs both use data seed equal to the index and trainer seed 0. So P shares no data seed with T, while L shares the per-mixture data seed and the family with T. Part 15 found that a shared seed can make agreement look better than real transfer. That is why P, not L, is the primary predictor, chosen before data.
- 28.2 Test set. The 238 sampled mixtures (sampled in all three swarms) minus the 50 with any Llama 200M/6B accuracy in `results/p9_units.json`. These 50 are the mixtures of Part 9 analysis A and of the Part 15 accuracy rows; every other Llama 200M/6B output in the work repo is a repeat, or a gate, pilot or two-process file of `proportional_repeat_00` or of a seen mixture. That leaves 188, in the Part 9 queue order: `default_rng(221).permutation(arange(2, 240))` filtered to the 188 (`FRESH` in `p28_analysis.py`; sha256 of the comma-joined list `b7dd903a5fbb2ecd4e2b01be5b69261e93685968faee0e19a569b87a40412ed1`; listed in `pod/p28/runs.txt`). The first is `run_00189`. 187 of them are in the Part 24 set. Qwen3 accuracy and BPB of all 188 were read in Parts 9, 15, 16 and 24; no Llama 200M/6B accuracy of these 188 exists.
- 28.3 Scores. Units: the 20 `kept_units` of `results/p9_swarm.json`. Accuracy on a set of units is the equal-weight mean of `units[u][0]`. BPB scores are minus the stored BPB, so higher is better on every score. Only complete outputs count (68,830 instances; for L and T also scorer `official`). L accuracy is the Part 9 and Part 24 outputs.
- 28.4 Task halves. As 24.4: the 20 units form 14 groups; every split of the 14 groups into 7 and 7 is used in both directions, 3,432 ordered splits (A, B). No randomness.
- 28.5 Statistic. A(p, t) is the share of mixture pairs that p and t order the same way, ties 0.5. A_bar is A averaged over the 3,432 splits, with p on half A and t = T accuracy on half B. Primary: D = A_bar(P accuracy on half A, T accuracy on half B) minus A_bar(P Uncheatable BPB, T accuracy on half B). Uncheatable is the comparator because it is corpus perplexity, which is question P1, and it was the Part 24 primary comparator.
- 28.6 Interval. As 24.6: 2,000 mixture resamples from `default_rng(221)`, pairs of a mixture with itself dropped, the same resamples for every term, the split average inside each resample; percentiles 2.5 and 97.5.
- 28.7 Answer rule. As 24.7 with 24.A3. A label other than "not answered at the preregistered width" needs a finite interval, a full width of 0.1 or less, and at least 100 mixtures. Labels: "accuracy ranks better" if the interval is above 0; "BPB ranks better" if below 0; "no difference outside the interval" if it includes 0.
- 28.8 Secondary, labelled as such; none changes the primary label. The same rule for D against P OBE Easy BPB (marked "partly shares problems": the 20 target units are among its 51 tasks) and against P same-skill BPB on half A. Same-task rows, which share problems with the target: P accuracy on half B against P Uncheatable BPB and against P same-task BPB on half B. The L block, on the analysed mixtures that have complete L accuracy: L accuracy on half A against L Uncheatable BPB and against L same-skill BPB, each marked "shares the per-mixture data seed and family with the target". Descriptive A rows: P QA BPB over 25 tasks and P accuracy on all 20 units (both share problems), and T's own half A accuracy (the practical ceiling of the design). For each predictor: the 2.5 to 97.5 percent range over splits and the noise ceiling 0.5 + asin(sqrt(r1 r2)) / pi, averaged over splits, with r = 1 - var(10 repeats) / var(analysed mixtures). T and L repeats change the trainer seed (initialization and data order); P repeats change only the data seed, so P reliability and its ceilings are upper bounds.
- 28.9 Analysed set. As 24.9 and 24.A1: the longest prefix of the 28.2 order in which every mixture not named in `pod/p28/excluded.txt` has a complete official Llama 200M/6B output. Outputs after a gap are counted and not used. The cut depends only on completion.
- 28.10 Wording. As 24.A5: "accuracy beats BPB" with no qualifier only if D against Uncheatable, against OBE Easy and against same-skill BPB all have the label "accuracy ranks better"; if only the primary does, "accuracy beats corpus perplexity (Uncheatable), not every BPB". The script writes this as `wording`. If the primary interval includes 0, the statement is "Qwen3 accuracy on other tasks ranks Llama 200M/6B accuracy better than corpus perplexity by at most the upper end of the interval". It does not say that any BPB objective is right.

### Pre-registered analysis

`p28_analysis.py`, committed with this part. Before this commit it was run only with `P28_SYNTH` (synthetic Llama 200M/6B values built from Qwen3 plus noise, written outside the repo); that run read no Llama 200M/6B accuracy. After this commit it is run once on the real data: it writes `dry_run_seen` (the 50 seen mixtures, not a test) and `planning`, and exits with code 2 and the message "p28_units.json missing". That JSON is committed before any pod. After the run, `pod/p28/pull.py [held pods]` writes `results/p28_units.json` from the pod outputs, and `p28_analysis.py` fills the `final` section. The final analysis is run once, and its JSON is committed before any further GPU spend on P1.

### Power and forecast

- Planned full width of D: Part 24's final width (0.080 at 179) scaled by the square root of the size gives 0.078 at 188, 0.088 at 150 and 0.107 at 100. The T target is noisier than Part 24's (SNR 2.2 against 2.9) and the P predictor is less noisy than Part 24's, so the real width may differ either way. The seen dry run gives a second scaling, recorded before launch.
- Forecast, written before data (judgments, not rules): full width at most 0.1, chance 0.8. Given that: "accuracy ranks better" 0.45, "no difference outside the interval" 0.5, "BPB ranks better" 0.05. Same-skill BPB at least as good as accuracy (interval includes or is below 0): 0.6. Same-task accuracy better than Uncheatable: 0.9. L block, accuracy better than L Uncheatable: 0.5.

### Stop rules

- 28.11 Sentinel. The first item on every pod rescores `llama_200m_6b/proportional_repeat_00` (tag `_sent<j>`). `pod/p28/check_sentinel.py <j>` compares it with the Part 9 official reference (`outputs/pilot2/llama_200m_6b/proportional_repeat_00.json.gz`; a second official run with chunk size 512 agreed with it on 100% of instances, 9.6) with `p9_fidelity.compare`. Pass: 68,830 instances, every reference instance matched, token counts identical, per-instance agreement at least 99.5%, and sentinel time at most 1,790 s (1.25 times the Part 9 mean of 1,429 s for this checkpoint size). A pod that fails is terminated by API, its outputs are held (`pull.py <j>`), and its claims are cleared (`clear_claims.py held <j>`). Results are appended to `pod/p28/sentinel_log.jsonl`.
- 28.12 Cap. `launch_p28.py` refuses any pod unless the Part 28 spend so far plus every Part 28 pod at its logged watchdog cost plus the new pods at their watchdog cost is at most `P28_CAP`, which must be 450 or less. A pod whose quoted rate is above $4.39 is terminated at once. The launcher also refuses a pod if the account would pass 16 GPUs in use (all pods, any owner), checked before each pod.
- 28.13 No rescue. As 24.12. No task, setting, harness, checkpoint, predictor or comparator changes after data. One rerun pod (index 11, sentinel first, `P28_HARD_SEC` = 4,300 + 1,650 per missing mixture) is allowed once, after every main pod is gone, only inside the cap, with the runner unchanged; items that still fail are named and excluded in `pod/p28/excluded.txt` before any accuracy is pulled.
- 28.14 Reading while pods run: only heartbeats, item counts, durations, failures and the sentinel. No fresh Llama 200M/6B accuracy is pulled or set against any predictor before every Part 28 pod is gone.
- 28.15 Stall rule and claims. As 24.A2 and 24.A6: a pod with no finished item for 3,500 s (checked in the RunPod API first; an "Entry Not Found" on Hugging Face means a late upload) is terminated; its finished outputs are kept and `clear_claims.py stalled <j>` frees its open claims. `clear_claims.py after` runs after every pod is gone and after `pull.py`.
- 28.16 Fewer pods. If a pod cannot be created (no stock or the GPU limit), the launcher stops and the pods already created keep running. Missing indices are retried with `launch_p28.py <spend> <j,...>` every 30 minutes for up to 2 hours.

### Pods and cost

- 28.17 Measured time: the 59 Llama 200M/6B official items of the single-process Part 9 pods took 1,429 s on average (median 1,387, range 1,305 to 1,738, 90th percentile 1,598), from the `DONE` lines of `outputs/main_llama_off1` to `off7/runner_0.log`. Part 24's realized throughput was 1.028 times the Part 9 mean for its size, so the plan uses 1,469 s per item and `est_sec` 1,480.
- 28.18 Pods: 7 pods of 1 H100 SXM 80 GB, the Part 9 image (`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`), one official process each, sharing the claim queue `claims/p28/`, created 300 s apart. Each pod's queue is its sentinel and then the 188 mixtures in order (`pod/p28/queue_p28_l200_<j>.json`, built by `make_queues.py`). Hard stop `P28_HARD_SEC` = 44,500 s inside the pod (runner deadline 43,000 s) and a local watchdog (`pod/p9/watchdog.sh`) 300 s later. At 1,469 s per item a pod starts at most 28 items, so 7 pods cover the 195 items; at 5% slower hosts they cover about 189, a prefix of about 182.
- 28.19 More pods. Part 23's pod R needs 8 GPUs, so Part 28 starts with 7. Pods 7 to 10 may join the same queue later, only after Part 23's pods are gone and only if the cap check passes; they need a shorter `P28_HARD_SEC` (for example 15,000 s, $18.66 each). They change no analysis rule.
- 28.20 Cost at $4.39 an hour: 195 items at 1,469 s plus 0.25 h of setup per pod is about 81 H100-hours, about $357 expected. Worst case: $54.63 per pod at its watchdog stop, $382.42 for 7 pods, $437.05 for 8. Pods leave when the queue is empty, so the expected cost is the one that counts against the budget; the cap counts the worst case.
- 28.21 Return route and token. As Part 24: each pod uploads its outputs and logs to the private dataset `dbuddha/marin-p9-work` under `outputs/p28_l200_<j>/`; `pull.py` downloads them. Nothing goes to a public repo. The launcher reads the pod token from `~/.p28_hf_token` (fine-grained, read and write `dbuddha/marin-p9-work` only) and never prints it; Deepak revokes it after the run. Pods remove themselves when their queue is empty; each pod is checked gone by API (`pod: null`), and its spend goes into the ledger.
- 28.22 The launcher refuses a first launch if `claims/p28/` or any `outputs/p28_l200_*` exists in the work repo, and refuses any pod index that already has outputs.

### What result would change what Calvin or a reader of question P1 would do

_Edited December 25: a person's name was replaced by neutral wording in this heading and in the first bullet. Nothing else changed._

- "Accuracy ranks better": at a step from 3e18 to 7.2e18 FLOPs, small-size downstream accuracy is the better guide to which mixture wins downstream at the larger size, unlike the 1.1e18 to 3e18 step of Part 24. For question P1: perplexity is not enough above 3e18 on this target. For Calvin: a downstream objective should enter the swarm fit when the goal is downstream accuracy at larger sizes; it costs about 24 minutes of H100 per checkpoint.
- "No difference outside the interval": the statement of 28.10. Part 24's reading then holds one size step higher.
- "BPB ranks better": corpus BPB at Qwen3 ranks Llama 200M/6B accuracy better than Qwen3 accuracy on other tasks does.
- "Not answered": P1 stays at Part 24's confidence above 3e18, and no more GPU is spent on P1.

### State with any result

- The step is 2.4 times the FLOPs with a change of family (Qwen3 358M to Llama 201M parameters) and of tokens (1.6B to 6.0B; Part 3 calls this step a 5x token-repetition jump). It is not a pure size effect and says nothing about 1e21.
- One run per mixture and size, so both sides carry seed noise. T repeats change the trainer seed, P repeats only the data seed.
- Scorers differ by family, as in Parts 9 and 24: P accuracy from the gated batched scorer, T accuracy from the official harness.
- The target is a question answering macro of 20 units; no math or code accuracy.
- The interval covers mixture sampling only; the 14 task groups are fixed. Predictor and target share no problems but are the same skill family and answer format.
- The P scores were known before data; only the T accuracy of the 188 mixtures is new.

### Not tested

Any target above 7.2e18 FLOPs. Math or code accuracy. A target from the same family as the predictor at a larger size. Whether a mixture chosen by accuracy beats one chosen by BPB after optimization.

### Order of work

1. Commit this part, `p28_analysis.py` and `pod/p28/` before any pod.
2. Run `p28_analysis.py` once on the real data (dry run on the 50 seen mixtures and planning) and commit `results/p28_analysis.json`.
3. independent review of this part, the script and the launcher.
4. Launch from `pod/p28/` with the mixture venv: `P28_CAP=450 launch_p28.py 0`, with `RUNPOD_API_KEY` set. It checks the runner hashes, the work repo, the cap and the GPU limit, uploads the queues, creates 7 pods 300 s apart and starts the watchdogs.
5. About 30 minutes after each pod starts: `check_sentinel.py <j>`; act on 28.11.
6. Monitor heartbeats every 20 to 30 minutes; confirm each pod gone when its queue is empty.
7. After every pod is gone: `pull.py`, `clear_claims.py after`, the rerun if 28.13 allows, then `p28_analysis.py`; commit the JSON; record results and spend.

**Record 28.R1 (December 10, after commit `9c4a31c` and before any pod; no design change).** `p28_analysis.py` was run once on the real data (`results/p28_analysis.json`, exit code 2, no new output). Seen dry run on the 50 mixtures that already have Llama 200M/6B accuracy (not a test; these mixtures are outside the test set): D = 0.046 (-0.029 to 0.126), full width 0.155; Qwen3 accuracy on half A 0.574, Uncheatable BPB 0.528, OBE Easy BPB 0.499, same-skill BPB 0.547, T's own half A 0.711. Planned full width of D from this dry run: 0.110 at 100, 0.090 at 150, 0.080 at 188; from Part 24's final width: 0.107, 0.088 and 0.078.

**Amendment 28.A (December 10, before any pod; from the independent review).** 28.19 is replaced, and 28.18's hard stop changes. (1) A pod that is past its runner deadline skips the items it holds and then claims and skips every unclaimed item left in the queue (`p9_runner.py`, main loop and `prefetcher`; this is how Part 24 lost 5 mixtures). So no pod with a hard stop shorter than the default may share the queue with other pods. (2) `P28_HARD_SEC` is 46,000 s (runner deadline 44,500 s), one more item slot per pod: in the review's simulation all 188 mixtures finish on the first pass in 99% of draws at the planned speed (57% at 44,500 s). Worst case $56.46 per pod and $395.22 for 7 pods. (3) Pods 7 to 10 do not join: at the default hard stop an eighth pod would pass the $450 cap. The rerun pod (index 11, 28.13) starts only when no other Part 28 pod runs, inside the $54.78 left (up to about 24 mixtures). Claims freed by `clear_claims.py held` or `stalled` are taken only by pods that start later. The launcher enforces (1) to (3) and refuses a typed spend of 0 when pods in the log are gone. Part 23 ended with no pod running, so the GPU limit does not bind. (4) Failing pods: at each pod's first two heartbeats (about 10 and 20 minutes after its runner starts), if `n_failed` is above 0 the pod is terminated at once and `clear_claims.py held <j>` is run. (5) Duplicates: `pull.py` keeps the first complete output in sorted path order, as in Part 24. (6) Reporting: A and the design ceiling are reported beside every D. (7) Disclosure, known before data: Llama 200M/6B BPB (all 51 tasks) of the 188 fresh mixtures is public and was used in Parts 3 and 15; only their accuracy is new. Sources, added: W&B also holds Calvin's older two-phase swarm `ngd3dm2_qsplit240` (238 runs, March 2026, accuracy and BPB in the run summaries) and lm_eval accuracy on its 300M/6B checkpoints (April to June 2026). Its mixtures are not the MARINER mixtures, so it gives nothing for this target; a $0 cross-size test on that swarm is possible and is not part of this study. No analysis rule changes.

## Part 9C-L: single-bucket deletions on the Llama swarms

Preregistration: `prereg/p9cl.md` (2026-12-24, before any Llama deletion or baseline accuracy was scored). Queue: `pod/p9/queue_llama_deletions.json`.

## Part 31: seed choice and seed pairing in Data Belay verdicts

Preregistration: `prereg/p31.md` (2026-12-24, before any Data Belay arm metric was read), with Amendment 31.1.
