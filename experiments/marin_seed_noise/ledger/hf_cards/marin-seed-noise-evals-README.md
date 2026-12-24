---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - marin
  - seed-noise
  - evaluation
  - paloma
  - olmo-eval
---

# Marin seed-noise evaluation and trajectory archive (`dbuddha/marin-seed-noise-evals`)

Author: Deepak Buddha (Stanford CS221 / Marin training-seed noise study, Dec 2026).

This dataset holds the compact evaluation outputs, per-question log-likelihoods, generative rollouts and training trajectories from Parts 4 to 7, Part 9 and Part 9C-L of the Marin training-seed noise study. The analysis code, plans and results are in the [marin-training](https://github.com/dbuddha/marin-training) repository on GitHub.

## Download

As of December 24, 2026, `main` is revision `251f71c358e30d6fc9b32f38f8d934e8173b4e8b`: 1,385 files and 3,646,922,657 bytes (3.6 GB). Pin that revision, so that a download does not change when `main` moves:

```sh
hf download dbuddha/marin-seed-noise-evals --repo-type dataset \
  --revision 251f71c358e30d6fc9b32f38f8d934e8173b4e8b --local-dir marin-seed-noise-evals
```

The revision from before Part 9C-L, `eabe6d32`, is kept as the tag `pre-part9cl-eabe6d32`. Some older documents pin `89985faa`. It has the same files as `251f71c3`, but it no longer resolves, because the history was squashed on December 24.

## What the files hold

| Directory | Files | Contents |
|---|---:|---|
| `part4_calvin_10seed/` | 32 | Per-question OLMo-Eval BPB on all 30 `Calvin-Xu/mariner-swarm-*` proportional repeats (+ 2 A/A checks) |
| `part5_delphi_11rung/` | 33 | Per-question `lm-eval` scores across all 11 Delphi compute rungs (`3e18` to `1e22`, 3 seeds each) + blind held-out forecasts |
| `part6a_paloma16/` | 45 | Raw `allenai/paloma` 16-subset per-window and token-class NLLs on 30 Calvin + 15 Delphi checkpoints |
| `part6b_sft_gen/` | 12 | 12-seed `Qwen2.5-1.5B` SFT per-item greedy (Pass A/B) and `K=16` rollout outcomes on GSM8K (1,319) and MATH-500 (500) |
| `part7_pretrain/` | 404 | 202 controlled Llama pretraining runs (`72` 7A + `90` 7B50 + `40` 7C): full configs, step trajectories (`10/25/50/75/90/100%`), final Paloma-16 subsets, cryptographic weight/batch hashes, and sketches |
| `part7c_obe_easy/` | 162 | Exact 51-task OBE Easy BPB (`OLMo-Eval@b0cb464f`) scored on 162 Part 7 BF16 checkpoints |
| `part9_ppl_vs_acc/` | 609 + 2 manifests + 4 summaries | Part 9 (corpus perplexity against downstream accuracy): per-question results of 78 OLMo-Eval task variants (`OLMo-Eval@b0cb464f`, 68,830 instances per checkpoint) on 290 Qwen3 360M/1.6B swarm checkpoints, 119 Llama swarm checkpoints (160M/1.2B and 200M/6B), 33 Delphi checkpoints and 167 Part 7 checkpoints. Each file keeps per-task metrics and, per question, doc id, label (the choice index for multiple-choice tasks; empty where the label was reference text, which was removed on December 8, 2026), instance metrics and per-choice sum log-probability, token and character counts and BPB; prompt and choice text are dropped. `summary/` holds the per-task accuracies and analysis outputs used in the report |
| `part9_llama_deletions/` | 79 + 1 manifest | Part 9C-L (the Part 9 deletion test on both Llama swarms): per-question results of the same 78 OLMo-Eval task variants (68,830 instances per checkpoint, official OLMo-Eval harness) on 40 Llama 160M/1.2B and 39 Llama 200M/6B checkpoints. At each size these are the single-bucket deletions plus `baseline_proportional`. `p9cl_publish.py` compacted them like `part9_ppl_vs_acc/`, so prompt and choice text are dropped. `manifest.json` gives each file's source, instance count, byte size and whether it matched `results/p9cl_units.json` (`verified`). 340 MB |

## Known limits

- `part6a_paloma16/` was scored with `--no-reset-doc-attn`. 9 of the 14 multi-document Paloma subsets fail the fidelity gate against Marin W&B. Use only `ptb`, `wikitext_103`, `m2d2_s2orc_unsplit` and `m2d2_wikipedia_unsplit`.
- The CountSketch weight sketches in `part7_pretrain/` are affected by a period-8192 hash cancellation bug. Do not use them as weight distances.
- Part 7 models are PyTorch dense Llama trained with AdamW. Their noise levels do not transfer directly to Marin's JAX runs.
- `part9_ppl_vs_acc/`: Llama swarm files come from the official OLMo-Eval harness; Qwen3, Delphi and Part 7 files come from a batched scorer that agreed with the official harness on 99.35% to 99.59% of instances on samples (98.5% on a full Llama set). The `scorer` field in each file names the scorer. The Llama swarms cover only the first 49 (160M) and 50 (200M/6B) mixtures of a fixed random order, plus the 10 seed repeats per size, because the run was cut at the deadline; the analysis uses the 48 mixtures scored at both sizes. Each file was checked against `summary/p9_units.json` before upload (`manifest.json`, `verified`).
- `part9_llama_deletions/`: the 200M/6B deletion `deletion_cc_entertainment_high` was not run, so that size has 38 deletions and 160M has 39. Both sizes are underpowered by the preregistered rule: accuracy moved beyond the 2 sd noise threshold in fewer than 8 deletions (5 at 160M, 1 at 200M/6B).
- OBE Easy BPB is the mean of 51 task BPBs, and 25 of them are the BPB versions of the 25 Part 9 accuracy units. So OBE Easy BPB and the Part 9 accuracy measure partly the same questions.

## Linked checkpoints

All 167 BF16 Part 7 model checkpoints (`model.safetensors` + `config.json`, 36.84 GB) are hosted at [`dbuddha/marin-seed-noise-part7-ckpts`](https://huggingface.co/dbuddha/marin-seed-noise-part7-ckpts) (pinned commit `e4a2a411a016`).

## Upstream attribution

Upstream checkpoints and datasets retain their original authorship and licenses:

- Marin Delphi ladder (`marin-community/delphi-*`, `rohithck/delphi-*`, Apache-2.0)
- MARINER swarms (`Calvin-Xu/mariner-data`, `Calvin-Xu/mariner-swarm-*`, Apache-2.0)
- AllenAI Paloma (`allenai/paloma`), FineWeb-Edu (`HuggingFaceFW/fineweb-edu`), DCLM (`mlfoundations/dclm-baseline-1.0`), Qwen2.5-1.5B (`Qwen/Qwen2.5-1.5B`).
