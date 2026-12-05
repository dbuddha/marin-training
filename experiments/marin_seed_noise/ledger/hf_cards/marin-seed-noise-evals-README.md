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

# Marin Seed-Noise Evaluation & Trajectory Archive (`dbuddha/marin-seed-noise-evals`)

Author: Deepak Buddha (Stanford CS221 / Marin training-seed noise study, Dec 2026).

This public dataset archives all **688** compact evaluation outputs, per-question log-likelihoods, generative rollouts, and training trajectories from Parts 4 to 7 of the Marin training-seed noise study.

## Directory Layout

| Directory | Files | Contents |
|---|---:|---|
| `part4_calvin_10seed/` | 32 | Per-question OLMo-Eval BPB on all 30 `Calvin-Xu/mariner-swarm-*` proportional repeats (+ 2 A/A checks) |
| `part5_delphi_11rung/` | 33 | Per-question `lm-eval` scores across all 11 Delphi compute rungs (`3e18` to `1e22`, 3 seeds each) + blind held-out forecasts |
| `part6a_paloma16/` | 45 | Raw `allenai/paloma` 16-subset per-window and token-class NLLs on 30 Calvin + 15 Delphi checkpoints |
| `part6b_sft_gen/` | 12 | 12-seed `Qwen2.5-1.5B` SFT per-item greedy (Pass A/B) and `K=16` rollout outcomes on GSM8K (1,319) and MATH-500 (500) |
| `part7_pretrain/` | 404 | 202 controlled Llama pretraining runs (`72` 7A + `90` 7B50 + `40` 7C): full configs, step trajectories (`10/25/50/75/90/100%`), final Paloma-16 subsets, cryptographic weight/batch hashes, and sketches |
| `part7c_obe_easy/` | 162 | Exact 51-task OBE Easy BPB (`OLMo-Eval@b0cb464f`) scored on 162 Part 7 BF16 checkpoints |

## Known Limits

- `part6a_paloma16/` was scored with `--no-reset-doc-attn`. 9 of the 14 multi-document Paloma subsets fail the fidelity gate against Marin W&B. Use only `ptb`, `wikitext_103`, `m2d2_s2orc_unsplit` and `m2d2_wikipedia_unsplit`.
- The CountSketch weight sketches in `part7_pretrain/` are affected by a period-8192 hash cancellation bug. Do not use them as weight distances.
- Part 7 models are PyTorch dense Llama trained with AdamW. Their noise levels do not transfer directly to Marin's JAX runs.

## Linked Checkpoints

All 167 BF16 Part 7 model checkpoints (`model.safetensors` + `config.json`, 36.84 GB) are hosted at [`dbuddha/marin-seed-noise-part7-ckpts`](https://huggingface.co/dbuddha/marin-seed-noise-part7-ckpts) (pinned commit `e4a2a411a016`).

## Upstream Attribution

Upstream checkpoints and datasets retain their original authorship and licenses:
- Marin Delphi ladder (`marin-community/delphi-*`, `rohithck/delphi-*`, Apache-2.0)
- MARINER swarms (`Calvin-Xu/mariner-data`, `Calvin-Xu/mariner-swarm-*`, Apache-2.0)
- AllenAI Paloma (`allenai/paloma`), FineWeb-Edu (`HuggingFaceFW/fineweb-edu`), DCLM (`mlfoundations/dclm-baseline-1.0`), Qwen2.5-1.5B (`Qwen/Qwen2.5-1.5B`).
