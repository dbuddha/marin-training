---
license: apache-2.0
tags:
  - marin
  - llama
  - seed-noise
  - pretraining
---

# Marin seed-noise Part 7 controlled pretraining checkpoints (`dbuddha/marin-seed-noise-part7-ckpts`)

Author: Deepak Buddha (Stanford CS221 / Marin training-seed noise study, Dec 2026).

This repository holds 167 BF16 PyTorch Llama checkpoints (`model.safetensors` + `config.json`, 36.84 GB total). They come from Parts 7A, 7B50 and 7C of the study, which set `init_seed` and `data_seed` separately. The code and the results are in the [marin-training](https://github.com/dbuddha/marin-training) repository on GitHub, and the [checkpoint manifest](https://github.com/dbuddha/marin-training/blob/main/experiments/marin_seed_noise/ledger/checkpoints_manifest.csv) lists the seeds, byte sizes, blob SHAs and `final_weight_hash` of each checkpoint.

## Download

Each checkpoint is in a folder named after its run. To get one at the pinned revision:

```sh
hf download dbuddha/marin-seed-noise-part7-ckpts \
  --revision e4a2a411a016f412b7341d79910b708d43ebd1f1 --include 'p7a_grid_i4_d3/*' --local-dir part7-ckpts
```

## Included checkpoints (167 / 202 runs)

| Phase / Arm | Preset | Checkpoints | Notes |
|---|---|---:|---|
| `p7a_grid_*` | `d512` (400M tok, `lr=1e-3`) | 9 / 36 | Last 9 cells of 6x6 `init x data` grid (checkpoint upload added mid-7A) |
| `p7a_null_*` | `d512` | 24 / 24 | Deterministic fused vs split-QKV No-Op Null A/B (`n=12` pairs) |
| `p7a_hw_*` | `d512` | 12 / 12 | Non-deterministic BF16 hardware-noise repeats |
| `p7b50_*` | `d512` (`50/50` vs `45/55` FWE+DCLM) | 90 / 90 | `base` (20), `slot4555` (20), `beta2` (20), `qknorm` (20), `naive4555` (10) |
| `p7c_160m_*` | `160m` (1.2B tok, `lr=6e-4`) | 32 / 40 | Seeds `202..209` across `base`, `noop`, `qknorm`, `slot9010` (`s200..201` ran before upload flag) |

## Limits

These are research models for measuring seed noise: PyTorch dense Llama trained with AdamW. Their noise levels do not transfer directly to Marin's JAX runs.

35 of the 202 runs (27 in the 7A grid, 8 in 7C) have no checkpoint here, because the upload flag was added after they ran.

## Linked metrics and trajectories

All 202 run metrics, training trajectories, cryptographic `step0_weight_hash` / `final_weight_hash` / `batch_token_hash` values, and 162 exact 51-task OBE Easy BPB evaluations are archived at [`dbuddha/marin-seed-noise-evals`](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) (pinned commit `251f71c358e3`). An earlier version of this card pinned `d8ace4b68c7f`, which no longer resolves after the history of that dataset was squashed.
