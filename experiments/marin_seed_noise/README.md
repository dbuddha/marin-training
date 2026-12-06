# Marin Training-Seed Noise Study

Author: Deepak Buddha. Updated December 3, 2026.

This folder holds all protocols, analysis scripts, GPU runners, saved results, and the committed run/checkpoint/W&B ledger for Parts 1 to 7 of the Marin training-seed noise study.

## Key Files

| Path | Contents |
|---|---|
| `protocol.md` | Preregistered protocols for Parts 1 to 7, committed before each run |
| `results.md` | Consolidated results across Parts 1 to 7 and Belay v1 registry audit |
| `forecasts/` | Preregistered blind forecasts committed before GPU evaluation (`datadecide.json`, `delphi_gsm8k.json`, `delphi_blind.json`) |
| `results/` | Structured JSON outputs from every CPU analysis script (16 files) |
| `ledger/` | Complete committed run history, training trajectories, eval catalog, HF checkpoint manifest, Marin W&B sources, and RunPod billing ledger |
| `pod/` | GPU evaluation and training scripts run on RunPod H100 pods + pinned upstream SHAs (`manifest_pins.json`) |

## Committed Run, Checkpoint, and W&B Ledger (`ledger/`)

Rebuild and cross-check all ledger files from synced Hugging Face artifacts:

```sh
experiments/marin_mixture_research/.venv/bin/python experiments/marin_seed_noise/build_ledger.py
```

| File | Rows | Contents |
|---|---:|---|
| `ledger/runs_part7.csv` | 202 | All Part 7 pretraining runs (`72` 7A, `90` 7B50, `40` 7C): configs, seeds, timing, cryptographic weight/batch hashes, final Paloma-16/14 + 16 subsets, 51-task OBE Easy BPB, HF checkpoint URLs |
| `ledger/runs_part7_trajectories.csv` | 1,212 | Step-by-step trajectories (`10/25/50/75/90/100%`) across all 202 Part 7 runs: LR, train loss, weight norm, Paloma-16/14, and all 16 Paloma subsets |
| `ledger/runs_part6b_sft.csv` | 12 | All 12 `Qwen2.5-1.5B` SFT seed runs: GSM8K and MATH-500 greedy Pass A/B, A/A flips, and `avg@16` |
| `ledger/runs_evals.csv` | 272 | Full SHA-256 inventory of all eval artifacts across Parts 4 (32), 5 (33), 6A (45), and 7 OBE Easy (162) |
| `ledger/checkpoints_manifest.csv` | 167 | Every BF16 checkpoint in `dbuddha/marin-seed-noise-part7-ckpts` with byte sizes, blob SHAs, `final_weight_hash`, and direct HF URLs |
| `ledger/wandb_marin_sources.csv` | 35 | All 35 public Marin Delphi W&B runs in `marin-community/marin` (`3e18` to `1e22`, 3 seeds + 2 Sept rerun controls) |
| `ledger/compute_ledger.json` | 8 pods | Authoritative RunPod billing (`$991.64` GPU + `$7.69` disk = `$999.32`, `225.9` H100-hr) and pinned `dbuddha/` HF repo SHAs |
| `ledger/hf_cards/` | 2 cards | Ready-to-upload Hugging Face dataset and model `README.md` cards |

## Export to Weights & Biases

Validate all 218 W&B run payloads locally with zero dependencies or credentials:

```sh
python3 experiments/marin_seed_noise/export_to_wandb.py --dry-run
```

Mirror all 202 Part 7 trajectories, 12 Part 6B SFT runs, and 4 summary tables to a W&B project (idempotent via deterministic run IDs):

```sh
uvx --with wandb wandb login
uvx --with wandb python3 experiments/marin_seed_noise/export_to_wandb.py --project marin-seed-noise
```

## Public Hugging Face Artifacts

| Repo | Type | Pinned Commit | Size | Contents |
|---|---|---|---:|---|
| [dbuddha/marin-seed-noise-evals](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) | Dataset | `f42d3284f51b` | 3.3 GB | 688 compact per-question eval JSONs (Parts 4 to 7) plus 609 Part 9 outputs in `part9_ppl_vs_acc/`, Part 7 trajectories, and sketches |
| [dbuddha/marin-seed-noise-part7-ckpts](https://huggingface.co/dbuddha/marin-seed-noise-part7-ckpts) | Model | `e4a2a411a016` | 36.84 GB | 167 BF16 Llama checkpoints (`model.safetensors` + `config.json`) |
| [dbuddha/mariner-data](https://huggingface.co/datasets/dbuddha/mariner-data) | Dataset | `e98087c1101e` | 0.04 GB | Apache-2.0 mirror of `Calvin-Xu/mariner-data@836a894770` |
| [dbuddha/mariner-swarm-repeats](https://huggingface.co/dbuddha/mariner-swarm-repeats) | Model | `040127c2ae7b` | 15.1 GB | Apache-2.0 mirror of 30 `Calvin-Xu/mariner-swarm-*` proportional repeats |

## Analysis Scripts

- Parts 1 to 3 (DataDecide, Delphi GSM8K, MARINER eval selection): `extract.py`, `noise.py`, `fit.py`, `score.py`, `select_evals.py`, `swarm_select.py`, `check_swarm.py`, `gdsuite_noise.py`, `test_noise.py`
- Exploratory random effects, MDP stopping, Option C, and figures: `random_effects.py`, `stopping_mdp.py`, `delphi_wandb.py`, `error_analysis.py`, `noise_table.py`, `make_figures.py`
- Parts 4 to 7 and Belay audit: `analyze_part4_calvin.py`, `analyze_part5_delphi.py`, `fit_delphi_blind.py`, `analyze_part6.py`, `analyze_part6b_cpu_hinted.py`, `analyze_part7.py`, `audit_belay_registry.py`
- RunPod and HF utilities: `pin_and_mirror_hf.py`, `analyze_pilots.py`, `build_ledger.py`, `export_to_wandb.py`
