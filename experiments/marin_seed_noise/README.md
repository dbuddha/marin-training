# Marin Training-Seed Noise Study

This folder holds all protocols, analysis scripts, GPU runners, saved results, and the committed run/checkpoint/W&B ledger for Parts 1 to 10 (with 9C-L), 12 to 20B, 23 to 29, and 30 (pilot only) of the Marin training-seed noise study (Part 21 dropped, Part 22 held).

## Key Files

| Path | Contents |
|---|---|
| `protocol.md`, `prereg/` | Preregistered protocols for Parts 1 to 10, 12 to 20B, and 23 to 29, and Part 9C-L (`prereg/p26.md`, `p26b.md`, `p27.md`, `p29.md`, `p9cl.md`). Part 30 has no committed protocol |
| `results.md` | Consolidated results across Parts 1 to 10 (with 9C-L), 12 to 20B, 23 to 29, and 30 (pilot only), plus the Belay v1 registry audit (`898b3c02`) |
| `forecasts/` | Preregistered blind forecasts committed before GPU evaluation (`datadecide.json`, `delphi_gsm8k.json`, `delphi_blind.json`) |
| `results/` | Structured JSON outputs from every CPU and GPU analysis script (71 JSON files) |
| `ledger/` | Complete committed run history, training trajectories, eval catalog, HF checkpoint manifest, Marin W&B sources, and RunPod billing ledger |
| `pod/` | GPU evaluation and training scripts run on RunPod H100 pods + pinned upstream SHAs (`manifest_pins.json`) |

## Committed Run, Checkpoint, and W&B Ledger (`ledger/`)

Rebuild and cross-check all ledger files from synced Hugging Face artifacts:

```sh
uv run --extra hub python experiments/marin_seed_noise/build_ledger.py
```

| File | Rows | Contents |
|---|---:|---|
| `ledger/runs_part7.csv` | 202 | All Part 7 pretraining runs (`72` 7A, `90` 7B50, `40` 7C): configs, seeds, timing, cryptographic weight/batch hashes, final Paloma-16/14 + 16 subsets, 51-task OBE Easy BPB, HF checkpoint URLs |
| `ledger/runs_part7_trajectories.csv` | 1,212 | Step-by-step trajectories (`10/25/50/75/90/100%`) across all 202 Part 7 runs: LR, train loss, weight norm, Paloma-16/14, and all 16 Paloma subsets |
| `ledger/runs_part6b_sft.csv` | 12 | All 12 `Qwen2.5-1.5B` SFT seed runs: GSM8K and MATH-500 greedy Pass A/B, A/A flips, and `avg@16` |
| `ledger/runs_evals.csv` | 272 | Full SHA-256 inventory of all eval artifacts across Parts 4 (32), 5 (33), 6A (45), and 7 OBE Easy (162) |
| `ledger/checkpoints_manifest.csv` | 167 | Every BF16 checkpoint in `dbuddha/marin-seed-noise-part7-ckpts` with byte sizes, blob SHAs, `final_weight_hash`, and direct HF URLs |
| `ledger/wandb_marin_sources.csv` | 35 | All 35 public Marin Delphi W&B runs in `marin-community/marin` (`3e18` to `1e22`, 3 seeds + 2 Sept rerun controls) |
| `ledger/compute_ledger.json` | 5 allocs | RunPod billing across all allocations (`~$2,444.64` total: alloc 1 `$999.32`, Part 9 `~$432`, Dec 8 hinted detour `~$135`, Dec 9 mission `$729.24`, Dec 24 Parts 9C-L and 30 `$149.08`), pinned `dbuddha/` HF repo SHAs, and live Dec 24 check after Part 9C-L (`0` pods, `$192.55` balance) |
| `ledger/hf_cards/` | 2 cards | Ready-to-upload Hugging Face dataset and model `README.md` cards |

## Export to Weights & Biases

Validate all 218 W&B run payloads locally with zero dependencies or credentials:

```sh
python3 experiments/marin_seed_noise/export_to_wandb.py --dry-run
```

Mirror all 202 Part 7 trajectories, 12 Part 6B SFT runs, and 4 summary tables to a W&B project (idempotent via deterministic run IDs):

```sh
uv run --extra wandb wandb login
uv run --extra wandb python experiments/marin_seed_noise/export_to_wandb.py --project marin-seed-noise
```

## Public Hugging Face Artifacts

| Repo | Type | Pinned Commit | Size | Contents |
|---|---|---|---:|---|
| [dbuddha/marin-seed-noise-evals](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) | Dataset | `251f71c358e3` | 3.6 GB | 688 compact per-question eval JSONs (Parts 4 to 7) plus 609 Part 9 outputs in `part9_ppl_vs_acc/` and 79 Part 9C-L outputs in `part9_llama_deletions/` (older pins: `eabe6d32` is kept as tag `pre-part9cl-eabe6d32`, and `89985faa` has the same files as `251f71c3`), Part 7 trajectories, and sketches |
| [dbuddha/marin-seed-noise-part7-ckpts](https://huggingface.co/dbuddha/marin-seed-noise-part7-ckpts) | Model | `e4a2a411a016` | 36.84 GB | 167 BF16 Llama checkpoints (`model.safetensors` + `config.json`) |
| [dbuddha/mariner-data](https://huggingface.co/datasets/dbuddha/mariner-data) | Dataset | `f403a1bd2805` | 0.03 GB | Apache-2.0 mirror of `Calvin-Xu/mariner-data@836a894770` (all swarm, `heldout`, `validation_3e18`, `ladder`, and `ladder_accuracy` CSVs match the Dec 18 `b8235fea` / arXiv `2612.28402` release) |
| [dbuddha/mariner-swarm-repeats](https://huggingface.co/dbuddha/mariner-swarm-repeats) | Model | `040127c2ae7b` | 29.2 GB | Apache-2.0 mirror of 30 `Calvin-Xu/mariner-swarm-*` proportional repeats |

## Analysis Scripts

- Parts 1 to 3 (DataDecide, Delphi GSM8K, MARINER eval selection): `extract.py`, `noise.py`, `fit.py`, `score.py`, `select_evals.py`, `swarm_select.py`, `check_swarm.py`, `gdsuite_noise.py`, `test_noise.py`
- Exploratory random effects, MDP stopping, Option C, and figures: `random_effects.py`, `stopping_mdp.py`, `delphi_wandb.py`, `error_analysis.py`, `claim_checks.py`, `transfer_checks.py`, `sd_interval.py`, `noise_table.py`, `make_figures.py`
- Parts 4 to 7, Belay audit, and Data Belay scan: `analyze_part4_calvin.py`, `analyze_part5_delphi.py`, `fit_delphi_blind.py`, `analyze_part6.py`, `analyze_part6b_cpu_hinted.py`, `analyze_part7.py`, `audit_belay_registry.py`, `data_belay_seeds.py`
- Parts 9 to 29 (accuracy vs perplexity, hinted GSM8K, public repeats, two-stage baseline, MARINER surrogate & validation audits, sensitivity & tests): `p9_*.py`, `analyze_p10.py`, `hinted_vs_math.py`, `delphi_seed_grid.py`, `analyze_p14*.py`, `size_transfer.py`, `analyze_p16.py`, `ladder_seed_signal.py`, `wandb_seed_groups.py`, `delphi_obe_seed.py`, `two_stage_baseline*.py`, `p24_analysis.py`, `p24_p28_group_sensitivity.py`, `p25_*.py`, `p26_*.py`, `p27_*.py`, `p28_analysis.py`, `p29_older_swarm.py`, `test_analysis.py`
- RunPod and HF utilities: `pin_and_mirror_hf.py`, `analyze_pilots.py`, `build_ledger.py`, `export_to_wandb.py`
