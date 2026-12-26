# Marin training-seed noise study

This folder holds the Marin training-seed noise study. Its plans, analysis scripts and GPU runners are here, with the saved results and a committed ledger of runs, checkpoints and W&B sources. It covers Parts 1 to 10 (with 9C-L), 12 to 20B, 23 to 29, 30 (pilot only) and 31. There is no Part 11, Part 21 was dropped and Part 22 is held. The findings, setup and data downloads are in the [repository README](../../README.md).

## What is here

| Path | Contents |
|---|---|
| `protocol.md`, `prereg/` | Preregistered protocols for Parts 1 to 10, 12 to 20B, 23 to 29 and 31, and Part 9C-L (`prereg/p26.md`, `p26b.md`, `p27.md`, `p29.md`, `p31.md`, `p9cl.md`). Part 30 has no committed protocol |
| `results.md` | Results for Parts 1 to 10 (with 9C-L), 12 to 20B, 23 to 29, 30 (pilot only) and 31, plus the Belay v1 registry audit (`898b3c02`) |
| `forecasts/` | Preregistered blind forecasts, committed before GPU evaluation (`datadecide.json`, `delphi_gsm8k.json`, `delphi_blind.json`) |
| `results/` | JSON output of the CPU and GPU analysis scripts (81 JSON files) |
| `third_party/` | Upstream code copied unchanged, with its Apache-2.0 license: Data Belay's `judge.py` and `eval_policy_answer_bpb.py` from Marin trunk `317abff` (Part 31) and MARINER's `lib/mariner` at `e79d5aa` (the Part 26 post hoc check) |
| `ledger/` | Committed run history, training trajectories, eval catalog, HF checkpoint manifest, Marin W&B sources, and RunPod billing ledger |
| `pod/` | GPU evaluation and training scripts that ran on RunPod H100 pods, with pinned upstream SHAs (`manifest_pins.json`) |

`results.md` gives each result with its label (preregistered, exploratory or post hoc) and the commit that fixed its plan. "Uncheatable" there has two definitions, set by the source. Values from `mariner-data` are Calvin's byte-weighted aggregate of the 7 corpora. Values from the W&B key `eval/uncheatable_eval/macro_bpb` are the unweighted mean of the 7. Part 29 and the Part 27 seed grid apply the byte weights to the W&B per-corpus values.

## Rebuild and check the ledger

The ledger records the Part 6B and Part 7 runs and the Part 7 checkpoints. It also records the eval files of Parts 4 to 7, Marin's W&B sources and the GPU spend. To rebuild it and check it against the synced Hugging Face files, run this from the repository root:

```sh
uv run --extra hub python experiments/marin_seed_noise/build_ledger.py
```

| File | Rows | Contents |
|---|---:|---|
| `ledger/runs_part7.csv` | 202 | Part 7 pretraining runs (`72` 7A, `90` 7B50, `40` 7C): configs, seeds, timing, cryptographic weight and batch hashes, final Paloma-16/14 + 16 subsets, 51-task OBE Easy BPB, HF checkpoint URLs |
| `ledger/runs_part7_trajectories.csv` | 1,212 | Trajectories at `10/25/50/75/90/100%` of training for the 202 Part 7 runs: LR, train loss, weight norm, Paloma-16/14, and the 16 Paloma subsets |
| `ledger/runs_part6b_sft.csv` | 12 | The 12 `Qwen2.5-1.5B` SFT seed runs: GSM8K and MATH-500 greedy Pass A/B, A/A flips, and `avg@16` |
| `ledger/runs_evals.csv` | 272 | SHA-256 inventory of the eval files for Parts 4 (32), 5 (33), 6A (45), and 7 OBE Easy (162) |
| `ledger/checkpoints_manifest.csv` | 167 | Each BF16 checkpoint in `dbuddha/marin-seed-noise-part7-ckpts`, with byte size, blob SHA, `final_weight_hash`, and direct HF URL |
| `ledger/wandb_marin_sources.csv` | 35 | The 35 public Marin Delphi W&B runs in `marin-community/marin` (`3e18` to `1e22`, 3 seeds + 2 Sept rerun controls) |
| `ledger/compute_ledger.json` | 5 allocs | RunPod billing for each allocation (about $2,444.64 total: alloc 1 $999.32, Part 9 about $432, Dec 8 hinted detour about $135, Dec 9 mission $729.24, Dec 24 Parts 9C-L and 30 $149.08), pinned `dbuddha/` HF repo SHAs, and the live Dec 24 check after Part 9C-L (`0` pods, $192.55 balance) |
| `ledger/hf_cards/` | 2 cards | Hugging Face `README.md` cards for the dataset and the model repository, ready to upload |

## Export to Weights & Biases

From the repository root, the exporter checks its 218 W&B run payloads locally, with no dependencies or credentials:

```sh
python3 experiments/marin_seed_noise/export_to_wandb.py --dry-run
```

It then mirrors the 202 Part 7 trajectories, 12 Part 6B SFT runs, and 4 summary tables to a W&B project. The run IDs are deterministic, so running it again does not create duplicate runs:

```sh
uv run --extra wandb wandb login
uv run --extra wandb python experiments/marin_seed_noise/export_to_wandb.py --project marin-seed-noise
```

## Hugging Face repositories

| Repo | Type | Pinned commit | Size | Contents |
|---|---|---|---:|---|
| [dbuddha/marin-seed-noise-evals](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) | Dataset | `251f71c358e3` | 3.6 GB | 688 compact per-question eval JSONs (Parts 4 to 7) plus 609 Part 9 outputs in `part9_ppl_vs_acc/` and 79 Part 9C-L outputs in `part9_llama_deletions/` (older pins: `eabe6d32` is kept as tag `pre-part9cl-eabe6d32`, and `89985faa` has the same files as `251f71c3`), Part 7 trajectories, and sketches |
| [dbuddha/marin-seed-noise-part7-ckpts](https://huggingface.co/dbuddha/marin-seed-noise-part7-ckpts) | Model | `e4a2a411a016` | 36.84 GB | 167 BF16 Llama checkpoints (`model.safetensors` + `config.json`) |
| [dbuddha/mariner-data](https://huggingface.co/datasets/dbuddha/mariner-data) | Dataset | `f403a1bd2805` | 0.03 GB | Apache-2.0 mirror of `Calvin-Xu/mariner-data@836a894770` (all swarm, `heldout`, `validation_3e18`, `ladder`, and `ladder_accuracy` CSVs match the Dec 18 `b8235fea` / arXiv `2612.28402` release) |
| [dbuddha/mariner-swarm-repeats](https://huggingface.co/dbuddha/mariner-swarm-repeats) | Model | `040127c2ae7b` | 29.2 GB | Apache-2.0 mirror of 30 `Calvin-Xu/mariner-swarm-*` proportional repeats |

## Analysis scripts

- DataDecide, Delphi GSM8K and MARINER eval selection (Parts 1 to 3): `extract.py`, `noise.py`, `fit.py`, `score.py`, `select_evals.py`, `swarm_select.py`, `check_swarm.py`, `gdsuite_noise.py`, `test_noise.py`
- Checks against the saved results and published data: `datadecide_accuracy_check.py` for DataDecide accuracy and all eight stopping policies from subject summaries, `p4_mbpp_sensitivity.py` for the 51-task variance split and all 18 MBPP tasks, `seed_power.py` for two-sample planning and `p31_decision_sensitivity.py` for observed widths and a hypothetical ladder step. The last script needs the Part 31 caches including d1024.
- Exploratory random effects, MDP stopping, Option C, and figures: `random_effects.py`, `stopping_mdp.py`, `delphi_wandb.py`, `error_analysis.py`, `claim_checks.py`, `transfer_checks.py`, `sd_interval.py`, `noise_table.py`, `make_figures.py`
- Parts 4 to 7, the Belay audit, and the Data Belay scan: `analyze_part4_calvin.py`, `analyze_part5_delphi.py`, `fit_delphi_blind.py`, `analyze_part6.py`, `analyze_part6b_cpu_hinted.py`, `analyze_part7.py`, `audit_belay_registry.py`, `data_belay_seeds.py`
- Parts 9 to 29 (accuracy against perplexity, hinted GSM8K, public repeats, two-stage baseline, MARINER surrogate and validation audits, sensitivity checks and tests): `ppl_vs_downstream.py`, `delphi_ppl_coupling.py`, `p9_*.py`, `analyze_p10.py`, `hinted_vs_math.py`, `delphi_seed_grid.py`, `analyze_p14*.py`, `size_transfer.py`, `analyze_p16.py`, `ladder_seed_signal.py`, `wandb_seed_groups.py`, `delphi_obe_seed.py`, `two_stage_baseline*.py`, `p24_analysis.py`, `p24_p28_group_sensitivity.py`, `p25_*.py`, `rl_seed_scan.py`, `p26_*.py`, `p27_*.py`, `p28_analysis.py`, `p28_posthoc.py`, `p29_older_swarm.py`, `p29_posthoc.py`, `test_analysis.py`
- Part 9C-L and the December 24 post hoc checks: `p9cl_analysis.py`, `p9cl_publish.py`, `p9cl_pooled_posthoc.py`, `ladder_q5_posthoc.py`, `p9_unc_macro_check.py` (Part 9 with the unweighted Uncheatable mean)
- Part 31 (Data Belay verdict stability and seed pairing, from public W&B): `p31_belay_checks.py`, then `p31_posthoc.py` for the post hoc checks, which reads the W&B cache that the first script writes to the git-ignored `local/p31/`, then `p31_addendum.py` for the December 25 addendum, which also pulls the d1024 runs once
- RunPod and HF utilities: `pin_and_mirror_hf.py`, `analyze_pilots.py`, `build_ledger.py`, `export_to_wandb.py`

## License

Apache-2.0, as in the repository [LICENSE](../../LICENSE). Third-party data and models keep their own licenses.

By Deepak Buddha.
