# Seed noise in Marin's small-scale data decisions

Marin chooses pretraining data by training small models on candidate recipes and keeping the one that scores best. A gap between two recipes only means something if it is larger than training-seed noise: the change in score you get by retraining the same recipe with a different random seed. I measured that noise on DataDecide, Marin's mixture swarms, the Delphi scaling ladder and 202 small models I trained, and used it to answer six questions about how Marin should compare recipes. This was my CS221 final project at Stanford (Autumn 2026).

## What I found

1. Paired item-level error bars are right for two fixed checkpoints and wrong for two retrained recipes. On bits-per-byte scores they call 76% to 87% of same-recipe swarm pairs different. On swarm accuracy they call 20% to 33% different, against 2% to 11% for unpaired error bars.
2. When the target is the same average at the larger size, the eval with the highest signal-to-noise ratio loses 29 to 31 points of decision accuracy on the swarms, and the best single eval picked in hindsight gains at most 1.6. On a question-answering target the loss is 11 points. On DataDecide the gap is not firm: its interval reaches zero when the eval is re-picked inside the bootstrap.
3. On the swarms, seed noise explains only about 5 of the average's 19 points of error. The rest is transfer to a larger model trained on more tokens, with more data repetition and a different learning rate (exploratory, one step: Llama 160M/1.2B to 200M/6B).
4. On Marin's Llama swarm, small-size accuracy ordered more mixture pairs the same way as large-size accuracy than the byte-weighted seven-corpus Uncheatable perplexity average did (decision accuracy 0.71 against 0.57, preregistered; the protocol named the unweighted mean, which gives 0.58). Predictor and target use the same accuracy tasks, so part of the gap can come from that: with different task groups on each side it is 0.62 against 0.55, and the difference is not resolved. Follow-up tests on fresh mixtures with disjoint task groups (Parts 24 and 28) find no difference outside the preregistered interval on unit-weighted averages (-0.024 and -0.0025), while Part 24's Uncheatable comparison flips sign under equal task-group weighting (+0.046) or without the five `basic_skills` units (+0.074), and same-skill BPB beats accuracy under every weighting (-0.047 to -0.055).
5. A seed-calibrated threshold removed most DataDecide false calls, but one near-chance task (BoolQ) causes most of them. A fixed band of 0.018, set from 150M seed variance, does about as well. A 1% band does not.

## Which error bar for which comparison

| You are comparing | Use | Measured here |
|---|---|---|
| Two fixed checkpoints, to ship one | Paired item standard errors (standard practice, not my result) | |
| Two recipes that would be retrained, bits-per-byte score | Training-seed repeats. Not paired item errors | Paired errors call 76% to 87% of same-recipe pairs different (nominal 5%); clustered unpaired errors call 4% to 13% |
| Two recipes that would be retrained, accuracy | Training-seed repeats | Paired errors: 20% to 33%. Unpaired: 2% to 11% |
| A seed standard deviation from few runs | Say how few | 95% interval, normal scores: the true value can be 0.45 to 32 times the estimate with 2 runs, 0.52 to 6.3 with 3, 0.62 to 2.5 with 6, 0.69 to 1.8 with 10 |
| A small-size eval chosen to stand in for another skill | Score the skill you care about | In an exploratory check, the target's own tasks at the small size beat three picks from other task families by a wide margin |

All rows come from small models. Nothing here changes a current Marin gate.

## Where each number comes from

Run these from `experiments/marin_seed_noise/`. "Data" names the inputs listed under Running it.

| Result | Command | Output | Data |
|---|---|---|---|
| Paired false calls on the swarms (76% to 87%) | `uv run python analyze_part4_calvin.py ../marin_mixture_research/data/marin-seed-noise-evals/part4_calvin_10seed` | `results/part4_calvin_10seed.json` | seed-noise evals, mariner-data |
| Highest-SNR eval against the average, swarms | `uv run python swarm_select.py` | `results/swarm_selection.json` | mariner-data |
| The same on DataDecide | `uv run python select_evals.py` | `results/eval_selection.json` | DataDecide extract |
| Seed noise against transfer error, task weighting | `uv run python error_analysis.py` | `results/error_analysis.json` | mariner-data, DataDecide extract |
| BoolQ, fixed band, re-picked interval, code and math share, Q5 interval, Q6 range | `uv run python claim_checks.py` | `results/claim_checks.json` | DataDecide extract, mariner-data, restore script |
| Stopping policy | `uv run python stopping_mdp.py` | `results/stopping_mdp.json` | DataDecide extract |
| Perplexity against accuracy, DataDecide | `uv run python ppl_vs_downstream.py` | `results/ppl_vs_downstream.json` | DataDecide extract, restore script |
| Perplexity against accuracy, Marin Llama swarm (finding 4) | `uv run python p9_swarm.py results/p9_units.json` | `results/p9_swarm.json` | mariner-data |
| Swarm accuracy false calls, split task halves, task picks (exploratory) | `uv run python transfer_checks.py` | `results/transfer_checks.json` | mariner-data, seed-noise evals |
| Hinted GSM8K pilot on the Qwen3 swarm | `uv run python analyze_p10.py <pilot outputs>` | `results/p10_hinted_pilot.json` | pilot outputs (not published) |
| Interval for a standard deviation from few runs | `uv run python sd_interval.py` | `results/sd_interval.json` | none |
| Initialization against data order on Marin's stack, Calvin's 3e18 grid (exploratory) | `uv run python delphi_seed_grid.py` | `results/delphi_seed_grid.json` | public W&B |
| Initialization against data order | `uv run python analyze_part7.py` | `results/part7_controlled_pretrain.json` | seed-noise evals |
| Appendix noise table | `uv run python noise_table.py` | `results/noise_table.json` | none |
| Part 23: H100 port gate on Calvin's 3e18 seed grid. E1 failed (+0.117 BPB) from `rope_parameters` config loading in 280/290 checkpoints under transformers 4.57.5, passed after rescue (+0.0001); Gate R-C failed (+0.0074 BPB, about 7 seed SDs) and closed the port | `pod/p23/launch_p23.py` (GPU) | `results/p23_gate_e.json`, `results/p23_gate_r.json` | public W&B, Hugging Face checkpoints |
| Part 24: Llama 160M accuracy against BPB for ranking Qwen3 360M accuracy, 179 fresh mixtures. Preregistered unit-weighted D = -0.024 (-0.066 to 0.014, no difference outside the interval), same-skill BPB -0.055; post hoc equal-group weighting +0.046, without `basic_skills` +0.074, two-way mixture+group width 0.291 | `uv run python p24_analysis.py`, `uv run python p24_p28_group_sensitivity.py` | `results/p24_analysis.json`, `results/p24_p28_group_sensitivity.json` | mariner-data, `results/p24_units.json` |
| Part 25: public seed repeats from 8.6e18 to 4.7e19, rerun noise and same-size perplexity against accuracy. Uncheatable full-seed SD about 0.001 to 0.002 | `uv run python p25_seed_scan.py`, then `uv run python p25_zero_cost.py` | `results/p25_*.json` | public W&B, mariner-data, hinted-scaling-laws rollouts |
| Part 26: seed noise and MARINER's proposal. Seed noise moves the proposal by about 6% to 8% of the mixture mass: about 0.0004 BPB at the median and 0.72 to 1.09 seed SDs at the 95th percentile on Uncheatable. The preregistered point rule reads "repeats or a noise-aware fit" at 1.09 (interval 0.85 to 1.35); the post hoc reading is that single runs are enough at this swarm size | `uv run python p26_surrogate_noise.py gate <objective>`, `run`, then `summarize` | `results/p26_surrogate_noise.json` | mariner-data, `p26_fold_labels.csv` |
| Part 27: MARINER's 3e18 validation runs against Calvin's trainer-seed repeats. The released proposal beats all 27 baseline arms on Uncheatable and 29 of 30 on OBE Easy; most variants are not separated from it | `uv run python p27_validation_audit.py` | `results/p27_validation_audit.json` | mariner-data |
| Part 28: Qwen3 360M accuracy against BPB for ranking Llama 200M/6B accuracy, 188 fresh mixtures. D = -0.0025 (-0.041 to 0.039), no difference outside the interval, both near chance (0.531, 0.534); two-way width 0.184 | `uv run python p28_analysis.py`, `uv run python p24_p28_group_sensitivity.py` | `results/p28_analysis.json`, `results/p24_p28_group_sensitivity.json` | mariner-data, `results/p28_units.json` |
| Part 29 (provisional): Llama 160M accuracy against BPB on Calvin's older two-phase swarm (`ngd3dm2_qsplit240`, 238 mixtures). D = +0.047 (0.008 to 0.082), comparator at chance (0.495), rests on SciQ (0.007 without it) | `uv run python p29_older_swarm.py` | `results/p29_older_swarm.json` | public W&B, mariner-data |
| Part 30 (not run): seed noise near 1e19 on the PyTorch stack. A 300-step pilot reaches 238k tokens/s at best (`--compile`, micro-batch 32), so one 1e19 run of the 160m preset takes 10.6 H100-hours, above the 8-hour gate | `pod/p30/pilot.sh` on one H100 | `results/p30_pilot.json` | none |

## The six questions

| | Question | Analysis scripts | Main output |
|---|---|---|---|
| Q1 | Does one high-SNR eval pick the same winner as an average of evals? | `select_evals.py`, `swarm_select.py`, `check_swarm.py`, `gdsuite_noise.py`, `error_analysis.py` | `results/eval_selection.json`, `results/swarm_selection.json` |
| Q2 | How does seed noise compare with item-sampling error bars? | `analyze_part4_calvin.py`, `analyze_part5_delphi.py`, `random_effects.py`, `delphi_wandb.py` | `results/part4_calvin_10seed.json`, `results/random_effects.json` |
| Q3 | Does a seed-calibrated threshold or a compute law describe seed noise better? | `extract.py`, `noise.py`, `fit.py`, `score.py`, `fit_delphi_blind.py` | `results/datadecide.json`, `results/delphi_gsm8k.json`, `results/part5_delphi_11rung.json` |
| Q4 | Can buying extra seeds only for close calls cut errors at lower cost? | `stopping_mdp.py` | `results/stopping_mdp.json` |
| Q5 | Does the recipe with lower perplexity also win on accuracy? | `ppl_vs_downstream.py`, `delphi_ppl_coupling.py`, `p9_*.py`, `pod/p9/` | `results/ppl_vs_downstream.json`, `results/p9_swarm.json`, `results/p9_family.json` |
| Q6 | How much of seed noise comes from initialization and how much from data order? | `pod/train_part7.py`, `analyze_part7.py` | `results/part7_controlled_pretrain.json` |

All scripts and results are in `experiments/marin_seed_noise/`. In `protocol.md` and `results.md` the questions appear under their original part numbers: Q1 is Parts 2 and 3, Q2 is Parts 4 and 5, Q3 is the first DataDecide and Delphi analysis plus Part 5, Q4 is Option C, Q5 is Part 9 and Q6 is Part 7.

## How this relates to Marin

Checked on December 24, 2026 against public sources. This is an independent course and follow-up project, not Marin policy.

| Work | What I used | What I did not do |
|---|---|---|
| Calvin Xu's [mariner-data](https://huggingface.co/datasets/Calvin-Xu/mariner-data) ([arXiv:2612.28402](https://arxiv.org/abs/2612.28402); pinned `836a894`, upstream `b8235fea` Dec 18 keeps all swarm/`validation_3e18`/`ladder` CSVs unchanged) and mixture swarms | Bits-per-byte from the swarms and ladder, 10 proportional repeats per swarm, repeat checkpoints, `lib/mariner` refits under simulated seed noise (Part 26), and `validation_3e18` seed audit (Part 27) | Train new MARINER proposals on Marin's cluster or test other mixture surrogate families |
| [Levanter](https://github.com/marin-community/marin/blob/main/lib/levanter/src/levanter/main/train_lm.py) and Marin's [evaluation launcher](https://github.com/marin-community/marin/blob/main/experiments/evaluation/README.md) | The lm-eval fork commit that Levanter pins (`d5e3391f`) with the HF backend, seed metadata from W&B, and one H100 Levanter port gate cell (Part 23, which passed eval after a RoPE config fix and failed training Gate R-C by +0.0074 BPB) | Run Q6 multi-seed training grids on Marin's TPU/Levanter stack (my Q6 runs are PyTorch) or score through the current launcher. Some scoring uses my own batched scorer |
| [DataDecide](https://arxiv.org/abs/2504.11393) | Per-question eval instances, eval results and perplexity results for 24 recipes | Train DataDecide models or reproduce the paper's scaling-law baselines. The paper already studies likelihood proxies and ranking from one small size |
| [Paloma](https://arxiv.org/abs/2312.10523) | Raw `allenai/paloma` data and the Paloma-16 values in W&B | Match Marin's loader on every subset: my rescoring used `--no-reset-doc-attn`, and only 4 long-document subsets matched |
| [Delphi seed repeats](https://github.com/marin-community/marin/blob/main/docs/reproducibility/delphi-seed-repeats.md) | Checkpoints and W&B runs | Separate initialization from data order there: one trainer seed sets both |
| [Marin Belay](https://github.com/marin-community/marin/issues/9514) and [Data Belay](https://github.com/marin-community/marin/blob/main/experiments/data_belay/README.md) | CPU audit of the Belay v1 registry (`898b3c02`, Dec 7, 311 YAMLs) and public W&B Data Belay control scan (`data_belay_seeds.py`). Note open Dec 14 to 18 Data Belay PRs ([#13423](https://github.com/marin-community/marin/pull/13423) GB200 hardware-matched controls, [#13432](https://github.com/marin-community/marin/pull/13432) last-step judge, [#13658](https://github.com/marin-community/marin/pull/13658) GitHub code group) and a four-run, one-seed Mochi against Belay comparison at d2048 ([#13705](https://github.com/marin-community/marin/issues/13705)) and NVFP4 ([#13695](https://github.com/marin-community/marin/issues/13695)) | Run either loop. Data Belay already compares candidates against shared control seeds |
| Marin's [eval policy](https://github.com/marin-community/marin/issues/10197), with [changes proposed](https://github.com/marin-community/marin/issues/12156) | The idea of calling a tie from item standard errors | Test that policy. It compares fixed post-trained checkpoints for release, where item error bars can be the right ones. My false calls are about retrained recipes |

## Repository layout

```
.
├── pyproject.toml, uv.lock          Python environment for the CPU analysis
├── scripts/
│   └── restore_mixture_data.py      downloads the DataDecide results listed in the manifests
├── experiments/
│   ├── marin_seed_noise/            the study
│   │   ├── protocol.md              plans, each committed before its run
│   │   ├── results.md               every result, with the commit that fixed its plan
│   │   ├── commit-ids.md            maps commit IDs cited in those two files to this repo
│   │   ├── *.py                     CPU analysis scripts (table above) and test_noise.py
│   │   ├── forecasts/               blind forecasts, committed before GPU scoring
│   │   ├── results/                 JSON written by the analysis scripts
│   │   ├── ledger/                  runs, checkpoints, eval files, W&B sources, GPU billing
│   │   └── pod/                     GPU scoring and training scripts (RunPod H100)
│   │       └── p9/                  Q5 scoring runners and job queues
│   └── marin_mixture_research/
│       ├── *-manifest.json          file lists for restore_mixture_data.py
│       ├── sources/                 one Delphi parquet used in Q2
│       └── data/                    source data goes here (not in git)
└── notes/marin/final/video/         presentation slides
    ├── site/                        the deck (HTML, JS charts, fonts)
    ├── tools/                       data build, layout checks, PDF and PPTX export
    └── export/                      the deck as a PDF
```

## How it fits together

```mermaid
flowchart LR
  DD["DataDecide<br/>per-question results"] --> CPU
  SW["Marin swarms<br/>(mariner-data, swarm checkpoints)"] --> POD
  DP["Delphi checkpoints<br/>and W&B runs"] --> POD
  OWN["202 PyTorch models<br/>trained for Q6"] --> POD
  POD["GPU scoring and training<br/>pod/ on RunPod H100"] --> HF["Per-question outputs<br/>on Hugging Face"]
  SW --> CPU
  DP --> CPU
  HF --> CPU["CPU analysis<br/>experiments/marin_seed_noise/*.py"]
  CPU --> RES["results/*.json<br/>results.md"]
  RES --> FIG["figures and p9_numbers.tex"]
  RES --> DECK["slide deck<br/>(tools/build_data.py)"]
```

The GPU step only runs once. It writes compact per-question scores to Hugging Face, and everything after that runs on a laptop CPU. The JSON files in `results/` are committed, so you can rebuild the figures, the report numbers and the slide data without downloading anything.

## Requirements

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). The core analysis needs numpy, scipy, pyarrow and matplotlib; `uv.lock` pins the exact versions.
- Optional extras in `pyproject.toml`: `hub` (huggingface_hub and PyYAML, for downloading data and rebuilding the ledger), `wandb` (exporting runs to Weights & Biases) and `deck` (the PPTX export of the slides).
- Only for the GPU step: an NVIDIA H100 80 GB. `pod/setup_pod.sh` installs PyTorch, Transformers, vLLM, Marin's lm-evaluation-harness fork (`d5e3391f`) and OLMo-Eval (`b0cb464f`) on the pod; the upstream commits are pinned in `pod/setup_pod.sh`.

## Setup

```sh
git clone https://github.com/dbuddha/marin-training.git
cd marin-training
uv sync                  # core analysis
uv sync --extra hub      # add this if you want to download the source data
```

## Running it

Run the unit tests first. They take a few seconds and should end with `Ran 10 tests ... OK`.

```sh
cd experiments/marin_seed_noise
uv run python -m unittest discover -p 'test_*.py'
```

These three scripts work from the committed results alone. From `experiments/marin_seed_noise/`:

```sh
uv run python noise_table.py            # writes results/noise_table.json (appendix noise table)
uv run python make_figures.py           # writes four figures to notes/marin/final/figures/
uv run python p9_numbers.py 98 '\$432'  # writes notes/marin/final/p9_numbers.tex (Q5 sentences)
```

Each one finishes in a few seconds. The figures and `p9_numbers.tex` are build products and are not committed.

The other analysis scripts read source data from `experiments/marin_mixture_research/data/`, which is not in git. To fetch it from the repository root:

```sh
uv run python scripts/restore_mixture_data.py
uv run --extra hub hf download dbuddha/mariner-data --repo-type dataset \
  --revision f403a1bd28054cf26f178c587eb018461075921f \
  --local-dir experiments/marin_mixture_research/data/mariner-data
uv run --extra hub hf download dbuddha/marin-seed-noise-evals --repo-type dataset \
  --revision 89985faa3735c860a56eb2501b7f1c5f96fc036c \
  --local-dir experiments/marin_mixture_research/data/marin-seed-noise-evals
```

The restore script checks every file against its SHA-256 and pulls about 0.15 GB of DataDecide results. `mariner-data` is about 33 MB and `marin-seed-noise-evals` is 3.6 GB. With these three, the swarm, Delphi and Q6 analyses run.

Three inputs are separate:

- **GDsuite summaries**, for `gdsuite_noise.py`:

  ```sh
  uv run --extra hub hf download WillHeld/gdsuite-delphi-result summary.jsonl --repo-type dataset \
    --revision 23a2556 --local-dir experiments/marin_mixture_research/data/gdsuite-delphi-result
  ```

- **Hinted GSM8K rollouts**, for `analyze_part6b_cpu_hinted.py`. Their repository has no license, so fetch them from the source:

  ```sh
  d=experiments/marin_mixture_research/data/hinted-scaling-laws
  u=https://raw.githubusercontent.com/tatsu-lab/hinted-scaling-laws/c0490e5/data/results
  mkdir -p $d/rollouts
  for f in no_hint logit_mix mask; do curl -fL $u/rollouts/gsm8k__$f.csv -o $d/rollouts/gsm8k__$f.csv; done
  curl -fL $u/models.csv -o $d/models.csv
  ```

- **DataDecide extract**, for every script marked "DataDecide extract". It is not published. To rebuild it (123 GB of downloads):

  ```sh
  d=experiments/marin_mixture_research/data
  uv run --extra hub hf download allenai/DataDecide-eval-instances --repo-type dataset \
    --revision 23f3b2e --include 'models/*' --local-dir $d/datadecide-download
  mv $d/datadecide-download/models $d/datadecide-instances
  cd experiments/marin_seed_noise
  for f in ../marin_mixture_research/data/datadecide-instances/*.tar.gz; do
    uv run python extract.py $(basename $f .tar.gz) --common
    uv run python extract.py $(basename $f .tar.gz)
  done
  ```

  The `--common` files feed the selection and stopping analyses. The others feed `noise.py`, `fit.py` and `score.py`.

With the data in place, run any analysis script the same way. Most print a short summary and rewrite their file in `results/`. GPU scoring and training are not part of these steps.

The live HTML slides in `notes/marin/final/video/site/` were updated on December 24, 2026 to reflect the December 8 to 10 disjoint-task Q5/P1 results (Parts 24 and 28), Part 13's Marin TPU grid note, and updated H100 spend and hours. [`export/marin-seed-noise-video.pdf`](notes/marin/final/video/export/marin-seed-noise-video.pdf) still predates those edits and needs a Chrome re-export (`notes/marin/final/video/tools/build_pdf.sh`). Where any slide summarizes briefly, this page and `results.md` are authoritative. To view the live deck:

```sh
cd notes/marin/final/video/site
python3 -m http.server 8710 --bind 127.0.0.1
```

Then open http://127.0.0.1:8710/. The arrow keys step through each slide's builds and F goes fullscreen.

## Data and models on Hugging Face

| Repository | Revision | Size | What it holds |
|---|---|---|---|
| [dbuddha/marin-seed-noise-evals](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) | `89985faa3735` | 3.6 GB | per-question eval outputs for Q2, Q5 and Q6 (`part9_ppl_vs_acc/` and `part9_llama_deletions/` are Q5) |
| [dbuddha/marin-seed-noise-part7-ckpts](https://huggingface.co/dbuddha/marin-seed-noise-part7-ckpts) | `e4a2a411a016` | 36.8 GB | 167 BF16 checkpoints of the Q6 models |
| [dbuddha/mariner-data](https://huggingface.co/datasets/dbuddha/mariner-data) | `f403a1bd2805` | 0.03 GB | mirror of `Calvin-Xu/mariner-data` (Apache-2.0) |
| [dbuddha/mariner-swarm-repeats](https://huggingface.co/dbuddha/mariner-swarm-repeats) | `040127c2ae7b` | 29.2 GB | mirror of 30 seed-repeat swarm models (Apache-2.0) |

Full revisions are in `experiments/marin_seed_noise/ledger/compute_ledger.json`. The upstream sources are `allenai/DataDecide-eval-instances`, `Calvin-Xu/mariner-data`, the Delphi checkpoints (`marin-community/delphi-*` and `rohithck/delphi-*`) and the Delphi runs in the `marin-community/marin` W&B project.

## License

Apache-2.0 covers the code and my results. Third-party data and models keep their own licenses.

## Notes on the history

`protocol.md` and `results.md` cite commits by the IDs they had in my working repository. This repository was rebuilt from that history with unrelated files removed, so the IDs changed while the author and commit dates did not. `experiments/marin_seed_noise/commit-ids.md` lists the matching commit for each cited ID.
