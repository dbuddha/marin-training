# Seed noise in Marin's small-scale data decisions

Marin chooses pretraining data by training small models on candidate recipes and keeping the one that scores best. A gap between two recipes only means something if it is larger than training-seed noise: the change in score you get by retraining the same recipe with a different random seed. I measured that noise on DataDecide, Marin's mixture swarms, the Delphi scaling ladder and 202 small models I trained, and used it to answer six questions about how Marin should compare recipes. This was my CS221 final project at Stanford (Autumn 2026).

The short version: an average of many evals picks the large-scale winner far more often than the single eval with the best signal-to-noise ratio (20 to 31 points of decision accuracy), and paired item-level error bars mistake seed noise for real differences on up to 87% of same-recipe pairs. The full write-up is [`notes/marin/final/final.pdf`](notes/marin/final/final.pdf).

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
└── notes/marin/
    ├── proposal/                    CS221 proposal (LaTeX and PDF)
    ├── progress/                    CS221 progress report
    └── final/                       final report, figures, video transcript
        └── video/                   slide deck, build tools and PDF/PPTX export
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
  RES --> REP["figures and p9_numbers.tex<br/>final report"]
  RES --> DECK["video deck"]
```

The GPU step only runs once. It writes compact per-question scores to Hugging Face, and everything after that runs on a laptop CPU. The JSON files in `results/` are committed, so you can rebuild the report's numbers and figures without downloading anything.

## Requirements

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). The core analysis needs numpy, scipy, pyarrow and matplotlib; `uv.lock` pins the exact versions.
- [tectonic](https://tectonic-typesetting.github.io/) to build the reports.
- Optional extras in `pyproject.toml`: `hub` (huggingface_hub and PyYAML, for downloading data and rebuilding the ledger), `wandb` (exporting runs to Weights & Biases) and `deck` (the PPTX export of the slides).
- Only for the GPU step: an NVIDIA H100 80 GB. `pod/setup_pod.sh` installs PyTorch, Transformers, vLLM, Marin's lm-evaluation-harness fork (`d5e3391f`) and OLMo-Eval (`b0cb464f`) on the pod; the upstream commits are pinned in `pod/manifest_pins.json`.

## Setup

```sh
git clone https://github.com/dbuddha/marin-training.git
cd marin-training
uv sync                  # core analysis
uv sync --extra hub      # add this if you want to download the source data
```

## Running it

Run the unit tests first. They take a few seconds and should end with `Ran 4 tests ... OK`.

```sh
cd experiments/marin_seed_noise
uv run python -m unittest discover -p 'test_*.py'
```

These three scripts work from the committed results alone. From `experiments/marin_seed_noise/`:

```sh
uv run python noise_table.py            # writes results/noise_table.json (appendix noise table)
uv run python make_figures.py           # writes the four figures to notes/marin/final/figures/
uv run python p9_numbers.py 98 '\$432'  # writes notes/marin/final/p9_numbers.tex (Q5 sentences)
```

Each one finishes in a few seconds, and `p9_numbers.tex` comes out the same as the committed file.

The other analysis scripts read source data from `experiments/marin_mixture_research/data/`, which is not in git. To fetch it from the repository root:

```sh
uv run python scripts/restore_mixture_data.py
uv run --extra hub hf download dbuddha/mariner-data --repo-type dataset \
  --revision e98087c1101e405bdb0b2265dd00a7493e6c02d2 \
  --local-dir experiments/marin_mixture_research/data/mariner-data
uv run --extra hub hf download dbuddha/marin-seed-noise-evals --repo-type dataset \
  --revision f42d3284f51be62d63637081b817d2f6d3b18121 \
  --local-dir experiments/marin_mixture_research/data/marin-seed-noise-evals
```

The restore script checks every file against its SHA-256 and pulls about 0.15 GB of DataDecide results. `mariner-data` is about 40 MB and `marin-seed-noise-evals` is 3.3 GB. The DataDecide per-question instances for `extract.py` come from `allenai/DataDecide-eval-instances` (revision `23f3b2e`), and the hinted GSM8K rollouts for `analyze_part6b_cpu_hinted.py` are not mirrored here. With the data in place, run any analysis script the same way, for example `uv run python analyze_part7.py`. Most print a short summary and rewrite their file in `results/`.

To build a report, run `make` in `notes/marin/final/`, `notes/marin/proposal/` or `notes/marin/progress/`. The PDF is written next to `main.tex`.

To view the slide deck:

```sh
cd notes/marin/final/video/site
python3 -m http.server 8710 --bind 127.0.0.1
```

Then open http://127.0.0.1:8710/. The arrow keys step through each slide's builds and F goes fullscreen. `notes/marin/final/video-transcript.pdf` is the script I read for the video, with a cue for each click.

## Data and models on Hugging Face

| Repository | Revision | Size | What it holds |
|---|---|---|---|
| [dbuddha/marin-seed-noise-evals](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) | `f42d3284f51b` | 3.3 GB | per-question eval outputs for Q2, Q5 and Q6 (`part9_ppl_vs_acc/` is Q5) |
| [dbuddha/marin-seed-noise-part7-ckpts](https://huggingface.co/dbuddha/marin-seed-noise-part7-ckpts) | `e4a2a411a016` | 36.8 GB | 167 BF16 checkpoints of the Q6 models |
| [dbuddha/mariner-data](https://huggingface.co/datasets/dbuddha/mariner-data) | `e98087c1101e` | 0.04 GB | mirror of `Calvin-Xu/mariner-data` (Apache-2.0) |
| [dbuddha/mariner-swarm-repeats](https://huggingface.co/dbuddha/mariner-swarm-repeats) | `040127c2ae7b` | 15.1 GB | mirror of 30 seed-repeat swarm models (Apache-2.0) |

Full revisions are in `experiments/marin_seed_noise/ledger/compute_ledger.json`. The upstream sources are `allenai/DataDecide-eval-instances`, `Calvin-Xu/mariner-data`, the Delphi checkpoints (`marin-community/delphi-*` and `rohithck/delphi-*`) and the Delphi runs in the `marin-community/marin` W&B project.

## Notes on the history

`protocol.md` and `results.md` cite commits by the IDs they had in my working repository. This repository was rebuilt from that history with unrelated files removed, so the IDs changed while the author and commit dates did not. `experiments/marin_seed_noise/commit-ids.md` lists the matching commit for each cited ID.
