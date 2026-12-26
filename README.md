# Seed noise in Marin's small-scale data decisions

Marin trains small models to compare pretraining recipes before spending more compute on a larger run. If I train the same recipe twice, how often does the score change enough to look like a win? I measured that on DataDecide, Marin's mixture swarms, the Delphi scaling ladder, public Data Belay runs and 202 small models I trained for this study. The project began as my Stanford CS221 final project (Autumn 2026).

[![Data](https://img.shields.io/badge/data-marin--seed--noise--evals-yellow)](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) [![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey)](LICENSE)

## What I found

1. On the 51-task OBE Easy average, an item-level test that pairs questions calls **76% to 87%** of same-recipe pairs different at a nominal 5%. The three swarms each have ten runs, so the 45 pairs overlap. I clustered 17 translations of the same problems after scoring. Including the original MBPP task in that cluster leaves the paired range unchanged.
2. On two targets across 238 sampled mixtures, choosing the one task with the highest signal-to-noise ratio (SNR) loses 29 to 31 points of decision accuracy against the full average. The best single task in hindsight falls short on those mixtures. With baselines and deletions included, it beats the average on OBE Easy. The loss is 25 points when the two halves use different task IDs but share some problems. On DataDecide the one-seed interval at 300M includes zero when I repeat the selection in each bootstrap draw (post hoc).
3. Between Llama 160M/1.2B and 200M/6B the OBE Easy ranking reverses on 18.9% of mixture pairs. A simulation that adds independent seed noise to a fixed ranking gives 5.3% (exploratory). Size, schedule and data repetition change together, so I cannot assign the remaining 13.6 points to any one of them.
4. On 48 Llama mixtures, small-size accuracy ranked large-size accuracy better than byte-weighted Uncheatable BPB did (0.714 against 0.571). The protocol named an unweighted mean, which gives 0.579. Predictor and target used the same accuracy tasks. Splitting the tasks gives 0.616 against 0.553 (difference +0.064, 95% interval −0.015 to +0.149, exploratory). Later preregistered tests on separate task groups give differences of −0.024 and −0.0025 (Parts 24 and 28). Both intervals include zero. Neither establishes equivalence.
5. Removing one data bucket changed accuracy by more than twice the estimated SD of the difference in 5 of 39 deletions at 160M and 1 of 38 at 200M/6B. Both miss the preregistered minimum of eight. In a post hoc comparison across three swarms, the 25 OBE Easy tasks that match the original candidate accuracy units track the changes better than the 26 math and code tasks. The two sets differ in both domain and overlap with the target.
6. On DataDecide at 300M, scaling an unpaired item threshold with seed variance from 150M cuts false calls from 22 of 72 to 1. Dropping BoolQ alone leaves 4 of 72 before scaling. A fixed band of 0.01755 gives 2 and a 1% relative band gives 45 (post hoc checks).
7. I rejudged 184 dense Data Belay arms at d512 against all 5,005 ways to choose six of 15 controls. Relative to controls 0 to 5, **28 arms change full verdict in over 10% of subsets and five change yes/no that often**. I used the original judge with a proxy for two missing knowledge scores. This preregistered test measures one rung. The subsets overlap, and seed, time and code differ between control cohorts.

## Which error bar for which comparison

| You are comparing | Use | Measured here |
|---|---|---|
| Two fixed checkpoints scored on the same questions | Paired item errors, with the independent problem as the unit | Conditional on the checkpoints and an appropriate sample of items |
| Two recipes to retrain, OBE Easy BPB | Repeat training seeds | Paired item errors call 76% to 87% different. Unpaired errors call 4% to 13% with the 17 translations clustered and 2% to 13% with original MBPP added |
| Two recipes to retrain, swarm accuracy | Repeat training seeds | On 20 accuracy units, paired item errors call 20% to 33% different and unpaired errors call 2% to 11% (exploratory) |
| A treatment and control trained at matched seeds | Estimate the variance of the matched difference, and check interval widths and coverage | At d512 and d768 the ratio to unpaired variance is 0.28 to 0.65 on Paloma, Uncheatable and commonsense. At d1024 the respective ratios are 0.09, 0.33 and 1.08 (post hoc). On the TPU grid the ratios are 0.99 for Paloma and 0.63 for Uncheatable (exploratory) |
| A seed standard deviation from few runs | Say how few | 95% interval, normal scores: the true value can be 0.45 to 32 times the estimate with 2 runs, 0.52 to 6.3 with 3, 0.62 to 2.5 with 6, 0.69 to 1.8 with 10 |
| A small-size eval chosen to stand in for another skill | Score the skill you care about | In an exploratory check, the target's own tasks at the small size beat three picks from other task families by a wide margin |

## Status and limits

The [results](experiments/marin_seed_noise/results.md) distinguish preregistered findings from exploratory and post hoc checks. Part 29 stays provisional. Part 30 stopped after the speed pilot exceeded the eight-hour limit. These runs cannot establish which score to use above the tested sizes or how many decisions would change on Marin's live ladder.

For planning, a 0.002 BPB gap needs **6 to 17 seeds per arm** at assumed SDs of 0.001 to 0.002. A 0.005 gap needs 3 to 4. These examples use 80% power, independent normal runs, equal variances and a two-sided pooled t test at 0.05. The appendix noise table uses a known-SD normal approximation instead.

## Documents

The course report keeps the title *Seed Noise and Eval Choice in Small-Scale Data Decisions*. The paper and the technical report share the title *Item-Level Error Bars Do Not Measure Training-Seed Noise in Small-Scale Data Decisions*. They cover the same study.

| Document | What it is | Read it when |
|---|---|---|
| [Paper](paper/main.pdf) ([source](paper/main.tex)) | The short argument in the ICML two-column format, including the appendix. | You want the main results and the evidence for them. |
| [Technical report](report/tech/main.pdf) ([source](report/tech/main.tex)) | The one-column record of the study through Part 31, including deviations, dropped plans and failed gates. | You want to check a number or see which tests failed. |
| [Course report](report/main.pdf) ([source](report/main.tex)) | My revised CS221 report in the original one-column ICLR format and section order. | You want the six questions in order. |

Both reports take the six questions in order, starting with eval choice (Q1). The paper leads with the error-bar result (Q2), as does the technical report’s abstract.

## Reproduce

### Requirements

- Python 3.12 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). The core analysis needs numpy, scipy, pyarrow and matplotlib; `uv.lock` pins the exact versions.
- Optional extras in `pyproject.toml`: `hub` (huggingface_hub and PyYAML, for downloading data and rebuilding the ledger), `wandb` (exporting runs to Weights & Biases) and `deck` (the PPTX export of the slides).
- Only for the GPU step: an NVIDIA H100 80 GB. `pod/setup_pod.sh` installs PyTorch, Transformers, vLLM, Marin's lm-evaluation-harness fork (`d5e3391f`) and OLMo-Eval (`b0cb464f`) on the pod; the upstream commits are pinned in `pod/setup_pod.sh`.

### Setup

```sh
git clone https://github.com/dbuddha/marin-training.git
cd marin-training
uv sync                  # core analysis
uv sync --extra hub      # add this if you want to download the source data
```

### Tests and the offline scripts

Run the unit tests first. They include checks of sample sizes and of the saved results used in the documents.

```sh
cd experiments/marin_seed_noise
uv run python -m unittest discover -p 'test_*.py'
```

The following scripts use the committed data. Run them from `experiments/marin_seed_noise/`.

```sh
uv run python noise_table.py            # writes results/noise_table.json (appendix noise table)
uv run python seed_power.py             # two-sided t-test planning examples
uv run python make_figures.py --documents  # five report figures and two shared paper PDFs
uv run python make_figures.py           # four local slide figures
uv run python p9_numbers.py 98 '\$432'  # writes notes/marin/final/p9_numbers.tex
```

The document figures are tracked. The slide figures and `p9_numbers.tex` are local build products. From the repository root, use the following commands to check the sources and rebuild the PDFs with Tectonic.

```sh
python3 report/make_claims.py
python3 paper/make_claims.py
uv run python scripts/check_documents.py
bash report/build.sh
bash report/tech/build.sh
bash paper/build.sh
```

### Source data

The other analysis scripts read source data from `experiments/marin_mixture_research/data/`, which is not in git. To fetch it from the repository root:

```sh
uv run python scripts/restore_mixture_data.py
uv run --extra hub hf download dbuddha/mariner-data --repo-type dataset \
  --revision f403a1bd28054cf26f178c587eb018461075921f \
  --local-dir experiments/marin_mixture_research/data/mariner-data
uv run --extra hub hf download dbuddha/marin-seed-noise-evals --repo-type dataset \
  --revision 251f71c358e30d6fc9b32f38f8d934e8173b4e8b \
  --local-dir experiments/marin_mixture_research/data/marin-seed-noise-evals
```

The restore script checks every file against its SHA-256 and pulls about 0.15 GB of DataDecide results. `mariner-data` is about 33 MB and `marin-seed-noise-evals` is 3.6 GB. With these three, the swarm, Delphi and Q6 analyses run.

To check DataDecide accuracy without the full per-question extract, use the four subject-level shards (about 0.7 GB) after running the restore script. MMLU uses `acc_per_char` averaged over questions. Taking the summary's `primary_metric` instead changes the scores. The script also replays all eight stopping policies and checks the baselines and bootstrap intervals against `stopping_mdp.json`.

```sh
d=experiments/marin_mixture_research/data/dd-subjects
uv run --extra hub hf download allenai/DataDecide-eval-results --repo-type dataset \
  --revision 9919b5a0e61e57a85021263918fa82d6ceaee038 \
  --include 'data/train-*.parquet' --local-dir "$d"
uv run python experiments/marin_seed_noise/datadecide_accuracy_check.py "$d"/data/train-*.parquet
```

Three other inputs are separate.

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

- **DataDecide extract**, for every script marked "DataDecide extract" in the [table below](#where-each-number-comes-from). It is not published. To rebuild it (123 GB of downloads):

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

### Slides

The live HTML [slides](notes/marin/final/video/site/) were updated on December 24, 2026. They now show the December 8 to 10 disjoint-task Q5/P1 results (Parts 24 and 28) and Part 13's Marin TPU grid note. They also show the updated H100 spend and hours. [`export/marin-seed-noise-video.pdf`](notes/marin/final/video/export/marin-seed-noise-video.pdf) still predates those edits and needs a Chrome re-export with the [PDF build script](notes/marin/final/video/tools/build_pdf.sh). Where a slide is brief, this page and `results.md` are authoritative. To view the live deck:

```sh
cd notes/marin/final/video/site
python3 -m http.server 8710 --bind 127.0.0.1
```

Then open http://127.0.0.1:8710/. The arrow keys step through each slide's builds and F goes fullscreen.

## Where each number comes from

Run these from `experiments/marin_seed_noise/`. "Data" names the inputs listed under [Source data](#source-data).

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
| Part 25: public seed repeats from 8.6e18 to 4.7e19, rerun noise and same-size perplexity against accuracy. Uncheatable full-seed SDs 0.0009 to 0.0014 across three families | `uv run python p25_seed_scan.py`, then `uv run python p25_zero_cost.py` | `results/p25_*.json` | public W&B, mariner-data, hinted-scaling-laws rollouts |
| Part 26: seed noise and MARINER's proposal. Seed noise moves the proposal by about 6% to 8% of the mixture mass: about 0.0004 BPB at the median and 0.72 to 1.09 seed SDs at the 95th percentile on Uncheatable. The preregistered point rule reads "repeats or a noise-aware fit" at 1.09 (interval 0.85 to 1.35); the post hoc reading is that single runs are enough at this swarm size | `uv run python p26_surrogate_noise.py gate <objective>`, `run`, then `summarize` | `results/p26_surrogate_noise.json` | mariner-data, `p26_fold_labels.csv` |
| Part 27: MARINER at 3e18 with fixed data seeds. After Holm correction the released proposal beats 27 of 27 baselines on Uncheatable and 29 of 30 on OBE Easy. Averaging the five same-seed pairs across TPU types leaves these counts unchanged | `uv run python p27_validation_audit.py` | `results/p27_validation_audit.json` | mariner-data |
| Part 28: Qwen3 360M accuracy against BPB for ranking Llama 200M/6B accuracy, 188 fresh mixtures. D = -0.0025 (-0.041 to 0.039), no difference outside the interval, both near chance (0.531, 0.534); two-way width 0.184 | `uv run python p28_analysis.py`, `uv run python p24_p28_group_sensitivity.py` | `results/p28_analysis.json`, `results/p24_p28_group_sensitivity.json` | mariner-data, `results/p28_units.json` |
| Part 29 (provisional): Llama 160M accuracy against BPB on Calvin's older two-phase swarm (`ngd3dm2_qsplit240`, 238 mixtures). D = +0.047 (0.008 to 0.082), comparator near chance (0.495), rests on SciQ (0.007 without it) | `uv run python p29_older_swarm.py` | `results/p29_older_swarm.json` | public W&B, mariner-data |
| Part 30 (not run): seed noise near 1e19 on the PyTorch stack. A 300-step pilot reaches 238k tokens/s at best (`--compile`, micro-batch 32), so one 1e19 run of the 160m preset takes 10.6 H100-hours, above the 8-hour gate | `pod/p30/pilot.sh` on one H100 | `results/p30_pilot.json` | none |
| Part 9C-L: single-bucket deletions on both Llama swarms. Underpowered at both sizes by the preregistered rule: 5 of 39 deletions (160M) and 1 of 38 (200M/6B) big on accuracy, against the 8 needed | `uv run python p9cl_analysis.py` | `results/p9cl_analysis.json` | mariner-data, `results/p9cl_units.json` |
| Part 31, Data Belay verdicts and pairing. At d512, 28 of 184 arms change verdict in over 10% of control subsets and five change yes/no that often. The first script caches public runs in `local/p31/` and the addendum fetches d1024. The post hoc checks include fixed harm limits, measured interval widths and a hypothetical next step with d768 held fixed | `uv run python p31_belay_checks.py`, then `uv run python p31_posthoc.py`, `uv run python p31_addendum.py` and `uv run python p31_decision_sensitivity.py` | `results/p31_*.json` | public W&B |
| Original MBPP in the cluster of translations and variance components for the 51-task mean (post hoc) | `uv run python p4_mbpp_sensitivity.py` | `results/p4_mbpp_sensitivity.json` | seed-noise evals and mariner-data |
| DataDecide example, thresholds, accuracy, perplexity contrasts and stopping rules (post hoc) | `uv run python datadecide_accuracy_check.py <four shards>` | `results/datadecide_accuracy_check.json` | DataDecide subject files and restore script |
| Part 27, SD ratios for the two mixtures with 20 matched data seeds (post hoc) | `uv run python p27_posthoc.py` | `results/p27_posthoc.json` under `center_controls` | mariner-data and saved W&B tags |
| Seed counts and relative sample sizes (planning) | `uv run python seed_power.py` | `results/seed_power.json` | committed results |
| Post hoc, December 24: the deletion test pooled over three swarms and split by OBE Easy task group (25 tasks matching the original candidate units, 26 math and code), and Calvin's ladder, which cannot test perplexity against accuracy above 7.2e18 (1e21 accuracy for 4 mixtures, so 6 pairs) | `uv run python p9cl_pooled_posthoc.py`, `uv run python ladder_q5_posthoc.py` | `results/p9cl_pooled_posthoc.json`, `results/ladder_q5_posthoc.json` | mariner-data |

Uncheatable BPB covers seven corpora. `mariner-data` weights them by bytes (Parts 3, 9, 9C-L, 24, 25.3, 27 and 28). Part 29 and the Part 27 seed grid apply those weights to W&B per-corpus values. The W&B macro weights corpora equally (Delphi, the TPU grid, public seed scans and Data Belay). The MoE comparison uses the dropless macro.

## The six questions

| | Question | Parts | Analysis scripts | Main output |
|---|---|---|---|---|
| Q1 | Does one high-SNR eval pick the same winner as an average of evals? | 2, 3 | `select_evals.py`, `swarm_select.py`, `check_swarm.py`, `gdsuite_noise.py`, `error_analysis.py` | `results/eval_selection.json`, `results/swarm_selection.json` |
| Q2 | How does seed noise compare with item-sampling error bars? | 4, 5 | `analyze_part4_calvin.py`, `analyze_part5_delphi.py`, `random_effects.py`, `delphi_wandb.py` | `results/part4_calvin_10seed.json`, `results/random_effects.json` |
| Q3 | Does a seed-calibrated threshold or a compute law describe seed noise better? | first DataDecide and Delphi analysis, 5 | `extract.py`, `noise.py`, `fit.py`, `score.py`, `fit_delphi_blind.py` | `results/datadecide.json`, `results/delphi_gsm8k.json`, `results/part5_delphi_11rung.json` |
| Q4 | Can buying extra seeds only for close calls cut errors at lower cost? | Option C | `stopping_mdp.py` | `results/stopping_mdp.json` |
| Q5 | Does the recipe with lower perplexity also win on accuracy? | 9, 9C-L | `ppl_vs_downstream.py`, `delphi_ppl_coupling.py`, `p9_*.py`, `p9cl_*.py`, `pod/p9/` | `results/ppl_vs_downstream.json`, `results/p9_swarm.json`, `results/p9_family.json`, `results/p9cl_analysis.json` |
| Q6 | How much of seed noise comes from initialization and how much from data order? | 7 | `pod/train_part7.py`, `analyze_part7.py` | `results/part7_controlled_pretrain.json` |

All scripts and results are in `experiments/marin_seed_noise/`. The plans and results in `protocol.md` and `results.md` name each question by its part number.

## Where things are

| To do this | Go here |
|---|---|
| Read the plans, amendments, exploratory checks and results | [protocol.md](experiments/marin_seed_noise/protocol.md), the [preregistrations](experiments/marin_seed_noise/prereg/), [results.md](experiments/marin_seed_noise/results.md), and [commit-ids.md](experiments/marin_seed_noise/commit-ids.md) for the commits that they cite |
| Rerun a CPU analysis or read its JSON output | [the study folder](experiments/marin_seed_noise/) and its `results/` |
| Check runs, checkpoints, eval files, W&B sources and GPU spend | [the ledger](experiments/marin_seed_noise/ledger/), described in the [study README](experiments/marin_seed_noise/README.md) |
| Rerun GPU scoring or training (RunPod H100) | [pod scripts](experiments/marin_seed_noise/pod/) |
| See or rebuild the slides | [deck](notes/marin/final/video/) |

```mermaid
flowchart LR
  DD["DataDecide<br/>per-question results"] -->|read by| CPU
  SW["Marin swarms<br/>(mariner-data, swarm checkpoints)"] -->|scored on| POD
  DP["Delphi checkpoints<br/>and W&B runs"] -->|scored on| POD
  OWN["202 PyTorch models<br/>trained for Q6"] -->|trained and scored on| POD
  POD["GPU scoring and training<br/>pod/ on RunPod H100"] -->|writes| HF["Per-question outputs<br/>on Hugging Face"]
  SW -->|read by| CPU
  DP -->|read by| CPU
  HF -->|read by| CPU["CPU analysis<br/>experiments/marin_seed_noise/*.py"]
  CPU -->|writes| RES["results/*.json<br/>results.md"]
  RES -->|builds| FIG["figures and p9_numbers.tex"]
  RES -->|builds| DECK["slide deck<br/>(tools/build_data.py)"]
```

The GPU step only runs once. It writes compact per-question scores to Hugging Face, and everything after that runs on a laptop CPU. The JSON files in `results/` are committed, so you can rebuild the figures, the report numbers and the slide data without downloading anything.

## Data and models on Hugging Face

| Repository | Revision | Size | What it holds |
|---|---|---|---|
| [dbuddha/marin-seed-noise-evals](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) | `251f71c358e3` | 3.6 GB | per-question eval outputs for Q2, Q5 and Q6 (`part9_ppl_vs_acc/` and `part9_llama_deletions/` are Q5) |
| [dbuddha/marin-seed-noise-part7-ckpts](https://huggingface.co/dbuddha/marin-seed-noise-part7-ckpts) | `e4a2a411a016` | 36.8 GB | 167 BF16 checkpoints of the Q6 models |
| [dbuddha/mariner-data](https://huggingface.co/datasets/dbuddha/mariner-data) | `f403a1bd2805` | 0.03 GB | mirror of `Calvin-Xu/mariner-data` (Apache-2.0) |
| [dbuddha/mariner-swarm-repeats](https://huggingface.co/dbuddha/mariner-swarm-repeats) | `040127c2ae7b` | 29.2 GB | mirror of 30 seed-repeat swarm models (Apache-2.0) |

The full revisions are in the [compute ledger](experiments/marin_seed_noise/ledger/compute_ledger.json). The older evals revision `eabe6d32` is kept as the tag `pre-part9cl-eabe6d32`. The upstream sources are `allenai/DataDecide-eval-instances`, `Calvin-Xu/mariner-data`, the Delphi checkpoints (`marin-community/delphi-*` and `rohithck/delphi-*`) and the Delphi runs in the `marin-community/marin` W&B project.

## How this relates to Marin

Marin's [data work](https://marin.community/blog/2026/09/11/marin-data-pipeline-overview/) uses small runs to help choose data for larger ones. This independent study asks how reliable those comparisons are. It does not set Marin policy. The [Data Belay workflow](https://github.com/marin-community/marin/blob/f5d4ef06295fd1e6ca5978988a6879c2e4c8a4bf/experiments/data_belay/README.md) also supports direct comparisons between two caches. Part 31 studies shared controls. A direct filter test would need its own matched runs.

| Work | What I used | What I did not do |
|---|---|---|
| Calvin Xu's [mariner-data](https://huggingface.co/datasets/Calvin-Xu/mariner-data) ([arXiv:2612.28402](https://arxiv.org/abs/2612.28402); pinned `836a894`, upstream `b8235fea` Dec 18 keeps all swarm/`validation_3e18`/`ladder` CSVs unchanged) and mixture swarms | Bits-per-byte from the swarms and ladder, 10 proportional repeats per swarm, repeat checkpoints, `lib/mariner` refits under simulated seed noise (Part 26), and `validation_3e18` seed audit (Part 27) | Train new MARINER proposals on Marin's cluster or test other mixture surrogate families |
| [Levanter](https://github.com/marin-community/marin/blob/main/lib/levanter/src/levanter/main/train_lm.py) and Marin's [evaluation launcher](https://github.com/marin-community/marin/blob/main/experiments/evaluation/README.md) | The lm-eval fork commit that Levanter pins (`d5e3391f`) with the HF backend, seed metadata from W&B, and one H100 Levanter port gate cell (Part 23, which passed eval after a RoPE config fix and failed training Gate R-C by +0.0074 BPB) | Run Q6 multi-seed training grids on Marin's TPU/Levanter stack (my Q6 runs are PyTorch) or score through the current launcher. Some scoring uses my own batched scorer |
| [DataDecide](https://arxiv.org/abs/2504.11393) | Per-question eval instances, eval results and perplexity results for 24 recipes | Train DataDecide models or reproduce the paper's scaling-law baselines. The paper already studies likelihood proxies and ranking from one small size |
| [Paloma](https://arxiv.org/abs/2312.10523) | Raw `allenai/paloma` data and the Paloma-16 values in W&B | Match Marin's loader on every subset: my rescoring used `--no-reset-doc-attn`, and only 4 long-document subsets matched |
| [Delphi seed repeats](https://github.com/marin-community/marin/blob/main/docs/reproducibility/delphi-seed-repeats.md) | Checkpoints and W&B runs | Separate initialization from data order there: one trainer seed sets both |
| [Marin Belay](https://github.com/marin-community/marin/issues/9514) and [Data Belay](https://github.com/marin-community/marin/issues/11582) | CPU audit of the Belay v1 registry (`898b3c02`, Dec 7, 311 YAMLs). Replay of the Data Belay judge (`317abff`) on public W&B runs, substituting answer BPB for two unavailable knowledge losses | Launch a ladder, judge actual promotions or compare a filter directly against its unfiltered source |
| Marin's [eval policy](https://github.com/marin-community/marin/issues/10197), with [changes proposed](https://github.com/marin-community/marin/issues/12156) | The idea of calling a tie from item standard errors | Test that policy. It compares fixed post-trained checkpoints for release, where item error bars can be the right ones. My false calls are about retrained recipes |

## Notes on the history

`protocol.md` and `results.md` cite commits by the IDs they had in my working repository. This repository was rebuilt from that history with unrelated files removed, so the IDs changed while the author and commit dates did not. `experiments/marin_seed_noise/commit-ids.md` lists the matching commit for each cited ID.

## License

Apache-2.0 covers the code and my results. Third-party data and models keep their own licenses.

By Deepak Buddha.
