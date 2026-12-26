# Seed noise in Marin's small-scale data decisions

Marin chooses pretraining data by training small models on candidate recipes and keeping the one that scores best. A gap between two recipes means something only if it is larger than training-seed noise. That noise is the change in score that you get when you retrain the same recipe with a different random seed. I measured that noise on DataDecide, Marin's mixture swarms, the Delphi scaling ladder and 202 small models that I trained. Then I used it to answer six questions about how Marin should compare recipes. This was my CS221 final project at Stanford (Autumn 2026).

[![Data](https://img.shields.io/badge/data-marin--seed--noise--evals-yellow)](https://huggingface.co/datasets/dbuddha/marin-seed-noise-evals) [![License](https://img.shields.io/badge/license-Apache--2.0-lightgrey)](LICENSE)

## What I found

1. Paired item-level error bars are right for two fixed checkpoints and wrong for two retrained recipes. On bits-per-byte scores they call 76% to 87% of same-recipe swarm pairs different. On swarm accuracy they call 20% to 33% different, against 2% to 11% for unpaired error bars.
2. When the target is the same average at the larger size, the eval with the highest signal-to-noise ratio loses 29 to 31 points of decision accuracy on the swarms, and the best single eval picked in hindsight still falls short of the average (0.784 and 0.771 against 0.811 and 0.822). With disjoint task halves the loss is 25 points. On a question-answering target of 20 accuracy units (48 mixtures), the highest-SNR unit, CoQA, loses 6.3 points (0.650 against 0.714). On DataDecide the gap is not firm: its interval reaches zero when the eval is re-picked inside the bootstrap.
3. On the swarms, seed noise explains only about 5 of the average's 19 points of error. The rest is transfer to a larger model trained on more tokens, with more data repetition and a different learning rate (exploratory, one step: Llama 160M/1.2B to 200M/6B).
4. On Marin's Llama swarm, small-size accuracy ordered more mixture pairs the same way as large-size accuracy than the byte-weighted seven-corpus Uncheatable perplexity average did (decision accuracy 0.71 against 0.57, preregistered; the protocol named the unweighted mean, which gives 0.58). Predictor and target use the same accuracy tasks, so part of the gap can come from that: with different task groups on each side it is 0.62 against 0.55, and the difference is not resolved. Follow-up tests on fresh mixtures with disjoint task groups (Parts 24 and 28) find no difference outside the preregistered interval on unit-weighted averages (-0.024 and -0.0025), while Part 24's Uncheatable comparison flips sign under equal task-group weighting (+0.046) or without the five `basic_skills` units (+0.074), and same-skill BPB beats accuracy under every weighting (-0.047 to -0.055).
5. On both Llama swarms, removing one data bucket at a time (Part 9C-L, December 24) moved accuracy beyond the 2 sd noise threshold in 5 of 39 deletions at 160M and in 1 of 38 at 200M/6B. So both sizes are underpowered by the preregistered rule, which needs at least 8. Pooled with the Qwen3 swarm (post hoc), OBE Easy BPB (an average over 51 tasks) tracks the accuracy change and Uncheatable does not. But OBE Easy shares 25 of its 51 tasks with the accuracy units, and the signal comes from those shared tasks, where it may be seed noise on the same items. Whether corpus perplexity is enough to choose mixtures for downstream accuracy (P1 in `results.md`) is still open.
6. A seed-calibrated threshold removed most DataDecide false calls, but one near-chance task (BoolQ) causes most of them. A fixed band of 0.018, set from 150M seed variance, does about as well. A 1% band does not.
7. On Marin's public Data Belay runs (Part 31, preregistered), a treatment minus control difference at matched seeds has 0.28 to 0.65 of the unpaired variance on Paloma, Uncheatable and commonsense at d512 and d768, with mixed results on math, code and knowledge. The label is "pairing as run", since the controls' code tree is not public. Over the 5,005 subsets of 6 of the 15 d512 control seeds, 28 of 184 arms change their verdict in more than 10% of subsets ("verdicts depend on which control seeds ran"), but only 5 (2.7%) change between yes and no. The controls ran from two code trees, and the math group of the later seeds is 1.15% worse (descriptive). Post hoc (December 25): arms trained on the later trees do not show that shift, so a tree effect on all runs is not shown to be its cause. At d1024 commonsense does not gain from pairing (R 1.08; Paloma 0.09, Uncheatable 0.33), so only Paloma and Uncheatable gain at all three rungs. R is a variance ratio: with 3 matched seeds a paired interval is 0.72 to 1.03 times the Welch width, and 0.60 to 0.89 times with 6.

## Which error bar for which comparison

| You are comparing | Use | Measured here |
|---|---|---|
| Two fixed checkpoints, to ship one | Paired item standard errors (standard practice, not my result) | |
| Two recipes that would be retrained, bits-per-byte score | Training-seed repeats. Not paired item errors | Paired errors call 76% to 87% of same-recipe pairs different (nominal 5%); clustered unpaired errors call 4% to 13% |
| Two recipes that would be retrained, accuracy | Training-seed repeats | Paired errors: 20% to 33%. Unpaired: 2% to 11% |
| A variant and its control trained at matched seeds | Training-seed repeats, paired over seeds only where pairing was measured in that setup | Data Belay (Part 31): the matched difference has 0.28 to 0.65 of the unpaired variance on Paloma, Uncheatable and commonsense at d512 and d768; at d1024 commonsense does not gain, so only Paloma and Uncheatable gain at all three rungs (post hoc). On Calvin's TPU grid pairing gave no gain (ratio 1.01, Part 13) |
| A seed standard deviation from few runs | Say how few | 95% interval, normal scores: the true value can be 0.45 to 32 times the estimate with 2 runs, 0.52 to 6.3 with 3, 0.62 to 2.5 with 6, 0.69 to 1.8 with 10 |
| A small-size eval chosen to stand in for another skill | Score the skill you care about | In an exploratory check, the target's own tasks at the small size beat three picks from other task families by a wide margin |

## Status and limits

All rows of the table above come from small models, and nothing here changes a current Marin gate. Part 29 is provisional, and Part 30 (seed noise near 1e19) was not run because its speed pilot failed the 8-hour gate. A second audit of Part 9 and Part 9C-L on December 24 had 12 findings and found no wrong numbers. The labels and disclosures that it asked for are now in the [results](experiments/marin_seed_noise/results.md), which give each result with its preregistered, exploratory or post hoc label.

## Documents

There are three write-ups of this study. They give the same numbers and differ in length and order.

| Document | What it is | Read it when |
|---|---|---|
| [Paper](paper/main.pdf) ([source](paper/main.tex)) | The short argument, in two columns. It leads with the error-bar result, then the test of one high-SNR eval against the average. | You want the main results and the evidence for them. |
| [Technical report](report/tech/main.pdf) ([source](report/tech/main.tex)) | The complete record: Parts 1 to 31, each with its plan, numbers, deviations and failed gates. It has the paper's title and the same main results. | You want to check a number, or to see what did not work. |
| [Course report](report/main.pdf) ([source](report/main.tex)) | My CS221 final report, revised in December 2026. It keeps the title, the format and the section order of the graded version, and it follows the six questions in order. | You want the six questions one by one. |

The course report starts with eval choice because that is its first question (Q1). The paper and the technical report start with the error bars, which is the paper's main result.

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

Run the unit tests first. They take a few seconds and end with `Ran 10 tests ... OK` (checked on December 24, 2026).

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
| Part 25: public seed repeats from 8.6e18 to 4.7e19, rerun noise and same-size perplexity against accuracy. Uncheatable full-seed SD about 0.001 to 0.002 | `uv run python p25_seed_scan.py`, then `uv run python p25_zero_cost.py` | `results/p25_*.json` | public W&B, mariner-data, hinted-scaling-laws rollouts |
| Part 26: seed noise and MARINER's proposal. Seed noise moves the proposal by about 6% to 8% of the mixture mass: about 0.0004 BPB at the median and 0.72 to 1.09 seed SDs at the 95th percentile on Uncheatable. The preregistered point rule reads "repeats or a noise-aware fit" at 1.09 (interval 0.85 to 1.35); the post hoc reading is that single runs are enough at this swarm size | `uv run python p26_surrogate_noise.py gate <objective>`, `run`, then `summarize` | `results/p26_surrogate_noise.json` | mariner-data, `p26_fold_labels.csv` |
| Part 27: MARINER's 3e18 validation runs against Calvin's trainer-seed repeats. The released proposal beats all 27 baseline arms on Uncheatable and 29 of 30 on OBE Easy; most variants are not separated from it | `uv run python p27_validation_audit.py` | `results/p27_validation_audit.json` | mariner-data |
| Part 28: Qwen3 360M accuracy against BPB for ranking Llama 200M/6B accuracy, 188 fresh mixtures. D = -0.0025 (-0.041 to 0.039), no difference outside the interval, both near chance (0.531, 0.534); two-way width 0.184 | `uv run python p28_analysis.py`, `uv run python p24_p28_group_sensitivity.py` | `results/p28_analysis.json`, `results/p24_p28_group_sensitivity.json` | mariner-data, `results/p28_units.json` |
| Part 29 (provisional): Llama 160M accuracy against BPB on Calvin's older two-phase swarm (`ngd3dm2_qsplit240`, 238 mixtures). D = +0.047 (0.008 to 0.082), comparator at chance (0.495), rests on SciQ (0.007 without it) | `uv run python p29_older_swarm.py` | `results/p29_older_swarm.json` | public W&B, mariner-data |
| Part 30 (not run): seed noise near 1e19 on the PyTorch stack. A 300-step pilot reaches 238k tokens/s at best (`--compile`, micro-batch 32), so one 1e19 run of the 160m preset takes 10.6 H100-hours, above the 8-hour gate | `pod/p30/pilot.sh` on one H100 | `results/p30_pilot.json` | none |
| Part 9C-L: single-bucket deletions on both Llama swarms. Underpowered at both sizes by the preregistered rule: 5 of 39 deletions (160M) and 1 of 38 (200M/6B) big on accuracy, against the 8 needed | `uv run python p9cl_analysis.py` | `results/p9cl_analysis.json` | mariner-data, `results/p9cl_units.json` |
| Part 31: Data Belay verdict stability and seed pairing, judged with Belay's unchanged `judge.py` (copied in `third_party/marin_data_belay_317abff/`). 28 of 184 d512 arms change verdict in more than 10% of control subsets, 5 at the yes/no level; matched-seed variance ratio 0.28 to 0.65 on Paloma, Uncheatable and commonsense. The first script pulls the runs once (anonymous GraphQL, cached in the git-ignored `local/p31/`) and takes about 54 minutes on 8 CPUs (`--workers`); the second holds the post hoc checks and reads that cache; the third is the December 25 addendum (the control shift in arms, d1024 pairing, interval widths), which pulls the d1024 runs once | `uv run python p31_belay_checks.py`, then `uv run python p31_posthoc.py`, then `uv run python p31_addendum.py` | `results/p31_belay_checks.json`, `results/p31_posthoc.json`, `results/p31_addendum.json` | public W&B |
| Post hoc, December 24: the deletion test pooled over three swarms and split by OBE Easy task group (25 tasks shared with the accuracy units, 26 math and code), and Calvin's ladder, which cannot test perplexity against accuracy above 7.2e18 (1e21 accuracy for 4 mixtures, so 6 pairs) | `uv run python p9cl_pooled_posthoc.py`, `uv run python ladder_q5_posthoc.py` | `results/p9cl_pooled_posthoc.json`, `results/ladder_q5_posthoc.json` | mariner-data |

"Uncheatable" has two definitions, set by the source. Values from mariner-data (Parts 3, 9, 9C-L, 24, 25.3, 27 and 28) are Calvin's byte-weighted aggregate of the 7 corpora. Values from Marin's W&B key `eval/uncheatable_eval/macro_bpb` (the Delphi rows and Parts 18, 20, 23, 25.1 and 25.2) are the unweighted mean of the 7. Part 29 and the Part 27 seed grid apply the byte weights to the W&B per-corpus values.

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
| Read each plan, committed before its run (Part 30 has none), and each result | [protocol.md](experiments/marin_seed_noise/protocol.md), the [preregistrations](experiments/marin_seed_noise/prereg/), [results.md](experiments/marin_seed_noise/results.md), and [commit-ids.md](experiments/marin_seed_noise/commit-ids.md) for the commits that they cite |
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

I checked this against public sources on December 24, 2026. This is an independent course and follow-up project, and it does not state Marin policy.

| Work | What I used | What I did not do |
|---|---|---|
| Calvin Xu's [mariner-data](https://huggingface.co/datasets/Calvin-Xu/mariner-data) ([arXiv:2612.28402](https://arxiv.org/abs/2612.28402); pinned `836a894`, upstream `b8235fea` Dec 18 keeps all swarm/`validation_3e18`/`ladder` CSVs unchanged) and mixture swarms | Bits-per-byte from the swarms and ladder, 10 proportional repeats per swarm, repeat checkpoints, `lib/mariner` refits under simulated seed noise (Part 26), and `validation_3e18` seed audit (Part 27) | Train new MARINER proposals on Marin's cluster or test other mixture surrogate families |
| [Levanter](https://github.com/marin-community/marin/blob/main/lib/levanter/src/levanter/main/train_lm.py) and Marin's [evaluation launcher](https://github.com/marin-community/marin/blob/main/experiments/evaluation/README.md) | The lm-eval fork commit that Levanter pins (`d5e3391f`) with the HF backend, seed metadata from W&B, and one H100 Levanter port gate cell (Part 23, which passed eval after a RoPE config fix and failed training Gate R-C by +0.0074 BPB) | Run Q6 multi-seed training grids on Marin's TPU/Levanter stack (my Q6 runs are PyTorch) or score through the current launcher. Some scoring uses my own batched scorer |
| [DataDecide](https://arxiv.org/abs/2504.11393) | Per-question eval instances, eval results and perplexity results for 24 recipes | Train DataDecide models or reproduce the paper's scaling-law baselines. The paper already studies likelihood proxies and ranking from one small size |
| [Paloma](https://arxiv.org/abs/2312.10523) | Raw `allenai/paloma` data and the Paloma-16 values in W&B | Match Marin's loader on every subset: my rescoring used `--no-reset-doc-attn`, and only 4 long-document subsets matched |
| [Delphi seed repeats](https://github.com/marin-community/marin/blob/main/docs/reproducibility/delphi-seed-repeats.md) | Checkpoints and W&B runs | Separate initialization from data order there: one trainer seed sets both |
| [Marin Belay](https://github.com/marin-community/marin/issues/9514) and [Data Belay](https://github.com/marin-community/marin/blob/main/experiments/data_belay/README.md) | CPU audit of the Belay v1 registry (`898b3c02`, Dec 7, 311 YAMLs) and public W&B Data Belay control scan (`data_belay_seeds.py`). Note open Dec 14 to 18 Data Belay PRs ([#13423](https://github.com/marin-community/marin/pull/13423) GB200 hardware-matched controls, [#13432](https://github.com/marin-community/marin/pull/13432) last-step judge, [#13658](https://github.com/marin-community/marin/pull/13658) GitHub code group) and a four-run, one-seed Mochi against Belay comparison at d2048 ([#13705](https://github.com/marin-community/marin/issues/13705)) and NVFP4 ([#13695](https://github.com/marin-community/marin/issues/13695)) | Run either loop. Data Belay already compares candidates against shared control seeds |
| Marin's [eval policy](https://github.com/marin-community/marin/issues/10197), with [changes proposed](https://github.com/marin-community/marin/issues/12156) | The idea of calling a tie from item standard errors | Test that policy. It compares fixed post-trained checkpoints for release, where item error bars can be the right ones. My false calls are about retrained recipes |

## Notes on the history

`protocol.md` and `results.md` cite commits by the IDs they had in my working repository. This repository was rebuilt from that history with unrelated files removed, so the IDs changed while the author and commit dates did not. `experiments/marin_seed_noise/commit-ids.md` lists the matching commit for each cited ID.

## License

Apache-2.0 covers the code and my results. Third-party data and models keep their own licenses.

By Deepak Buddha.
