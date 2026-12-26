"""Write paper/claims.tsv from reviewed numerical passages in the paper.

Each paragraph, caption and table row has a numerical signature. Editing a
number, including the sign of a contrast, requires checking its source again.
Run scripts/check_documents.py for numerical comparisons with saved results.
"""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / "experiments/marin_seed_noise"
NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e\d+)?(?:%|[MB](?![a-z]))?")


def clean(text):
    text = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?", " ", text)
    text = re.sub(r"\\(?:label|ref|cite\w*|includegraphics|url|bibliography\w*|section|subsection)\*?"
                  r"(?:\[[^\]]*\])?\{[^}]*\}", " ", text)
    text = re.sub(r"\\texttt\{[0-9a-f]{7,}\}", " ", text)
    text = re.sub(r"\\(?:vskip|hskip)\s*[-\d.]+in|\\setlength\{[^}]*\}\{[^}]*\}", " ", text)
    text = re.sub(r"\\(?:midrule|bottomrule|toprule|addlinespace|centering|small|newpage)\b", " ", text)
    text = re.sub(r"\\(?:textbf|texttt|emph|caption|path)\{([^{}]*)\}", r"\1", text)
    text = text.replace(r"\%", "%").replace(r"\_", "_").replace("~", " ").replace("$", "")
    text = re.sub(r"10\^(\d)\b", r"1e\1", text)
    text = re.sub(r"([\d.]+)\\times\s*10\^\{(\d+)\}", r"\1e\2", text)
    text = re.sub(r"(?<![\d.e])10\^\{(\d+)\}", r"1e\1", text)
    text = text.replace(r"\times", " × ").replace(r"\\", " ")
    return " ".join(text.split())


def passages(tex):
    body = tex[tex.index(r"\begin{abstract}"):tex.index(r"\end{document}")]
    body = re.sub(r"(?<!\\)%.*", "", body)
    for part in re.split(r"(\\begin\{(?:table|figure)\*?\}.*?\\end\{(?:table|figure)\*?\})", body, flags=re.S):
        if part.startswith((r"\begin{table", r"\begin{figure")):
            label = re.search(r"\\label\{(.*?)\}", part)[1]
            cap = re.search(r"\\caption\{(.*?)\}\s*\\label", part, re.S)[1]
            yield label, clean(cap)
            if label.startswith("tab:"):
                rows = part.split(r"\midrule", 1)[1].split(r"\bottomrule")[0]
                for row in rows.split(r"\\"):
                    if "&" in row:
                        yield label, clean(row)
        else:
            for para in re.split(r"\n\s*\n", part):
                yield "body", clean(para)


SOURCES = {
    "T1": "swarm_selection:3A.T1",
    "T2": "swarm_selection:3A.T2",
    "T3": "swarm_selection:3A.T3",
    "all_sw": "swarm_selection:3A_all_shared",
    "centers": "p27_posthoc:center_controls",
    "belay": "results.md:## Part 31: seed choice and seed pairing in Data Belay verdicts",
    "best": "results.md:- **Best-mixture view, November 26.**",
    "boolq": "claim_checks:q3_boolq",
    "boundary": "p31_decision_sensitivity:d512_decision_boundaries",
    "example": "p31_decision_sensitivity:d512_examples",
    "breadth": "results.md:  - Breadth sets a ceiling.",
    "clear": "results.md:- Target noise:",
    "cluster": "results.md:- **MT-MBPP item clustering (post hoc, after the planned item comparison).**",
    "cohort": "results.md:- The control tree split.",
    "critical": "p27_validation_audit:yardstick.all_rows",
    "p27_plan": "prereg/p27.md:## What is known before this file",
    "moe": "results.md:- The asartran arms are Marin's own schedule",
    "dense": "results.md:- Michael Ryan: with the sixth group included",
    "duplicates": "p27_validation_audit:sensitivity.S1_other_yardstick",
    "hardware": "p27_posthoc:cross_hardware",
    "d1024": "p31_addendum:d1024_pairing",
    "dd": "results.md:## Part 2: eval selection under seed noise",
    "dd1": "eval_selection:300M/k1",
    "dd150": "random_effects:datadecide.150M.macro_same_recipe_fpr",
    "dd1b": "random_effects:datadecide.1B.macro_same_recipe_fpr",
    "dd2": "eval_selection:300M/k3",
    "dd3": "eval_selection:150M/k1",
    "dd300": "random_effects:datadecide.300M.macro_same_recipe_fpr",
    "dd_acc": "datadecide_accuracy_check",
    "dd_gate": "datadecide_accuracy_check:gates",
    "deletions": "results.md:## Part 9C-L: single-bucket deletions on the Llama swarms",
    "delphi": "results.md:### 1. Delphi 11-rung Paloma and Uncheatable seed noise",
    "delphi0": "results.md:| `gsm8k/bpb` |",
    "delphi1": "results.md:| `hellaswag/gold_lpc` |",
    "delphi2": "results.md:| `arc_easy/gold_lpc` |",
    "delphi3": "results.md:| `arc_easy/acc_norm` |",
    "delphi4": "results.md:| `hellaswag/acc_norm` |",
    "design28": "p28_analysis:design",
    "design29": "p29_older_swarm:design",
    "dilution": "results.md:### Part 31 addendum",
    "direction": "p31_addendum:check_1a_belay_direction",
    "drift": "delphi_wandb:codebase_drift_audit",
    "error": "results.md:  - `160M/1.2B -> 200M/6B` OBE Easy",
    "families": "transfer_checks:q1_family_disjoint_picks",
    "family0": "results.md:| Calvin swarm recipe, `propvar_300m_6b_*` and two `regmix300m_6b*_trainer_seed_*` groups |",
    "family1": "results.md:| asartran `h100-schedab-d512-{harrier,main0}-s0..s2` |",
    "family2": "results.md:| Michael Ryan `curation-sysprompt30b_*` |",
    "family3": "results.md:| Delphi seeds 42 and 62746 (Rohith), pooled |",
    "fidelity": "results.md:- **Pilot Gate 1 (determinism):**",
    "fpr": "results.md:### 3. Crossed random-effects decomposition and paired vs unpaired FPR",
    "gate": "results.md:- **Calibrated threshold gate (separate from MDP, $c^2 = 2.69$ fit at 150M):**",
    "gates": "results.md:Gate thresholds, aggregate at 300M",
    "inventory": "p31_belay_checks:inventory",
    "judge": "third_party/marin_data_belay_317abff/judge.py",
    "known": "results.md:### 26.4 Second design: known truth",
    "ladder": "swarm_selection:3B",
    "limits": "p31_posthoc:check_1b_parts",
    "llm0": "part4_calvin_10seed:llama_160m_1p2b.obe_easy_aggregate",
    "llm1": "part4_calvin_10seed:llama_200m_6b.obe_easy_aggregate",
    "llm2": "part4_calvin_10seed:qwen3_360m_1p6b.obe_easy_aggregate",
    "macro": "p9_unc_macro_check:A_decision",
    "mbpp": "p4_mbpp_sensitivity",
    "mdp": "stopping_mdp",
    "model": "results.md:Model within each task $t$",
    "next": "p31_decision_sensitivity:ladder",
    "null": "p31_belay_checks:check_1a_null_rate",
    "null_split": "p31_posthoc:check_1a_same_tree_splits",
    "obe": "results.md:- Same-code seeds 42 and 62746, pooled",
    "observed": "p31_decision_sensitivity:relative_widths",
    "other": "results.md:- **Other rung pairs.**",
    "overlap": "results.md:- **Part 3.**",
    "p29post": "results.md:- Post hoc, not registered (`p29_posthoc.py`",
    "p4": "part4_calvin_10seed",
    "p5": "part5_delphi_11rung:fpr_11rung_3e18_to_1e22",
    "pair": "p31_belay_checks:check_2_pairing",
    "paloma": "part6_paloma_and_sft:part6a_raw_paloma16.calvin_10seed_long4",
    "params": "results.md:### 26.6 Where the noise enters the fit",
    "plan_dd": "protocol.md:## Part 2: eval selection under seed noise",
    "plan_delphi": "protocol.md:## Part 5: Full 11-rung Delphi seed ladder",
    "plan_fpr": "protocol.md:## Part 4: 10-seed per-question evaluation on Marin swarms",
    "plan_sw": "protocol.md:## Part 3: eval selection on Marin swarms",
    "pooled": "results.md:- Pooled deletion test",
    "power": "seed_power",
    "q24": "p24_analysis:final",
    "q28": "p28_analysis:final",
    "q29": "p29_older_swarm:final",
    "q5": "results.md:- **Parts 9, 24 and 28.**",
    "q9": "p9_swarm:A_decision",
    "rand": "random_effects:datadecide",
    "refit": "results.md:### 26.3 Result",
    "repeats": "results.md:## Part 4: 10-seed per-question evaluation on Marin swarms",
    "repick": "claim_checks:q1_datadecide_repicked_ci95",
    "retest": "p31_belay_checks:check_1c_own_seeds",
    "rho": "results.md:  - SNR at 160M against each task's own 200M/6B ranking",
    "sciq": "results.md:- **SciQ does not track itself.**",
    "sd_interval": "sd_interval",
    "seed_sd": "p25_pooled_seed_sd",
    "seeds": "results.md:- Delphi and Llama swarm repeats",
    "setup": "results.md:### 26.2 Setup",
    "sft": "part6_paloma_and_sft:part6b_12seed_sft_gen.benchmarks",
    "simulation": "p31_addendum:interval_widths",
    "slot": "results.md:### Part 7B50: Common Random Numbers & Slot-Replacement Coupling",
    "snr": "claim_checks:snr_filters",
    "split9": "transfer_checks:q5_disjoint_tasks",
    "splits": "transfer_checks:q1_task_halves",
    "subset": "p31_belay_checks:check_1b_subset_stability",
    "sw": "results.md:## Part 3: eval selection on Marin swarms",
    "sw_acc": "transfer_checks:q2_swarm_accuracy",
    "sw_fpr": "results.md:1. **Pairing items misses shifts shared by a task.**",
    "sw_noise": "swarm_selection:noise",
    "targets": "results.md:| HellaSwag log-prob (highest SNR) |",
    "tpu": "results.md:- Using the Part 31 convention,",
    "validation": "results.md:### 27.5 Comparisons",
    "yardstick": "results.md:### 27.3 Yardstick",
}

# Numbers in reading order, including intervals and signs.
REVIEWED = [
    ("5% 76% 87% 45 51 4% 13% 96.5% 97.2% 238 160M 200M 51% 53% 78% 82% 17 49 51", "sw_fpr sw snr"),
    ("4.2", "@miller2024 @marin2026evalpolicy @bethehand2026paired"),
    ("2 1.5B 32B", "@heineman2025"),
    ("76% 87% 51 5% 96.5% 97.2% 75.6% 200M 6B 160M 1.2B 29 31 25 17 49 51 0.1 3.8", "sw_fpr sw snr"),
    ("1e4 45 9 5", "@picard2021 @vanderwal2025"),
    ("5.1", "@heineman2025"),
    ("25 1B 1B 10", "@magnusson2025datadecide"),
    ("160M 1.2B 1.1e18 200M 6B 7.2e18 360M 1.6B 3e18 238 39 10", "plan_sw sw repeats"),
    ("51 30 88,592 0 51 0.0016 0.9986 0.9990", "plan_sw sw repeats fidelity"),
    ("24 150M 300M 1B 72 276 14,042", "dd dd_acc"),
    ("11 3e18 1e22 0 42 62746", "delphi p5"),
    ("1.96 2 2 5% 1 0.9 17 500 45", "@marin2026evalpolicy fpr cluster"),
    ("95% 2,000", "plan_dd plan_sw dd sw"),
    ("20 150M 24 1B", "plan_dd plan_sw dd sw"),
    ("2 2 2 2 2 2 2 2 2 2 2 2 1", "model"),
    ("4 3 2", "plan_dd plan_sw plan_fpr cluster"),
    ("300M 24 5% 72 45 17 11", "fpr p4 p5"),
    ("5% 17 42 62746", "fpr p4 p5"),
    ("160M 1.2B 45 51 13.3% 84.4%", "llm0"),
    ("200M 6B 45 51 4.4% 86.7%", "llm1"),
    ("360M 1.6B 45 51 6.7% 75.6%", "llm2"),
    ("300M 72 10 27.8% 81.9%", "dd300"),
    ("300M 72 10 30.6% 47.2%", "dd300"),
    ("11 27% 73%", "delphi0"),
    ("11 0% 64%", "delphi1"),
    ("11 18% 45%", "delphi2"),
    ("11 0% 18%", "delphi3"),
    ("11 0% 0%", "delphi4"),
    ("45 20 2 11% 20 33%", "sw_acc"),
    ("12 66 16 0% 15%", "sft"),
    ("51 38 39 34 45 84.4% 86.7% 75.6% 6 2 3 1.38 0.99 1.01 00", "p4 cluster"),
    ("96.5% 97.2% 1.96 1 0.71 0.965 0.74 0.972 73.3% 75.6% 0.012 0.051 1.08 2.60", "p4 sw_fpr"),
    ("96.7% 75.6% 34 45 3 45 69.4% 90.3% 72 150M 300M 1B 89% 100% 300M 8 11 7 11 5", "p4 fpr rand p5"),
    ("20 10 15 9 45 1 5 1 300M 0% 98% 47.2% 0% 24% 12 1.5B 500 8% 15% 66 16 0% 20% 94% 99%", "sw_acc rand p5 sft"),
    ("42% 22% 18% 500 18 37 39 34 6 1 1 45", "p4 cluster mbpp"),
    ("238 28,203 160M 1.2B 200M 6B 276 1B 150M", "sw dd"),
    ("0.811 0.520 -0.338 -0.243 0.599 0.784", "T1"),
    ("0.822 0.513 -0.354 -0.265 0.771", "T2"),
    ("0.776 0.529 -0.295 -0.197 0.665 0.747", "T3"),
    ("300M 1 0.822 0.570 -0.447 -0.048 0.819", "dd1"),
    ("300M 3 0.848 0.569 -0.472 -0.072 0.848", "dd2"),
    ("150M 1 0.797 0.600 -0.398 +0.030 0.786", "dd3"),
    ("300M", "dd sw"),
    ("29 31 25 160M 1.2B 200M 6B 22.8 0.520 0.811 24.0 0.513 0.822 0.529 0.776 24.7 280 238 8.1", "sw all_sw sw_noise"),
    ("300M 8.83 0.570 0.822 25.2 27.9 150M 300M -0.394 +0.012", "dd repick"),
    ("160M 0.601 1B 0.941 0.570 0.510 1B 20,929 200M 6B 0.883 0.523 0.518", "overlap targets clear breadth"),
    ("400 17 23 13 20 48 0.650 0.714 6.3 9 160M 200M 6B 0.571", "splits q9 sciq @heineman2025"),
    ("160M 200M 6B 2 5 8 49 32 17 0.809 0.799 0.773 0.1 3.8 0.811 51 160M 0.599 0.665 21 11", "snr sw"),
    ("51 160M 200M 6B 0.06 0.28 17 0.16", "rho"),
    ("18.9% 200M 6B 5.3% 13.6", "error"),
    ("1e18 8.6 7.2 95%", "seed_sd sw"),
    ("3 10 8.6 0.0009 27 0.0007 0.0012", "family0"),
    ("2 3 10 0.0014 4 0.0008 0.0040", "family1"),
    ("5 3 47 0.0014 10 0.0010 0.0025", "family2"),
    ("5 2 9 90 0.0008 5 0.0005 0.0019", "family3"),
    ("0.0009 0.0014 2.7 0.0015", "seed_sd moe dense"),
    ("0.001 0.002 0.002 6 17 80% 0.005 3 4 0.05 1e19 1.2e20 3.4e20 0.001 79.1%", "seed_sd power"),
    ("5.5 0.00434 75 13 2.95 4.73 3 6 3e18 0.00114 0.00412 77 5% 0.0032 0.0116 0.0018 0.0067", "obe power yardstick critical hardware"),
    ("2.69 150M 2 150M 300M 150M 300M 22 72 1 72 1B 0.919 0.886 0.852 1% 0.61 0.75 0.89 2 0.98 4 0.01755 150M 2 0.919", "gate gates boolq dd_gate"),
    ("0.02 300M 1.34 1.09% 7.13% 3.99% 1B -0.0038 +0.0312 55% 24 2.93 2%", "mdp"),
    ("95% 0.45 32 2 0.52 6.3 3 0.69 1.8 10", "sd_interval"),
    ("95% 9 9 0.579 0.571 360M", "q9 macro q5"),
    ("9 6B 48 0.714 0.571 +0.143 +0.040 +0.242", "q9"),
    ("9 6B 48 0.616 0.553 +0.064 -0.015 +0.149", "split9"),
    ("24 179 0.615 0.639 -0.024 -0.066 +0.014", "q24"),
    ("28 6B 188 0.531 0.534 -0.0025 -0.041 +0.039", "q28"),
    ("29 6B 238 0.542 0.495 +0.047 +0.008 +0.082", "q29"),
    ("9 20 400 500 2,000 24 28 3,432 14 177 0.0005 28 24 +0.046 0.001 0.088 29 70 +0.007 -0.031 +0.044", "q5 split9 q24 q28 q29 design28 design29 p29post"),
    ("9 2 1 1 11 11 5 39 160M 1 38 200M 6B +0.38 25 -0.03 26 20", "deletions pooled"),
    ("26 0.063 0.079 94% 0.10 0.33 0.40 95 1.09 0.85 1.35 0.72 0.67 0.47", "refit known"),
    ("3e18 27 27 27 29 30 10 18 24 29", "p27_plan validation duplicates"),
    ("5%", "fpr p4"),
    ("76% 87% 4% 13%", "p4"),
    ("20% 33% 2% 11%", "sw_acc"),
    ("0.28 0.65 0.99 0.63", "pair tpu"),
    ("0.52 6.3 3", "sd_interval"),
    ("27.8% 45.8%", "rand"),
    ("31 185 0.65 0.60 0.28 0.42 0.59 0.57 95% 1 0 2 3", "pair belay"),
    ("91 0.09 0.33 1.08 1 185 0.935 0.696", "pair d1024 observed"),
    ("20 2.0 16 2.9 7B 7 0.99 16 0.63 13", "slot tpu"),
    ("184 20% 5,005 10% 28 0 5", "subset"),
    ("25 31 0.70 0.89 0.87", "sw snr families"),
    ("7.2e18 1B 1e22 11 42 62746 0 8 11", "sw dd delphi p5"),
    ("10 45 20 0", "centers seeds repeats"),
    ("160M 1.2B 200M 6B", "sw"),
    ("20% 33% 8% 15% 1 0.9", "sw_acc sft @marin2026evalpolicy"),
    ("76% 87% 0.001 0.002 0.002 80% 6 17", "p4 power"),
    ("29 31 3.8", "sw snr"),
    ("10", "sw"),
    ("31", "belay"),
    ("5% 160M 200M 6B 17 18 1,024 1 12 1.5B", "paloma sft p4 mbpp"),
    ("150M 72 10 45.8% 90.3%", "dd150"),
    ("300M 72 10 27.8% 81.9%", "dd300"),
    ("1B 72 10 27.8% 69.4%", "dd1b"),
    ("150M 72 10 27.8% 41.7%", "dd150"),
    ("300M 72 10 30.6% 47.2%", "dd300"),
    ("1B 72 10 15.3% 25.0%", "dd1b"),
    ("45 51 42% 22% 18% 87% 87% 78%", "p4 cluster"),
    ("17 45 51 6 2 3 45 38 39 34 45", "p4 cluster"),
    ("18 45 51 6 1 1 45 37 39 34 45", "mbpp"),
    ("20 45 1 5 1 45 10 15 9 45", "sw_acc"),
    ("45 4 2.2% 0.0% 0.0% 84.4% 60.0% 66.7%", "paloma"),
    ("42 62746 11 3 11 8 11", "delphi0"),
    ("42 62746 11 0 11 7 11", "delphi1"),
    ("42 62746 11 2 11 5 11", "delphi2"),
    ("42 62746 11 0 11 2 11", "delphi3"),
    ("42 62746 11 0 11 0 11", "delphi4"),
    ("33 15 33 29 33", "delphi0"),
    ("33 0 33 8 33", "delphi3"),
    ("66 500 0 0 66 6 5 66", "sft"),
    ("16 66 500 0 0 66 10 7 66", "sft"),
    ("3e20 0 14 0.016 16 0.00343 0.00241 42 62746 0 50.6% 5 42 62746", "drift delphi plan_delphi"),
    ("97.5% 98.7% 17", "plan_fpr mbpp"),
    ("280 3 39 0.780 0.439 -0.385 -0.299 0.796 238 0.837 0.612 160M 360M 0.697 0.494 360M 200M 6B 95% -0.252 -0.172 -0.143 -0.080", "all_sw other sw"),
    ("160M 12 238 200M 6B 59 44 2 109", "best"),
    ("3e18 1e21 15 1e21 7 15", "ladder"),
    ("26 200", "setup refit params"),
    ("20% 1% 1% 2.5", "judge belay"),
    ("1,170 15 185 184 20% 176 50%", "inventory boundary"),
    ("0 2 10,000 4 2 3 1 2", "pair d1024"),
    ("185 91 95%", "pair d1024"),
    ("0.65 0.60 0.69 0.60 0.55 0.66 0.09 0.08 0.11 0.41 1.14 0.32 1.45", "pair d1024"),
    ("0.28 0.24 0.31 0.42 0.36 0.48 0.33 0.28 0.38 0.12 0.72 0.29 0.63", "pair d1024"),
    ("0.82 0.72 0.92 1.33 1.24 1.42 0.80 0.73 0.86 0.66 1.11 1.20 1.42", "pair d1024"),
    ("0.59 0.52 0.67 0.57 0.51 0.64 1.08 0.97 1.19 0.56 0.93 0.37 0.79", "pair d1024"),
    ("0.72 0.66 0.77 0.92 0.84 1.01 0.69 0.59 0.81 0.31 1.25 0.65 1.46", "pair d1024"),
    ("0.53 0.47 0.61 1.19 1.10 1.28 1.27 1.23 1.32 0.37 0.99 1.00 1.28", "pair d1024"),
    ("1 13 0.39 0.62 0.19 0.80 0.72 0.89", "pair"),
    ("420,420 15 3 6 3.1% 95% 0 6.9% 1.2% 1.2%", "null"),
    ("0 5 28 184 10% 5,005 23 22 13 0 2 3 5 0 24.7%", "subset retest"),
    ("9 14 0 8 1.15% 1.16% 0.002 0.012 0.33% 84", "cohort null_split"),
    ("0 1,680 15 +2.11% +2.47% -0.36 -0.76 +0.05", "direction dilution"),
    ("3 6 +0.36% +1.59% 1.88% 1.37%", "example"),
    ("25 184 10%", "boundary"),
    ("10% 15 1.19% 1.90%", "limits"),
    ("13 184", "boundary next"),
    ("200,000 0.28 0.65 95% 0.72 1.03 0.87 1.30 0.60 0.89 129 185 153 0.935 0.696", "simulation observed"),
]


def locate(key):
    if key.startswith("@"):
        path = HERE / "refs.bib"
        marker = "{" + key[1:] + ","
    else:
        name, _, marker = SOURCES[key].partition(":")
        if name.endswith((".md", ".py")):
            path = EXP / name
        else:
            path = EXP / "results" / f"{name}.json"
            value = json.loads(path.read_text())
            if marker:
                for part in marker.split("."):
                    value = value[part]
            return str(path.relative_to(ROOT)) + ("#" + marker if marker else "")
    if not marker:
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path.relative_to(ROOT))
    matches = [i for i, line in enumerate(path.read_text().splitlines(), 1)
               if (marker in line if key.startswith("@") else line.startswith(marker))]
    if len(matches) != 1:
        raise ValueError(f"{key}: expected one source for {marker!r}, found {matches}")
    return f"{path.relative_to(ROOT)}:{matches[0]}"


def main():
    source = (HERE / "main.tex").read_text()
    items = [(label, " ".join(NUM.findall(s)), s) for label, s in passages(source) if NUM.search(s)]
    rows = []
    for (label, found, text), (expected, refs) in zip(items, REVIEWED, strict=True):
        if found != expected:
            raise ValueError(f"Check the sources for {text[:80]!r}. Expected {expected}, got {found}")
        rows.append((label, found, " | ".join(locate(k) for k in refs.split()), text))
    with (HERE / "claims.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["location", "numbers", "sources", "passage"])
        writer.writerows(rows)
    print(f"{len(rows)} numerical passages match the reviewed values. All sources found.")


if __name__ == "__main__":
    main()
