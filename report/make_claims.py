"""Build report/claims.tsv and check each entry against its source.

Text sources: the anchor must occur in the file (hard error if not); the
ledger records its line. JSON sources: the key must exist (hard error), and
the value is compared with the numbers as written (warning if none matches,
since derived and sign-flipped rows miss by design). Coverage: numbers in
main.tex that appear in no row are listed as warnings.
Run from the repo root: python3 report/make_claims.py
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SN = "experiments/marin_seed_noise/"
RM = SN + "results.md"
PR = SN + "protocol.md"
R = SN + "results/"
LEDGER = SN + "ledger/compute_ledger.json"

# (location in main.tex, number as written, source file, anchor text or json:key.path, note)
C = [
    # Abstract and Table 1
    ("abstract", "202 models", RM, "`202` H100 runs", ""),
    ("abstract; tab:questions Q1", "29 to 31 points; 25 to 28 at 300M", RM, "| 300M | 1 | 0.822 | 0.570 |",
     "derived: swarms 0.811-0.520=29.1 to 0.822-0.513=30.9 (Part 3 T1 and T2); "
     "DataDecide 300M 0.822-0.570=25.2 to 0.848-0.569=27.9 (Part 2)"),
    ("sec:q1", "0.439; 0.780; 0.796 on 280 mixtures", R + "swarm_selection.json", "json:3A_all_shared.T1.accuracy.R4", "T1 R2, R1, R4"),
    ("abstract; tab:questions Q1; sec:q1", "25 points on T3, 23 or 13 on the random splits", R + "transfer_checks.json",
     "json:q1_task_halves.without_mbpp_translations.gap",
     "13 = 0.132 (this key); 23 = q1_task_halves.all.gap; 25 = 0.776-0.529 (results.md T3 row)"),
    ("abstract; tab:questions Q2", "76% to 87%", RM, "the clustered paired rule calls 34 to 39 different (75.6% to 86.7%)", ""),
    ("abstract; sec:q3", "30.6% to 1.4%", RM, "from `22/72 = 30.6%` (unpaired item SE) to `1/72 = 1.4%`", ""),
    ("abstract; sec:q3", "three preregistered tests", RM, "**No usable compute law.**",
     "DataDecide, Delphi GSM8K, blind forecasts (Part 5)"),
    ("abstract; sec:q5", "no difference outside the interval", R + "p24_analysis.json", "json:final.D_primary.label", ""),
    ("abstract; sec:q5", "no difference outside the interval", R + "p28_analysis.json", "json:final.D_primary.label", ""),
    ("abstract; sec:q5", "rests on one task", RM, "The comparator is near chance and the label rests on one task (SciQ, post hoc)", ""),
    ("abstract; tab:questions Q1; sec:q1", "300M re-picked interval -0.394 to +0.012", R + "claim_checks.json",
     "json:q1_datadecide_repicked_ci95", "post hoc; -0.394 to +0.012"),
    ("tab:questions Q2", "0.05 to 4.1", RM, "| HumanEval bits per byte | 0.05 | 1.02 |", "4.10 at line of MMLU 0-shot gold-choice log-prob"),
    ("tab:questions Q2", "10, 15, 9 of 45 (20% to 33% on accuracy)", R + "transfer_checks.json",
     "json:q2_swarm_accuracy.llama_200m_6b.paired_false_calls", "9/45=20% (qwen3) to 15/45=33% (llama_200m_6b)"),
    ("tab:questions Q4", "1.34 seed pairs; about 99%", RM, "**`1.34` avg seed pairs per isolated A/B comparison**",
     "99% = 1 - 1.09% error"),
    ("tab:questions Q5; sec:q5", "0.37 against 0.82", RM, "| 300M, 1 seed (primary) | 0.822 | 0.844 | **0.370** |", ""),
    ("tab:questions Q5; tab:q5", "-0.024", R + "p24_analysis.json", "json:final.D_primary.D", ""),
    ("tab:questions Q5; tab:q5", "-0.0025", R + "p28_analysis.json", "json:final.D_primary.D", ""),
    ("tab:questions Q5; tab:q5", "+0.047", R + "p29_older_swarm.json", "json:final.D_primary.D", ""),
    ("tab:questions Q6; sec:q6", "49% to 66%", RM, "Interaction accounts for 57.0% on Paloma-16, 49.0% in-domain and about 66%", ""),
    ("tab:questions Q6; sec:q6", "residual never the largest part", RM, "is never the largest part in 8 of 8 arm-metric cells", ""),
    # Data and setup
    ("sec:data", "step 37,500; 45,000; 69,369", PR, "- **Decisions** are made at 300M, step 45000 (primary), and at 150M, step 37500", "1B step 69369: protocol line 87"),
    ("sec:data", "about 98%", PR, "Both steps are shared by every recipe and seed, at about 98% of training.", ""),
    ("sec:data", "step-57,500", PR, "its 1B seed 4 has a single checkpoint, at step 57500", ""),
    ("sec:data", "24 recipes; 276 pairs", RM, "The run used 24 DataDecide recipes (276 pairs).", ""),
    ("sec:data", "MMLU 14,042", PR, "micro-over-14,042-items", ""),
    ("sec:data", "37,682 questions; OpenBookQA 500", R + "datadecide_accuracy_check.json", "json:items_per_run",
     "Post hoc reconstruction from subject-level scores. OpenBookQA count in task_sizes."),
    ("sec:data", "89% (530M); 43% (750M)", RM, "530M at 89% of its schedule and 750M at 43%", ""),
    ("sec:data", "238 mixtures; 28,203 pairs; 39 buckets", RM, "One run per mixture, 238 sampled mixtures, 28,203 pairs.", "39 buckets: graded PDF; protocol p9cl names 39 single-bucket deletions"),
    ("sec:data", "51 OBE Easy tasks; 7 Uncheatable corpora", RM, "`bpb__obe_easy` equals the mean of its 51 tasks", ""),
    ("sec:data", "6 mixtures, 3e18 to 1e21", RM, "Calvin's mixing ladder, 6 mixtures at 3e18, 2e19, 3e20 and 1e21 FLOPs", ""),
    ("sec:data", "Llama trainer seed; Qwen3 data seed only", RM, "**Swarm repeat seed semantics:**", ""),
    ("sec:data", "11 budgets; 33 checkpoints; 35 runs; seeds 0, 42 and 62746", RM, "all 35 training runs", ""),
    ("sec:data", "seed 0 earlier launch at 8 of 11 budgets", RM, "Seed 0 is from an earlier launch at 8 of 11 budgets",
     "Part 5 and the Delphi launch check"),
    ("sec:data", "256 problems", RM, "256 GSM8K x 34 Delphi checkpoints", ""),
    ("sec:data", "d5e3391f; BF16", RM, "`stanford-crfm/lm-evaluation-harness@d5e3391f` with the HF backend in BF16", ""),
    ("sec:data", "b0cb464f", RM, "using exact `allenai/OLMo-Eval@b0cb464f` tasks", ""),
    ("sec:data; tab:compute", "about $2,445", LEDGER, "json:all_allocations_summary.grand_total_usd_approx", ""),
    ("sec:data fidelity", "-0.00005 to +0.00035", RM, "matches Marin's published values within `-0.00005` to `+0.00035` BPB", ""),
    ("sec:data fidelity", "0.00061", RM, "matches within `-0.00061` to `+0.00053`", ""),
    ("sec:data fidelity", "+0.07 to +0.21", RM, "retains known harness offset (`+0.07` to `+0.21` BPB", ""),
    ("sec:data fidelity", "0.0016 BPB", RM, "All 51 tasks match `mariner-data` means within `0.0016` BPB", ""),
    ("sec:data fidelity", "zero difference", RM, "gave `max_abs_diff = 0`", "Delphi A/A in the first report"),
    ("sec:data fidelity", "68,830 instances", RM, "Two official runs (chunk sizes 2048 and 512) agree on 100% of 68,830 instances.", ""),
    # Methods
    ("sec:methods", "0.89 to 0.91", RM, "Single-seed 1B macro-accuracy rankings agree with each other on 0.89 to 0.91 of pairs.", ""),
    ("sec:methods", "0.965", RM, "The approximate noise ceiling is 0.965.", ""),
    ("sec:methods", "20 candidates; SNR at 150M", RM, "SNR was computed at 150M.", ""),
    ("sec:methods", "17 MBPP tasks; 500 problems", RM, "Because the 17 `mt_mbpp_*` tasks share the same 500 problems", ""),
    ("sec:methods", "42%, 22%, 18% unclustered", R + "part4_calvin_10seed.json", "json:llama_160m_1p2b.obe_easy_aggregate.unpaired_item_se_fpr_naive",
     "22%: llama_200m_6b; 18%: qwen3_360m_1p6b (0.178)"),
    ("sec:methods", "87%, 87%, 78% paired unclustered", R + "part4_calvin_10seed.json", "json:qwen3_360m_1p6b.obe_easy_aggregate.paired_item_se_fpr_naive",
     "0.867, 0.867, 0.778"),
    ("sec:methods", "401-point grid; three pairs", RM, "Grid backward DP (401-point grid)", ""),
    ("sec:methods worked example", "0.4549, 0.4425, 0.0124", R + "datadecide_accuracy_check.json", "json:worked_example.gap",
     "300M step 45000, small aux 2, C4 minus Dolma1.6++ using MMLU acc_per_char"),
    ("sec:methods worked example", "about 0.0107", R + "datadecide_accuracy_check.json", "json:worked_example.unpaired_threshold", ""),
    ("sec:methods worked example", "c^2 = 2.69", R + "claim_checks.json", "json:q3_boolq.c2_150M", ""),
    ("sec:methods worked example", "0.0176", R + "datadecide_accuracy_check.json", "json:worked_example.scaled_threshold", ""),
    ("sec:q1", "SNR 8.83", RM, "SNR-selected single eval (HellaSwag gold log-prob, SNR 8.83)", ""),
    ("sec:methods worked example", "0.033", R + "datadecide_accuracy_check.json", "json:worked_example.three_seed_gap_at_1b", ""),
    ("sec:methods prereg", "Parts 14, 16, 20, 23, 24, 26 to 29 committed plans", RM, "Protocol Part 14 and amendments 14.1 to 14.8.", "see each Part header in results.md"),
    # Metrics
    ("sec:metrics", "2,000 resamples", PR, "2,000 draws", ""),
    ("sec:metrics", "width rule 0.1", R + "p28_analysis.json", "json:design.width_rule", ""),
    # Q1
    ("tab:q1; sec:q1", "0.822 / 0.570 / 0.819; CI -0.447 to -0.048", RM, "| 300M | 1 | 0.822 | 0.570 | CSQA accuracy, 0.819 | -0.447 to -0.048 |", ""),
    ("tab:q1", "0.848 / 0.569 / 0.848", RM, "| 300M | 3 | 0.848 | 0.569 | CSQA accuracy, 0.848 |", ""),
    ("tab:q1; sec:q1", "0.797 / 0.600 / 0.786; CI -0.398 to +0.030", RM, "| 150M | 1 | 0.797 | 0.600 | OpenBookQA gold log-prob, 0.786 | -0.398 to +0.030 |", ""),
    ("tab:q1; sec:q1", "0.811 / 0.520 / 0.599 / 0.784; CI -0.338 to -0.243", RM, "| T1: OBE Easy mean BPB | 0.811 | 0.520 (SciQ, SNR 22.8) | 0.599 | MT-MBPP R, 0.784 | -0.338 to -0.243 |", ""),
    ("tab:q1; sec:q1", "0.822 / 0.513 / 0.771; CI -0.354 to -0.265", RM, "| T2: Uncheatable BPB | 0.822 | 0.513 (BBC News, SNR 24.0) | not run | GitHub Python, 0.771 | -0.354 to -0.265 |", ""),
    ("tab:q1", "0.776 / 0.529 / 0.665 / 0.747", RM, "| T3: half B at large, rules see half A | 0.776 | 0.529 (SciQ) | 0.665 | MT-MBPP JavaScript, 0.747 |", ""),
    ("sec:q1", "15 of 15; 7 of 15", RM, "| OBE Easy BPB, seed-0 run at 3e18 | 15 of 15 | 7 of 15 (SciQ) |", ""),
    ("sec:q1", "optimized for the small-scale average", RM, "The MARINER and Olmix proposals were optimized for the small-scale aggregates", ""),
    ("sec:q1", "23 points; 13 points", RM, "the gap between the average and the highest-SNR task is 23 points with all 51 tasks and 13 without", ""),
    ("sec:q1", "0.941; 0.510", RM, "| HellaSwag log-prob (highest SNR) | 0.570 | 0.510 | 0.941 | 0.833 |", ""),
    ("sec:q1", "0.601", RM, "SciQ orders 0.601 (160M)", ""),
    ("sec:q1", "0.571 (SciQ self)", RM, "SciQ at 160M picks the SciQ winner at 200M/6B in 0.571 of pairs.", ""),
    ("sec:q1", "20,929; 0.883; 0.523", RM, "On the 20,929 clear pairs, the aggregate gets 0.883, SciQ 0.523", ""),
    ("sec:q1", "49, 32, 17 tasks; 0.809, 0.799, 0.773", RM, "SNR≥2 (49 tasks) 0.809, SNR≥5 (32) 0.799, SNR≥8 (17) 0.773", ""),
    ("sec:q1", "0.1 to 3.8 points", R + "claim_checks.json", "json:snr_filters.snr_ge_2.diff_from_R1",
     "0.0012 (this key) to 0.0381 (snr_ge_8); graded PDF said 0.2"),
    ("sec:q1", "about 30", RM, "| T1: OBE Easy mean BPB | 0.811 | 0.520", "0.811-0.520=29.1"),
    ("sec:q1", "0.844", RM, "| Macro log-prob | 0.844 | 0.844 |", ""),
    ("sec:q1", "18.9%; 5.3%; 13.6", RM, "Observed error `18.9%` versus `5.3%` in the simulation, a difference of `13.6` points", ""),
    # Q2
    ("sec:q2", "0.05 (HumanEval 1e21)", RM, "| HumanEval bits per byte | 0.05 | 1.02 |", ""),
    ("sec:q2", "4.1 (MMLU 0-shot log-prob 1e21)", RM, "| MMLU 0-shot gold-choice log-prob | 4.10 | 1.03 |", ""),
    ("sec:q2", "1.64 times (c^2 = 2.69)", R + "claim_checks.json", "json:q3_boolq.c2_150M", "derived: sqrt(2.6854)=1.639"),
    ("sec:q2", "39% to 65%; 24% to 34%", RM, "**MMLU answers between seeds:** 39% to 65% of answers change. Correctness flips on 24% to 34% of questions.", ""),
    ("sec:q2", "89% to 100%; 0% to 98%", RM, "is **0.892 to 1.000** on gold log-probability", "accuracy 0.000 to 0.981 same line"),
    ("sec:q2", "0.076; 0.248", RM, "mean off-diagonal seed-shift correlation is only `0.076`", ""),
    ("sec:q2", "97.5% to 98.7%", RM, "gives shift shares of 98.7%, 97.5% and 97.5%", "Aggregate, post hoc, 17 translations clustered"),
    ("sec:q2", "96.5% to 97.2%", RM, "The median share of within-task seed variance due to the task shift is 96.5% to 97.2%", ""),
    ("sec:q2", "10, 15, 9 of 45; 1, 5, 1", RM, "Paired item SEs on swarm accuracy (20 task groups): 10, 15 and 9 false calls of 45, against 1, 5 and 1 unpaired.", ""),
    ("tab:fpr", "30.6 / 47.2; 27.8 / 81.9", RM, "300M 10-task macro: `acc` unpaired `30.6%` -> paired **`47.2%`**; `lpc` unpaired `27.8%` -> paired **`81.9%`**", ""),
    ("tab:fpr", "13.3/84.4; 4.4/86.7; 6.7/75.6", RM, "| Llama 160M/1.2B | `trainer_seed` (init+data) | 0.00537 (0.00540) | 0.00389 | 1.38x | 0.972 | 0.051 | 0.133 (6/45) | **0.844 (38/45)** |",
     "200M and Qwen3 rows follow"),
    ("tab:fpr", "27/73; 0/64; 18/45", RM, "| `gsm8k/bpb` | 0.990 (0.981) | 0.27 (3/11) | **0.73 (8/11)** |", "hellaswag/arc rows follow"),
    # Q3
    ("sec:q3", "22 of 72; 1 of 72", RM, "from `22/72 = 30.6%` (unpaired item SE) to `1/72 = 1.4%`", ""),
    ("sec:q3", "0.919 / 0.886 / 0.852; 0.61 / 0.75 / 0.89", RM, "| Unpaired item-SE rule | 0.75 | 0.886 |", "Part 2, three threshold rows"),
    ("sec:q3", "c^2 2.69 to 0.98 without BoolQ", R + "claim_checks.json", "json:q3_boolq.c2_150M_without_boolq", "post hoc review check"),
    ("sec:q3", "4 false calls of 72 instead of 22", R + "claim_checks.json", "json:q3_boolq.unpaired_false_calls_without_boolq", ""),
    ("sec:q3", "4 of 20; 11 of 20; 5 of 20", RM, "| 1B | 4 of 20 | 11 of 20 | 13 of 20 |", "750M row: 5 of 20"),
    ("sec:q3", "2.8 points to 0.26", RM, "observed seed SD instead fell from 2.8 points at 1e21 to 0.26 points at 1e22", ""),
    ("sec:q3", "6e20 fit range", RM, "were fitted strictly on `3e18`..`6e20`", ""),
    ("sec:q3", "-333.4; 76.9; 75.1; -33.0; 79.5; 85.3", RM, "summed LL across all 8 cells: **F1 `-333.4`**", ""),
    ("sec:q3", "0.00109 vs 0.03071", RM, "predicting SD `0.00109` vs observed `0.03071`", ""),
    ("sec:q3", "7 of 7 (p=0.016); 6 of 7 (p=0.125)", RM, "7 of 7 mixed rungs for Paloma-14 (sign-test two-sided p = 0.016)", ""),
    ("sec:q3", "0.00343; 0.00241; 50.6%", RM, "Excluding seed 0 from all seven reduces pooled Paloma-16 variance by 50.6%", ""),
    ("sec:q3", "code difference recorded only at 1e21", RM, "a code difference between seed 0 and the other seeds is recorded only at 1e21", ""),
    # Q4
    ("sec:q4", "1.09%; 7.13%; 3.99%; 55%", RM, "over all six orders from `7.13%` to **`1.09%`**", "3.99%: k=2 line"),
    ("sec:q4", "-0.0038 to +0.0312", RM, "`MDP - k=2`: `[-0.0038, +0.0312]`", ""),
    ("sec:q4", "2.93; about 2%", RM, "requires `2.93` seeds/recipe (~2% saving)", ""),
    # Q6
    ("sec:q6", "90 runs; 50/50 vs 45/55", RM, "### Part 7B50:", "20 pairs at 45/55"),
    ("sec:q6", "72 models; 512 wide; 8 layers", PR, "`d_model=512`, `n_layers=8`", ""),
    ("sec:q6", "400M tokens", SN + "ledger/runs_part7.csv", "400031744", "total_tokens column for phase 7A"),
    ("sec:q6", "6.5%; 36.5%; 57.0%; SD 0.01035", RM, "`total SD = 0.01035`):** `init` main effect = `6.5%`", ""),
    ("sec:q6", "95% interval 27% to 98%", R + "claim_checks.json", "json:q6.interaction_share_ci95", "[0.273, 0.978]"),
    ("sec:q6", "31%; 20%; 49%", RM, "the point estimates reverse (`init 31.0%`, `data 20.0%`, `inter 49.0%`", ""),
    ("sec:q6", "57%; 49%; 66%", RM, "Interaction accounts for 57.0% on Paloma-16, 49.0% in-domain and about 66%", ""),
    ("sec:q6", "7 of 12", RM, "`7/12` (`58.3%`) cross `+-0.005` two-sided", ""),
    ("sec:q6", "0.0088 (6 df); 0.0078", RM, "`pooled_hw_SD = 0.00879` (6-df", "interaction SD 0.00782 same line"),
    ("sec:q6", "90 more runs", SN + "ledger/runs_part7.csv", "7B50", "90 rows with phase 7B50"),
    ("sec:q6", "2.0 and 2.9 (20 pairs)", RM, "| **Slot-Coupled `45/55`** (`122/128` slots identical) | 20 |", "VRF 2.03x Paloma-16, 2.94x OBE Easy"),
    ("sec:q6", "37%/18%; 47%/64%; 16%/18%", RM, "data seed 37% and 18%, trainer seed 47% and 64%, residual", ""),
    ("sec:q6", "4 data seeds by 2 trainer seeds", RM, "two mixtures, each run at 4 data seeds by 2 trainer seeds", ""),
    # Q5
    ("sec:q5", "+0.453 (+0.208 to +0.657)", RM, "| 300M, 1 seed (primary) | 0.822 | 0.844 | **0.370** | +0.453 [+0.208, +0.657] |", "Accuracy minus perplexity"),
    ("sec:q5; tab:q5", "0.579 (unweighted Uncheatable, post hoc)", R + "p9_unc_macro_check.json", "json:A_decision.accuracy.uncheatable", "p9_unc_macro_check.py"),
    ("sec:q5; tab:q5", "0.571; 0.714; +0.143 (0.040 to 0.242); 48 mixtures", RM, "| Uncheatable BPB (`mariner-data` byte-weighted aggregate of 7) | 0.571 | -0.143 [-0.242, -0.040] |",
     "repo reports BPB minus accuracy; table flips sign to +0.143 (0.040, 0.242)"),
    ("sec:q5", "48 mixtures (1,128 pairs)", RM, "**48 mixtures (1,128 pairs)**", ""),
    ("sec:q5", "same 20 accuracy units", RM, "The preregistered 0.71 against 0.57 used the same tasks as predictor and target.", ""),
    ("sec:q5", "15 recipes; 0.629; 0.667", RM, "On the 15 recipes without Dolma or C4 (DCLM, Falcon, FineWeb) the two rules are close at 300M with one seed (perplexity 0.629, accuracy 0.667)", ""),
    ("sec:q5; tab:q5", "0.616; 0.553; +0.064 (-0.015 to 0.149)", R + "transfer_checks.json", "json:q5_disjoint_tasks.ci95",
     "400 random splits, 500 bootstrap draws, exploratory"),
    ("sec:q5", "14 task groups; 3432 splits", R + "p28_analysis.json", "json:design.splits_ordered", "3432 splits of 14 groups"),
    ("tab:q5; sec:q5", "Part 24: 179; 15,931 pairs", R + "p24_analysis.json", "json:final.pairs", "mixtures key = 179"),
    ("tab:q5; sec:q5", "Part 24: 0.615", R + "p24_analysis.json", "json:final.A_vs_qwen3_accuracy_half_b.accuracy_half_a.A", ""),
    ("tab:q5; sec:q5", "Part 24: 0.639", R + "p24_analysis.json", "json:final.A_vs_qwen3_accuracy_half_b.uncheatable_bpb.A", ""),
    ("tab:q5; sec:q5", "Part 24: (-0.066, 0.014)", R + "p24_analysis.json", "json:final.D_primary.ci95", ""),
    ("tab:q5", "Part 24: skill BPB 0.670", R + "p24_analysis.json", "json:final.A_vs_qwen3_accuracy_half_b.skill_bpb_half_a.A", ""),
    ("tab:q5; sec:q5", "Part 24: -0.055 (-0.079, -0.031)", R + "p24_analysis.json", "json:final.D_same_skill.D", ""),
    ("sec:q5", "Part 24 post hoc: +0.046 (0.001 to 0.088)", RM, "Weighting the 14 groups equally flips D against Uncheatable from -0.024 to +0.046 (0.001 to 0.088)", "post hoc"),
    ("sec:q5", "Part 24 post hoc: -0.170 to +0.121", RM, "widens the primary 95% interval to -0.170 to +0.121", "post hoc"),
    ("sec:q5", "five basic_skills units", RM, "where `basic` carries 5 units", ""),
    ("tab:q5; sec:q5", "Part 28: 188 mixtures", R + "p28_analysis.json", "json:final.mixtures", ""),
    ("tab:q5; sec:q5", "Part 28: 0.531", R + "p28_analysis.json", "json:final.A_vs_llama200_accuracy_half_b.qwen3_accuracy_half_a.A", ""),
    ("tab:q5; sec:q5", "Part 28: 0.534", R + "p28_analysis.json", "json:final.A_vs_llama200_accuracy_half_b.qwen3_uncheatable_bpb.A", ""),
    ("tab:q5; sec:q5", "Part 28: (-0.041, 0.039)", R + "p28_analysis.json", "json:final.D_primary.ci95", ""),
    ("sec:q5", "Part 28: both A intervals include 0.5", RM, "Both A intervals include 0.5", ""),
    ("sec:q5", "Part 28: own half 0.672", R + "p28_analysis.json", "json:final.A_vs_llama200_accuracy_half_b.llama200_own_half_a.A", ""),
    ("tab:q5; sec:q5", "Part 28: skill BPB 0.509", R + "p28_analysis.json", "json:final.A_vs_llama200_accuracy_half_b.qwen3_skill_bpb_half_a.A", ""),
    ("tab:q5; sec:q5", "Part 28: +0.022 (0.0005, 0.043)", R + "p28_analysis.json", "json:final.D_same_skill.D", "label 'accuracy ranks better'"),
    ("sec:q5", "Part 28: 13 of 40 bootstrap seeds", RM, "its lower end is at or below 0 in 13 of 40 bootstrap seeds", "post hoc"),
    ("sec:q5", "Part 28 same-skill opposite sign from Part 24; neither supports a claim", RM, "The same-skill and same-task BPB rows have the opposite sign from Part 24; neither supports a claim.", ""),
    ("tab:q5; sec:q5", "Part 29: 238 mixtures", R + "p29_older_swarm.json", "json:final.mixtures", ""),
    ("tab:q5; sec:q5", "Part 29: 0.542", R + "p29_older_swarm.json", "json:final.A_vs_target_accuracy_half_b.accuracy_half_a.A", ""),
    ("tab:q5; sec:q5", "Part 29: 0.495", R + "p29_older_swarm.json", "json:final.A_vs_target_accuracy_half_b.uncheatable_bpb.A", ""),
    ("tab:q5; sec:q5", "Part 29: (0.008, 0.082)", R + "p29_older_swarm.json", "json:final.D_primary.ci95", ""),
    ("tab:q5", "Part 29: skill BPB 0.557; -0.015 (-0.043, 0.012)", R + "p29_older_swarm.json", "json:final.D_same_skill.D", ""),
    ("sec:q5", "Part 29: own halves 0.569", R + "p29_older_swarm.json", "json:ceilings.practical_ceiling_target_own_half_a.A", ""),
    ("sec:q5", "Part 29 without SciQ: 0.007 (-0.031 to 0.044)", RM, "without SciQ, D = 0.007 (-0.031 to 0.044)", "post hoc"),
    ("sec:q5", "Part 29 counts against Part 24 only if Part 28 also gives accuracy ranks better", RM, "The prereg lets this result count against it only if Part 28", ""),
    ("sec:q5", "0.688; 0.678; 0.701", RM, "accuracy on 10 random units ranks accuracy on the other 10 at 0.688", ""),
    ("sec:q5", "7.2e18 FLOPs", RM, "the target is Llama 200M/6B accuracy (7.2e18 FLOPs, 6B tokens)", ""),
    ("sec:q5", "0.894; 0.986", RM, "Approximate noise ceilings from the ten repeats", "accuracy 0.894, Uncheatable 0.986, OBE Easy 0.972; noisy gaps 0.86 and 0.98"),
    ("sec:q5", "0.66 to 0.74; 0.35", RM, "Uncheatable agrees with accuracy on 0.660 of pairs for Llama 200M/6B", "0.737 Qwen3 same line; DataDecide 0.351 in Part 9.0"),
    ("sec:q5", "39 deletions; 4; Spearman 0.04 p=0.82", RM, "39 deletions against an 11-run reference (10 repeats and `baseline_proportional`). Uncheatable Spearman +0.04 (p = 0.82)", ""),
    ("sec:q5", "0.33 vs 0.26; r=0.44 (0.31 to 0.56)", RM, "accuracy macro 0.329 against 0.257 at chance", ""),
    # Later results
    ("sec:public", "0.0009 (27 df) at 8.6e18", RM, "| 3 x 10 | 0.0009 (27) | 0.0007 to 0.0012 |", ""),
    ("sec:public", "2.7", RM, "The asartran arms are Marin's own schedule", "Shared seeds, nominal interval"),
    ("sec:public", "0.0015", RM, "Michael Ryan: with the sixth group included", "Restores the omitted dense group"),
    ("sec:public", "0.0014 (nominal 4 df) at 1.0e19", RM, "| 2 x 3 | 0.0014 (4) | 0.0008 to 0.0040 |", ""),
    ("sec:public", "0.0014 (10 df) at 4.7e19", RM, "| 5 x 3 | 0.0014 (10) | 0.0010 to 0.0025 |", ""),
    ("sec:public", "0.0008 (5 df)", RM, "| 5 x 2 | 0.0008 (5) | 0.0005 to 0.0019 |", ""),
    ("sec:public", "0.00045", RM, "Dropless Uncheatable seed SD 0.00045", ""),
    ("sec:public", "6 to 17 seeds; 3 to 4", RM, "a 0.002 Uncheatable gap needs 6 to 17 seeds per arm and a 0.005 gap needs 3 to 4", "results/seed_power.json"),
    ("sec:public", "1.2e20 to 3.4e20 FLOPs", RM, "| Uncheatable, 0.002 | 6 to 17 | 1.2e20 to 3.4e20 |", "two arms"),
    ("sec:public", "2.95 to 4.73 times; 3 to 6 times the seeds", RM, "repeat SD ratios are 4.73, 2.95 and 4.13", "5.7, 2.6 and 3.8, post hoc"),
    ("sec:public", "5.5 times; 0.00434; 13 and 75", RM, "13 for 0.005, 75 for 0.002, conditional on SD 0.00434", "5.5 ratio in Part 19"),
    ("sec:q6", "0.99; 0.63", RM, "It is 0.99 for Paloma-16", "paired variance divided by sum of arm variances"),
    ("sec:methods", "30 checkpoints; 37, 39 and 34; 6, 1 and 1", RM, "Combining all 18 in the item variance gives", "post hoc"),
    ("sec:q5", "177 run labels; 400 splits; 500 draws", RM, "Parts 24 and 28 share 177 run labels", "post hoc"),
    ("sec:q5", "70 splits", R + "p29_older_swarm.json", "json:design.splits", "Part 29 has 8 groups with SciQ, 70 ordered splits of 4 vs 4"),
    ("sec:q3", "0.01755", R + "claim_checks.json", "json:q3_boolq.fixed_band_from_150M.band", "post hoc"),
    ("sec:public", "8 to 15 seed SDs", RM, "about 8 to 15 seed SDs", ""),
    ("sec:public", "0.0027 (d512, 15 runs); 0.0007 (d1024, 3 runs)", RM, "| `dbelay-main-d512-control` | 15 | 9.4e16 | 0.0027 | 0.0071 |", ""),
    ("sec:public", "0.0037 vs 0.0056", RM, "the same-seed rerun SD is 0.0037, about two thirds of the seed SD", "seed SD 0.0056 same paragraph"),
    ("sec:public", "7 of 7", RM, "7 of 7 same-seed pairs in one region have identical final metrics", ""),
    ("sec:public", "no 3+ seeds at 2e19 to 3e19", RM, "Not in the two scanned projects (`marin`, `marin_moe`): 3 or more seeds of one mixture at 2e19 to 3e19", ""),
    ("sec:mariner", "median TV 0.063; 0.079; 94% within 0.10", RM, "| TV to Calvin's proposal, median | 0.063 | 0.079 |", ""),
    ("sec:mariner", "0.33 to 0.40", RM, "| For scale: TV Calvin's proposal to Olmix | 0.33 | 0.40 |", ""),
    ("sec:mariner", "1.09 (0.85 to 1.35); 0.67", RM, "| Cross-regret Q95 | 0.00095 (1.09 SD; 95% CI 0.85 to 1.35 SD)", ""),
    ("sec:mariner", "0.72; 0.47", RM, "| Known truth: cross-regret of two independent swarms (100 pairs) |", ""),
    ("sec:mariner", "about half from arxiv_computer_science boundary rule", RM, "About half of that shift comes from one boundary rule.", ""),
    ("sec:mariner", "0.00114; 0.00412; 77 df", RM, "| Uncheatable BPB | 0.00114 | 0.00098 to 0.00135 | 77 |", ""),
    ("sec:mariner", "27 of 27; 29 of 30; 8 of 18; 5 of 29", RM, "The primary tests distinguish 27 of 27 baseline arms on Uncheatable and 29 of 30 on OBE Easy", "Separated variants equal total minus unresolved variants"),
    ("sec:mariner", "0.00104 and 0.0036", RM, "Data seed alone gives about the same SD (0.00104 and 0.0036, nominal 47 df", ""),
    ("sec:mariner", "five same-seed pairs; five to four", RM, "collapsing the five cross-hardware reruns (72 df) gives 27/29/8/4", "One fewer OBE Easy variant passes Holm"),
    ("sec:hinted", "2.13 (F 1.11 to 3.62)", RM, "| 0.7 | 76.2% | 4.5 points | 2.1 points | 2.13 (1.20 to 4.90) | yes |", "F interval 1.11 to 3.62 in Part 10"),
    ("sec:hinted", "1.08", RM, "ratio 1.08 (F interval 0.56 to 1.83", ""),
    ("sec:hinted", "0.518; 0.689; D -0.172 (-0.279 to -0.073)", RM, "160M hinted strict accuracy ranks the M accuracy macro (T) at 0.518", ""),
    ("sec:hinted", "59%; 3.3%", RM, "Problem identity explains 59% of per-problem accuracy variance, the run 3.3%.", ""),
    ("sec:hinted", "0.21 (0.17 to 0.22)", RM, "error minus ensemble error = 0.21 (95% interval 0.17 to 0.22", ""),
    ("sec:hinted", "1.4%; 5 to 15 points", RM, "the three-seed SD is 5 to 15 points from 9e18 to 6e20", "1.4% mean at 3e18 in the table above"),
    ("sec:port", "within 0.00035", RM, "every set is within 0.00035", ""),
    ("sec:port", "+0.0074; 8 runs; about 7 SDs; 0.0021", RM, "ended 0.0074 BPB above the mean of Calvin's 8 arm-C runs. The fail band starts at 0.0021", ""),
    # Error analysis
    ("sec:error", "92 of 276; 90 of 92", R + "error_analysis.json", "json:datadecide.k1_all3seeds_snr_wrong_agg_right_count", "90: k1_failures_hellaswag_self_consistent"),
    ("sec:error", "0.0743", R + "error_analysis.json", "json:datadecide.top_10_failure_pairs.0.1b_macro_gap", ""),
    ("sec:error", "67.7%; 12.0%", RM, "`boolq` carries 67.7% of 10-task macro accuracy seed variance (`openbookqa` adds 12.0%", ""),
    ("sec:error", "53.2%; 25.7%", RM, "`ptb` carries 53.2% of Paloma-16 variance", ""),
    ("sec:error", "0.49 vs 0.40", RM, "flips at 1e22 with probability 0.49, against 0.40", ""),
    ("sec:error", "4.10 to 1.03; p about 0.12", RM, "the Delphi MMLU 0-shot log-prob ratio change (4.1 to 1.0) has p about 0.12", ""),
    ("sec:future", "7.2e18 FLOPs", RM, "Llama 200M/6B (7.24e18)", ""),
    # Appendix
    ("tab:compute", "4.36 h; $19.14", LEDGER, "json:pods.1.gpu_usd", "gpu_hours 4.3603"),
    ("tab:compute", "2.54 h; $11.16", LEDGER, "json:pods.3.gpu_usd", ""),
    ("tab:compute", "21.70 h; $95.26", LEDGER, "json:pods.4.gpu_usd", ""),
    ("tab:compute", "175.38 h; $769.91", LEDGER, "json:pods.6.gpu_usd+pods.7.gpu_usd", "sum of pods 6 and 7: 82.2106+93.1678 h, 360.9043+409.0066 USD"),
    ("tab:compute", "21.83 h; $95.81", LEDGER, "json:pods.5.gpu_usd", ""),
    ("tab:compute", "about 98 h; about $432", LEDGER, "json:part9_second_allocation.gpu_usd_approx", "h100_hours_approx 98.3"),
    ("tab:compute", "about $135", LEDGER, "json:dec8_hinted_detour.total_usd_approx", ""),
    ("tab:compute", "79.57 h; $349.30", LEDGER, "json:mission_allocation_dec9.part24.gpu_usd", "pod_hours_billed 79.567"),
    ("tab:compute", "$36.82", LEDGER, "json:mission_allocation_dec9.part23.gpu_usd", ""),
    ("tab:compute", "78.16 h; $343.12", LEDGER, "json:mission_allocation_dec9.part28.gpu_usd", ""),
    ("app:weighting", "0.831; +0.012 to +0.030; +0.9; -4.3", RM, "z-score equal `0.831` (+2.0 pp, CI `[+0.012, +0.030]`)", "SNR-weighted 0.768 = -4.3"),
    ("app:weighting", "0.837; 0.798; 0.828", RM, "equal-51 `0.837` beats raw inv-var (`0.798`", ""),
    ("app:weighting", "84%; 0.844 to 0.638", RM, "raw inv-var log-prob collapses to `0.638`", "84.3% weight on HellaSwag"),
    ("tab:noise", "0.00213 (0.00151, 0.00362); 0.049; 3; 18", R + "noise_table.json", "json:rows.0.seed_sd", ""),
    ("tab:noise", "0.00158 (0.00112, 0.00269); 0.013; 2; 10", R + "noise_table.json", "json:rows.1.seed_sd", ""),
    ("tab:noise", "0.00540; 0.397; 19; 115", R + "noise_table.json", "json:rows.7.seed_sd", ""),
    ("tab:noise", "0.00351; 0.343; 8; 49", R + "noise_table.json", "json:rows.8.seed_sd", ""),
    ("tab:noise", "0.00377; 0.354; 9; 56", R + "noise_table.json", "json:rows.9.seed_sd", ""),
    ("tab:noise", "0.00114; 0.108; 1; 6", R + "noise_table.json", "json:rows.10.seed_sd", ""),
    ("tab:noise", "0.0016; 0.0013 (Belay, as reported)", "https://github.com/marin-community/marin/issues/9514#issuecomment-6148216908", "",
     "source table 'Noise SD of a 2-seed paired Delta'; noise_table.json source_only, no per-run conversion"),
    # Added after coverage check
    ("sec:intro", "1.28 times params; 5 times tokens; half peak LR", PR, "157M parameters, 1.20B tokens",
     "201/157 = 1.28. LR 0.02 vs 0.01 and 1.2B/6B tokens in the next line"),
    ("sec:intro; sec:data", "160M/1.2B; 200M/6B; 360M/1.6B", PR, "- **Small rung.** `swarm_llama_160m_1p2b`: 157M parameters", ""),
    ("sec:intro", "Belay threshold 0.005", "https://github.com/marin-community/marin/issues/9451", "", "cited source (marin2026belay); carried from graded PDF"),
    ("sec:intro; sec:future", "Data Belay 1% floor; three seeds per arm", "https://github.com/marin-community/marin/issues/11582", "", "cited source (marin2026databelay); carried from graded PDF"),
    ("sec:related", "DataDecide 25 corpora", "arXiv:2504.11393", "", "cited paper; carried from graded PDF"),
    ("sec:methods", "1.96", PR, "1.96", "two-sided 95% normal quantile"),
    ("sec:data", "revisions 23f3b2e; 836a894", PR, "revision `23f3b2e`", "mariner-data revision 836a894 in README/protocol"),
    ("sec:q5", "0.370", RM, "| 300M, 1 seed (primary) | 0.822 | 0.844 | **0.370** |", ""),
    ("sec:public", "0.001 to 0.002; 0.002 gap; 80% power", RM, "At assumed SDs of 0.001 to 0.002, a 0.002 Uncheatable gap needs 6 to 17", ""),
    ("sec:hinted", "hint level 0.7", RM, "| 0.7 | 76.2% | 4.5 points | 2.1 points | 2.13 (1.20 to 4.90) | yes |", ""),
    ("tab:noise", "CI (0.00371, 0.00986)", R + "noise_table.json", "json:rows.7.sd_ci95", ""),
    ("tab:noise", "CI (0.00241, 0.00640)", R + "noise_table.json", "json:rows.8.sd_ci95", ""),
    ("tab:noise", "CI (0.00259, 0.00689)", R + "noise_table.json", "json:rows.9.sd_ci95", ""),
    ("tab:noise", "CI (0.00078, 0.00208)", R + "noise_table.json", "json:rows.10.sd_ci95", ""),
    ("tab:noise", "bars 0.005 Paloma; 0.002 swarms; power 0.80", R + "noise_table.json", "json:rows.7.bar", ""),
    ("tab:compute", "setup pods $0.35; disk $7.69", LEDGER, "json:totals.disk_usd", "pods 0 and 2: 0.103+0.2457 USD"),
    ("app:otherparts", "Part 15: 0.78 to 0.94; 0.70 to 0.91; 0.61 to 0.87; 0.92 to 0.98", RM, "- Same-family BPB decision accuracy: S to M 0.78 to 0.94, S to L 0.70 to 0.91, M to L 0.61 to 0.87", ""),
    ("app:otherparts", "Part 15: 0.11 to 0.23; 0.73; 0.43 to 0.53; 0.61", RM, "a family's own BPB beats the OBE Easy aggregate by 0.11 to 0.23", ""),
    ("app:otherparts", "Part 20B: 0.026 vs 0.035", RM, "Two-stage forecast 0.026 against observed 0.035", ""),
    ("app:otherparts", "Part 20B: 0.182 vs 0.377; 0.195; 0.039; 0.044; 0.056", RM, "The two-stage forecast is 0.182 against an observed 0.377", ""),
    ("app:otherparts", "Part 21 dropped; Part 22 held", PR, "Part 21 (D) dropped: nothing in it runs. Part 22 stays held.", ""),
    ("app:otherparts", "Part 22 four seeds at 2e19", PR, "## Part 22: four full seeds of one Calvin ladder mixture at 2e19 (GPU)", ""),
    ("sec:p30", "300-step pilot; 160M preset; one H100", RM, "| Setting (300 steps, batch 128 x 2048, one H100)", "160m preset in preceding paragraph"),
    ("sec:p30", "130k tok/s deterministic", R + "p30_pilot.json", "json:runs.pilot_det_mb16.tok_per_s_steps_200_300", "129,774 at steps 200 to 300"),
    ("sec:p30", "238k tok/s torch.compile, micro-batch 32", R + "p30_pilot.json", "json:runs.pilot_compile_mb32.tok_per_s_steps_200_300", "238,313 at steps 200 to 300"),
    ("sec:p30", "9.08B tokens at 6ND", R + "p30_pilot.json", "json:tokens_1e19", "9,084,906,578"),
    ("sec:p30", "N = 183.5M, tied embeddings", R + "p30_pilot.json", "json:total_params", "183,454,464; param_note says tied"),
    ("sec:p30", "10.6 H100-hours", R + "p30_pilot.json", "json:best_h100_hours", ""),
    ("sec:p30", "about $186 for 4 seeds", R + "p30_pilot.json", "json:cost_4_seeds_secure_usd", ""),
    ("sec:p30", "8 H100-hour gate; not passed", R + "p30_pilot.json", "json:gate_h100_hours",
     "gate_passed=false. See the uncommitted plan caveat in Part 30."),
    ("sec:belay31", "1% or 2.5 SDs", RM, "Each limit is the larger of 1% and 2.5 times the sample SD", ""),
    ("sec:belay31", "5,005 subsets; 28 of 184 arms; 5 arms (2.7%)", RM, "| 1(b) 184 d512 arms × 5,005 control subsets |", "preregistered label"),
    ("sec:belay31; sec:future", "5 of 184 arms change yes/no that often", RM, "The yes/no verdict at d512 changes in more than 10% of subsets for 5 of 184 arms", "planned row, no reading rule"),
    ("sec:belay31", "185 arms; 91 at d1024; 0.09, 0.33 and 1.08", RM, "| Paloma | 0.09 (0.08 to 0.11) |", "d1024 post hoc, next rows"),
    ("sec:belay31", "0.935 and 0.696", RM, "| d512 | 185 | 3 | 3 vs 6 | 0.935 (129) | 0.696 (153) |", "post hoc mean relative widths"),
    ("sec:belay31", "0.28 to 0.65 of the unpaired variance", RM, "| Uncheatable | 0.28 (0.24 to 0.31) | pairing helps |", "Paloma 0.65 and 0.60, commonsense 0.59 and 0.57"),
    ("sec:belay31", "0.72 to 1.03 times as wide", RM, "the simulated ratios are 0.72 to 1.03 against Welch 3 vs 3", "post hoc simulation"),
    ("sec:belay31", "0.87 to 1.30 times as wide", RM, "0.87 to 1.30 against 3 vs 6", "post hoc simulation"),
    ("sec:future", "13 arms; 0 to 24.7%", RM, "| 1(c) 13 arms, treatment seeds 0 to 2 against 3 to 5 |", "label: not determined with 13 arms"),
    ("sec:belay31", "1.15% of the grand mean on math", RM, "the math group of seeds 9 to 14 exceeds that of seeds 0 to 8 by 1.15% of the grand mean", ""),
    ("sec:p9cl", "preregistered", PR, "## Part 9C-L: single-bucket deletions on the Llama swarms", "prereg/p9cl.md"),
    ("sec:p9cl", "79 of the 80 checkpoints", R + "p9cl_analysis.json", "json:complete_outputs", "queue has 80 items (pod/p9/queue_llama_deletions.json)"),
    ("sec:p9cl", "38 deletions at 200M/6B", R + "p9cl_analysis.json", "json:sizes.llama_200m_6b.n_deletions", ""),
    ("sec:p9cl", "5 times at 160M/1.2B; needs 8", R + "p9cl_analysis.json", "json:sizes.llama_160m_1p2b.uncheatable.n_acc_big", "8 is the prereg power rule"),
    ("sec:p9cl", "1 of 38 at 200M/6B", R + "p9cl_analysis.json", "json:sizes.llama_200m_6b.uncheatable.n_acc_big", ""),
    ("sec:p9cl", "Uncheatable 14 times", R + "p9cl_analysis.json", "json:sizes.llama_160m_1p2b.uncheatable.n_metric_big", ""),
    ("sec:p9cl", "Uncheatable 11 times", R + "p9cl_analysis.json", "json:sizes.llama_200m_6b.uncheatable.n_metric_big", ""),
    ("sec:p9cl", "-0.07 (p=0.66)", R + "p9cl_analysis.json", "json:sizes.llama_160m_1p2b.uncheatable.spearman", "p 0.659"),
    ("sec:p9cl", "+0.08 (p=0.64)", R + "p9cl_analysis.json", "json:sizes.llama_200m_6b.uncheatable.spearman", "p 0.638"),
    ("sec:p9cl", "+0.32 (p=0.048)", R + "p9cl_analysis.json", "json:sizes.llama_200m_6b.obe_easy_bpb.spearman", "p 0.048"),
    ("sec:p9cl", "Qwen3 4 and 15; +0.31", R + "p9_swarm.json", "json:C_deletions.qwen3_360m_1p6b.uncheatable.n_metric_big", "n_acc_big 4; obe_easy_bpb spearman 0.308"),
    ("sec:q5", "5 of 39; 1 of 38", R + "p9cl_analysis.json", "json:sizes.llama_200m_6b.uncheatable.n_acc_big", "160M value 5"),
    ("sec:p9cl", "about 3 of 39 by chance", RM, "about 3 of 39 deletions would pass 2 sd on accuracy by chance alone", "39 x P(|t_9| > 2) = 2.99"),
    ("sec:data", "byte-weighted; W&B unweighted mean", RM, "Uncheatable BPB has two definitions here", "mariner-data README: aggregate_weight"),
    ("sec:q5", "25 of 51 correspond to candidate tasks, 20 retained", RM, "25 of them are the BPB versions of the 25 accuracy units", "post hoc"),
    ("sec:q5", "pooled +0.01 Uncheatable", R + "p9cl_pooled_posthoc.json", "json:all.pooled.uncheatable.mean_rho_n_weighted", "post hoc"),
    ("sec:q5", "pooled +0.27 OBE Easy", R + "p9cl_pooled_posthoc.json", "json:all.pooled.obe_easy_bpb.mean_rho_n_weighted", "post hoc"),
    ("sec:q5", "pooled +0.38 on 25 candidate tasks", R + "p9cl_pooled_posthoc.json", "json:all.pooled.obe_shared25.mean_rho_n_weighted", "post hoc"),
    ("sec:q5", "pooled -0.03 on 26 math and code tasks", R + "p9cl_pooled_posthoc.json", "json:all.pooled.obe_other26.mean_rho_n_weighted", "post hoc"),
    ("sec:p9cl", "+0.49 (p=0.002) on 25 candidate tasks", R + "p9cl_pooled_posthoc.json", "json:all.per_swarm.llama_200m_6b.obe_shared25.rho", "post hoc; p 0.0018"),
    ("sec:p9cl", "-0.00 (p=0.99) on 26 math and code tasks", R + "p9cl_pooled_posthoc.json", "json:all.per_swarm.llama_200m_6b.obe_other26.rho", "post hoc; p 0.992"),
    ("tab:compute", "about 3.1 h; $13.64", LEDGER, "json:dec24_parts9cl_30.first_launch_and_pilot_spend_usd", "pod minutes 129.7 + 54.9"),
    ("tab:compute", "about 30.7 h; $135.44", LEDGER, "json:dec24_parts9cl_30.part9cl_relaunch.pod_hours_from_billing", "spend_usd 135.44 at the billed $4.411/h; runner_minutes 1826.3"),
]


NUM = re.compile(r"(?<![A-Za-z_\d.])[-+]?\d[\d,]*(?:\.\d+)?")


def nums(text):
    out = set()
    for t in NUM.findall(text.replace("$", " ")):
        t = t.replace(",", "").lstrip("+-")
        if t:
            out.add(t.rstrip(".") if "." in t else t)
    return out


def matches(val, tokens):
    if isinstance(val, list):
        return any(matches(v, tokens) for v in val)
    if not isinstance(val, (int, float)):
        return any(str(val).lower() in t.lower() for t in tokens)
    for tok in tokens:
        for x, unit in re.findall(r"(\d+(?:\.\d+)?)([kMB])\b", tok):
            decimals = len(x.partition(".")[2])
            if round(val / {"k": 1e3, "M": 1e6, "B": 1e9}[unit], decimals) == float(x):
                return True
    for t in tokens:
        if not re.fullmatch(r"\d+(\.\d+)?", t):
            continue
        dec = len(t.split(".")[1]) if "." in t else 0
        for v in (abs(val), abs(val) * 100):
            if abs(round(v, dec) - float(t)) < 1e-9 or abs(v - float(t)) <= 0.5 * 10 ** -dec + 1e-12:
                return True
    return False


def coverage(rows):
    tex = (ROOT / "report" / "main.tex").read_text()
    body = tex[tex.index("\\begin{document}"):]
    body = re.sub(r"(?m)(?<!\\)%.*$", "", body)
    body = re.sub(r"\\(label|ref|cite[tp]?|citealt|includegraphics|url|section|subsection)"
                  r"(\[[^\]]*\])?\{[^}]*\}", " ", body)
    body = re.sub(r"\\(vskip|hskip|setlength\{[^}]*\})\s*-?[\d.]+(in|pt|em)?", " ", body)
    body = re.sub(r"\[(width|height)=[^\]]*\]", " ", body)
    body = re.sub(r"\d+(\.\d+)?\\(columnwidth|textwidth)", " ", body)
    body = re.sub(r"graded Section [\d.]+", "", body)
    have = set()
    for r in rows:
        have |= nums(r[1]) | nums(r[4])
    skip = {str(i) for i in range(0, 31)} | {"2026", "2025", "2024", "2023", "2021", "2020", "100"}
    miss = sorted(nums(body) - have - skip, key=lambda x: float(x))
    return miss


def get(obj, path):
    for part in path.split("."):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def main():
    rows, errors, warns = [], [], []
    cache = {}
    for loc, num, src, anchor, note in C:
        where = ""
        if src and not src.startswith("http") and anchor:
            p = ROOT / src
            if anchor.startswith("json:"):
                if src not in cache:
                    cache[src] = json.loads(p.read_text())
                data = cache[src]
                try:
                    keys = anchor[5:].split("+")
                    val = get(data, keys[0]) if len(keys) == 1 else sum(get(data, k) for k in keys)
                    where = anchor[5:]
                    note = (note + "; " if note else "") + f"value={val}"
                    if not matches(val, nums(num) | {num}):
                        warns.append(f"{loc}: {anchor[5:]}={val} vs '{num}'")
                except (KeyError, IndexError) as e:
                    errors.append(f"{loc}: key {anchor} missing in {src}: {e}")
            else:
                if src not in cache:
                    cache[src] = p.read_text().splitlines()
                lines = cache[src]
                hits = [i + 1 for i, line in enumerate(lines) if anchor in line]
                if not hits:
                    errors.append(f"{loc}: anchor not found in {src}: {anchor[:70]}")
                where = f"line {hits[0]}" if hits else "NOT FOUND"
        rows.append((loc, num, src or "(none)", where or anchor or "", note or "-"))
    out = ROOT / "report" / "claims.tsv"
    with out.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["location", "number_as_written", "source_file", "source_line_or_json_key", "note"])
        w.writerows(rows)
    print(f"wrote {out} with {len(rows)} rows")
    if warns:
        print("JSON value warnings (review by hand):")
        print("\n".join("  " + w for w in warns))
    miss = coverage(rows)
    print(f"numbers in main.tex with no ledger row ({len(miss)}): {' '.join(miss)}")
    if errors:
        print("\n".join(errors))
        sys.exit(1)


if __name__ == "__main__":
    main()
