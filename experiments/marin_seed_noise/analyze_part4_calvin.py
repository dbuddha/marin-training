import csv
import gzip
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from random_effects import crossed_anova_two_way

HERE = Path(__file__).resolve().parent
MD = HERE.parent / "marin_mixture_research" / "data" / "mariner-data"

SWARM_META = [
    ("llama_160m_1p2b", "swarm_llama_160m_1p2b", "trainer_seed (init+data)"),
    ("llama_200m_6b", "swarm_llama_200m_6b", "trainer_seed (init+data)"),
    ("qwen3_360m_1p6b", "swarm_qwen3_360m_1p6b", "data_seed only (init fixed)"),
]

MMLU_GROUPS = None


def load_mmlu_groups():
    # Exact OLMo-Eval MMLU 4-group split matching tasks.csv (18 STEM, 13 humanities, 12 social_sciences, 14 other)
    stem = (
        "abstract_algebra", "anatomy", "astronomy", "college_biology", "college_chemistry",
        "college_computer_science", "college_mathematics", "college_physics", "computer_security",
        "conceptual_physics", "electrical_engineering", "elementary_mathematics", "high_school_biology",
        "high_school_chemistry", "high_school_computer_science", "high_school_mathematics",
        "high_school_physics", "high_school_statistics", "machine_learning",
    )
    humanities = (
        "formal_logic", "high_school_european_history", "high_school_us_history",
        "high_school_world_history", "international_law", "jurisprudence", "logical_fallacies",
        "moral_disputes", "moral_scenarios", "philosophy", "prehistory", "professional_law",
        "world_religions",
    )
    social = (
        "econometrics", "high_school_geography", "high_school_government_and_politics",
        "high_school_macroeconomics", "high_school_microeconomics", "high_school_psychology",
        "human_sexuality", "professional_psychology", "public_relations", "security_studies",
        "sociology", "us_foreign_policy",
    )
    other = (
        "business_ethics", "clinical_knowledge", "college_medicine", "global_facts",
        "human_aging", "management", "marketing", "medical_genetics", "miscellaneous",
        "nutrition", "professional_accounting", "professional_medicine", "virology",
    )
    return {"mmlu_stem": stem, "mmlu_humanities": humanities, "mmlu_social_sciences": social, "mmlu_other": other}


def load_calvin_ref_sd(csv_name):
    with open(MD / "data" / csv_name / f"{csv_name}.csv") as f:
        reps = [r for r in csv.DictReader(f) if r["design_kind"] == "repeat"]
    reps.sort(key=lambda r: r["run_label"])
    out = {}
    for k in reps[0]:
        if k.startswith("bpb__") and not k.startswith("bpb__uncheatable"):
            vals = [float(r[k]) for r in reps]
            out[k.replace("bpb__", "")] = {"means": vals, "sd": float(np.std(vals, ddof=1))}
    return out


def analyze_swarm(swarm_dir, swarm_tag, csv_name, seed_sem):
    ref = load_calvin_ref_sd(csv_name)
    mmlu_groups = load_mmlu_groups()

    # Load all 10 repeat .json.gz files
    runs = []
    for i in range(10):
        p = Path(swarm_dir) / swarm_tag / f"proportional_repeat_{i:02d}.json.gz"
        if not p.exists():
            raise SystemExit(f"Missing {p}")
        runs.append(json.load(gzip.open(p, "rt"))["instances"])

    # Build canonical 51-task per-item matrices (10, N_task)
    all_specs = sorted(runs[0].keys())
    task_mats = {}
    for gname, subs in mmlu_groups.items():
        # Match all subject specs in this group
        sub_specs = [sp for sp in all_specs if any(sp.startswith(f"mmlu_{s}:") or sp == f"mmlu_{s}" for s in subs)]
        # Concatenate item vectors in deterministic (spec, id) order
        mat_cols = []
        for s_idx in range(10):
            vec = []
            for sp in sorted(sub_specs):
                rows = sorted(runs[s_idx][sp], key=lambda r: r["id"])
                vec.extend([float(r["bpb"]) for r in rows])
            mat_cols.append(vec)
        task_mats[gname] = np.array(mat_cols, dtype=float)

    for sp in all_specs:
        base = sp.split(":")[0]
        if base in ref and base != "obe_easy":
            mat_cols = []
            for s_idx in range(10):
                rows = sorted(runs[s_idx][sp], key=lambda r: r["id"])
                mat_cols.append([float(r["bpb"]) for r in rows])
            task_mats[base] = np.array(mat_cols, dtype=float)

    tasks_51 = sorted(t for t in ref if t != "obe_easy" and t in task_mats)
    if len(tasks_51) != 51:
        print(f"WARN {swarm_tag}: matched {len(tasks_51)}/51 tasks")

    # Gate 3: SD fidelity + mean fidelity against Calvin's published mariner-data CSV
    per_task = {}
    sd_ratios = []
    mean_diffs = []
    for t in tasks_51:
        Y = task_mats[t]  # (10, N)
        re = crossed_anova_two_way(Y)
        N = Y.shape[1]
        # Empirical unpaired vs paired item-SE FPR across all 45 same-recipe pairs (nominal 0.05)
        uf = pf = 0
        for i, j in combinations(range(10), 2):
            d = abs(float(Y[i].mean() - Y[j].mean()))
            se_u = math.hypot(float(Y[i].std(ddof=1) / math.sqrt(N)), float(Y[j].std(ddof=1) / math.sqrt(N)))
            se_p = float((Y[i] - Y[j]).std(ddof=1) / math.sqrt(N))
            uf += int(d > 1.96 * se_u)
            pf += int(d > 1.96 * se_p)
        our_sd = re["sd_seed_total_mean"]
        ref_sd = ref[t]["sd"]
        our_mean = float(Y.mean())
        ref_mean = float(np.mean(ref[t]["means"]))
        sd_ratios.append(our_sd / ref_sd if ref_sd > 0 else float("nan"))
        mean_diffs.append(abs(our_mean - ref_mean))
        per_task[t] = {
            **re,
            "our_mean": our_mean,
            "ref_mean": ref_mean,
            "ref_sd": ref_sd,
            "sd_ratio_vs_item_se": our_sd / re["item_se_single"] if re["item_se_single"] > 0 else float("nan"),
            "unpaired_item_se_fpr": uf / 45.0,
            "paired_item_se_fpr": pf / 45.0,
        }

    # 51-task OBE Easy macro aggregate across the 45 same-recipe pairs
    agg_uf = agg_pf = 0
    agg_means = np.array([float(np.mean([task_mats[t][s].mean() for t in tasks_51])) for s in range(10)])
    for i, j in combinations(range(10), 2):
        dm = abs(float(agg_means[i] - agg_means[j]))
        vu = sum((float(task_mats[t][i].var(ddof=1)) + float(task_mats[t][j].var(ddof=1))) / task_mats[t].shape[1] for t in tasks_51) / (len(tasks_51) ** 2)
        vp = sum(float((task_mats[t][i] - task_mats[t][j]).var(ddof=1)) / task_mats[t].shape[1] for t in tasks_51) / (len(tasks_51) ** 2)
        agg_uf += int(dm > 1.96 * math.sqrt(vu))
        agg_pf += int(dm > 1.96 * math.sqrt(vp))

    agg_item_se = math.sqrt(
        sum(float(task_mats[t][0].var(ddof=1)) / task_mats[t].shape[1] for t in tasks_51) / (len(tasks_51) ** 2)
    )
    agg_sd = float(np.std(agg_means, ddof=1))
    return {
        "seed_semantics": seed_sem,
        "n_tasks_matched": len(tasks_51),
        "gate3_fidelity": {
            "obe_easy_our_mean": float(agg_means.mean()),
            "obe_easy_ref_mean": float(np.mean(ref["obe_easy"]["means"])),
            "obe_easy_our_sd": agg_sd,
            "obe_easy_ref_sd": ref["obe_easy"]["sd"],
            "median_task_mean_abs_diff": float(np.median(mean_diffs)),
            "median_task_sd_ratio_our_over_ref": float(np.nanmedian(sd_ratios)),
        },
        "obe_easy_aggregate": {
            "seed_sd_10": agg_sd,
            "item_se_rep00": agg_item_se,
            "seed_sd_over_item_se": agg_sd / agg_item_se,
            "unpaired_item_se_fpr_45pairs": agg_uf / 45.0,
            "paired_item_se_fpr_45pairs": agg_pf / 45.0,
            "median_task_global_seed_share": float(np.median([per_task[t]["global_share_of_seed_var"] for t in tasks_51])),
            "median_task_unpaired_fpr": float(np.median([per_task[t]["unpaired_item_se_fpr"] for t in tasks_51])),
            "median_task_paired_fpr": float(np.median([per_task[t]["paired_item_se_fpr"] for t in tasks_51])),
        },
        "tasks": per_task,
    }


def main(swarm_dir):
    res = {}
    for swarm_tag, csv_name, seed_sem in SWARM_META:
        res[swarm_tag] = analyze_swarm(swarm_dir, swarm_tag, csv_name, seed_sem)
        a = res[swarm_tag]["obe_easy_aggregate"]
        g = res[swarm_tag]["gate3_fidelity"]
        print(
            f"{swarm_tag:18s} ({seed_sem}) | SD={a['seed_sd_10']:.5f} (ref {g['obe_easy_ref_sd']:.5f}) "
            f"itemSE={a['item_se_rep00']:.5f} ratio={a['seed_sd_over_item_se']:.2f}x | "
            f"agg FPR unp={a['unpaired_item_se_fpr_45pairs']:.3f} pair={a['paired_item_se_fpr_45pairs']:.3f} | "
            f"med global_share={a['median_task_global_seed_share']:.3f}"
        )
    out = HERE / "results" / "part4_calvin_10seed.json"
    out.write_text(json.dumps(res, indent=1))
    print("Wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
