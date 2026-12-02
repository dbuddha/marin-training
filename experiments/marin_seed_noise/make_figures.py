import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE.parent.parent / "notes" / "marin" / "final" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def fig1_eval_selection():
    ev = json.loads((RES / "eval_selection.json").read_text())
    sw = json.loads((RES / "swarm_selection.json").read_text())

    groups = [
        "DataDecide\n300M -> 1B\n(276 pairs)",
        "Marin Swarms\nOBE Easy BPB\n(28,203 pairs)",
        "Marin Swarms\nUncheatable BPB\n(28,203 pairs)",
        "Marin Swarms\nDisjoint Task Split\n(26 -> 25 tasks)",
    ]
    agg = [
        ev["300M/k1"]["aggregate"],
        sw["3A"]["T1"]["accuracy"]["R1"],
        sw["3A"]["T2"]["accuracy"]["R1"],
        sw["3A"]["T3"]["accuracy"]["R1"],
    ]
    snr1 = [
        ev["300M/k1"]["snr_selected"],
        sw["3A"]["T1"]["accuracy"]["R2"],
        sw["3A"]["T2"]["accuracy"]["R2"],
        sw["3A"]["T3"]["accuracy"]["R2"],
    ]
    hind = [
        ev["300M/k1"]["hindsight_best"][1],
        sw["3A"]["T1"]["accuracy"]["R4"],
        sw["3A"]["T2"]["accuracy"]["R4"],
        sw["3A"]["T3"]["accuracy"]["R4"],
    ]

    x = np.arange(len(groups))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    b1 = ax.bar(x - w, agg, w, label="Aggregate", color="#1b4f72")
    b2 = ax.bar(x, hind, w, label="Hindsight-best single task", color="#7fb3d5")
    b3 = ax.bar(x + w, snr1, w, label="Highest-SNR single task", color="#c0392b")

    ax.axhline(0.5, color="#555555", ls="--", lw=0.9, label="Chance (0.50)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_ylabel("Pairwise decision accuracy")
    ax.set_ylim(0.40, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.legend(ncol=2, frameon=False, loc="upper right")
    ax.set_title("Eval selection across DataDecide and Marin swarms (1 run per recipe)")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_eval_selection.pdf")
    fig.savefig(OUT / "fig1_eval_selection.png", dpi=200)
    plt.close(fig)


def fig2_random_effects_and_fpr():
    re_data = json.loads((RES / "random_effects.json").read_text())["datadecide"]
    p4 = json.loads((RES / "part4_calvin_10seed.json").read_text())
    p5 = json.loads((RES / "part5_delphi_11rung.json").read_text())["fpr_11rung_3e18_to_1e22"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.3))

    # Left panel: unbiased pooled-MS per-task seed shift share (DataDecide 300M)
    tasks = sorted(re_data["300M"]["tasks"].keys(), key=lambda t: re_data["300M"]["tasks"][t]["acc"]["task_seed_share_pooled"])
    y = np.arange(len(tasks))
    g_acc = [re_data["300M"]["tasks"][t]["acc"]["task_seed_share_pooled"] for t in tasks]
    g_lpc = [re_data["300M"]["tasks"][t]["lpc"]["task_seed_share_pooled"] for t in tasks]
    ax1.barh(y - 0.18, g_acc, 0.35, label="Accuracy", color="#2e86c1")
    ax1.barh(y + 0.18, g_lpc, 0.35, label="Gold log-prob/char", color="#d35400")
    ax1.set_yticks(y)
    ax1.set_yticklabels(tasks)
    ax1.set_xlim(0, 1.08)
    ax1.set_xlabel("Per-task seed-shift share of seed variance")
    ax1.set_title("A. Pooled crossed random effects (300M)")
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)

    # Right panel: empirical same-recipe FPR across ALL THREE FAMILIES (MT-MBPP clustered for Marin)
    labels = [
        "DD 300M Acc",
        "DD 300M LPC",
        "Llama160 OBE",
        "Llama200 OBE",
        "Qwen360 data",
        "Delphi GSM8K",
        "Delphi HS LPC",
    ]
    unp = [
        re_data["300M"]["macro_same_recipe_fpr"]["acc"]["unpaired_item_se_fpr"],
        re_data["300M"]["macro_same_recipe_fpr"]["lpc"]["unpaired_item_se_fpr"],
        p4["llama_160m_1p2b"]["obe_easy_aggregate"]["unpaired_item_se_fpr_clustered"],
        p4["llama_200m_6b"]["obe_easy_aggregate"]["unpaired_item_se_fpr_clustered"],
        p4["qwen3_360m_1p6b"]["obe_easy_aggregate"]["unpaired_item_se_fpr_clustered"],
        p5["gsm8k/bpb"]["same_code_unpaired_fpr"],
        p5["hellaswag/gold_lpc"]["same_code_unpaired_fpr"],
    ]
    pair = [
        re_data["300M"]["macro_same_recipe_fpr"]["acc"]["paired_item_se_fpr"],
        re_data["300M"]["macro_same_recipe_fpr"]["lpc"]["paired_item_se_fpr"],
        p4["llama_160m_1p2b"]["obe_easy_aggregate"]["paired_item_se_fpr_clustered"],
        p4["llama_200m_6b"]["obe_easy_aggregate"]["paired_item_se_fpr_clustered"],
        p4["qwen3_360m_1p6b"]["obe_easy_aggregate"]["paired_item_se_fpr_clustered"],
        p5["gsm8k/bpb"]["same_code_paired_fpr"],
        p5["hellaswag/gold_lpc"]["same_code_paired_fpr"],
    ]
    x2 = np.arange(len(labels))
    w2 = 0.36
    ax2.bar(x2 - w2 / 2, unp, w2, label="Unpaired item SE (clustered)", color="#5d6d7e")
    ax2.bar(x2 + w2 / 2, pair, w2, label="Paired item SE (clustered)", color="#c0392b")
    ax2.axhline(0.05, color="#1e8449", ls="--", lw=1.1, label="Nominal 5% (Calibrated gate: 1.4%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=7.6, rotation=28, ha="right")
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel("Same-recipe false-positive rate")
    ax2.set_title("B. Pairing breaks recipe FPR (3 families)")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.3)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_paired_fpr_random_effects.pdf")
    fig.savefig(OUT / "fig2_paired_fpr_random_effects.png", dpi=200)
    plt.close(fig)


def fig3_stopping_mdp():
    mdp = json.loads((RES / "stopping_mdp.json").read_text())
    fixed = mdp["fixed_seed_baselines"]
    curve = sorted(mdp["mdp_pareto_curve"], key=lambda r: r["avg_seed_pairs_isolated_ab"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))

    fk = [fixed[f"k={k}"]["avg_seed_pairs"] for k in (1, 2, 3)]
    fda = [fixed[f"k={k}"]["da_vs_1b"] for k in (1, 2, 3)]
    ferr = [fixed[f"k={k}"]["error_vs_300m_mean"] for k in (1, 2, 3)]

    mk = [r["avg_seed_pairs_isolated_ab"] for r in curve]
    mda = [r["da_vs_1b"] for r in curve]
    merr = [r["error_vs_300m_mean"] for r in curve]

    ax1.plot(fk, fda, "o--", color="#5d6d7e", label="Fixed k seeds")
    ax1.plot(mk, mda, "s-", color="#1b4f72", label="Grid-DP stopping MDP")
    ax1.annotate("1.34 pairs/A-B\n(1B DA 0.845;\nCIs cross 0)", xy=(1.34, 0.8454), xytext=(1.85, 0.838),
                 arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=7.6)
    ax1.set_xlabel("Avg seed pairs (isolated A/B comparison)")
    ax1.set_ylabel("1B decision accuracy")
    ax1.set_ylim(0.818, 0.854)
    ax1.set_title("A. 1B transfer (differences within CI)")
    ax1.legend(frameon=False, loc="lower right")

    ax2.plot(fk, ferr, "o--", color="#5d6d7e", label="Fixed k seeds")
    ax2.plot(mk, merr, "s-", color="#c0392b", label="Grid-DP stopping MDP")
    ax2.annotate("1.34 pairs:\n1.09% error\n(-55% vs k=3)", xy=(1.34, 0.0109), xytext=(1.70, 0.009),
                 arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=7.6)
    ax2.set_xlabel("Avg seed pairs (isolated A/B comparison)")
    ax2.set_ylabel("Error vs 300M 3-seed mean")
    ax2.set_ylim(-0.003, 0.078)
    ax2.set_title("B. Within-scale 300M seed error cut")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "fig3_stopping_mdp.pdf")
    fig.savefig(OUT / "fig3_stopping_mdp.png", dpi=200)
    plt.close(fig)


def fig4_delphi_11rung():
    dw = json.loads((RES / "delphi_wandb.json").read_text())
    slugs = list(dw["rungs"].keys())
    logc = [math.log10(dw["rungs"][s]["flops"]) for s in slugs]
    p16_mix = [dw["rungs"][s]["paloma_16"]["sd_3seed"] for s in slugs]
    p16_same = [dw["rungs"][s]["paloma_16"]["sd_42_62746"] for s in slugs]
    p14_same = [dw["rungs"][s]["paloma_14"]["sd_42_62746"] for s in slugs]
    gsm7 = [dw["rungs"][s]["hinted_gsm8k_sd"]["logit_mix@0.7"] for s in slugs]
    gsm_m = [dw["rungs"][s]["hinted_gsm8k_sd"]["mask@0.5"] for s in slugs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    ax1.plot(logc, p16_mix, "o--", color="#95a5a6", label="Paloma-16 (3-seed, mixed drift)")
    ax1.plot(logc, p16_same, "s-", color="#1b4f72", label="Paloma-16 (same-code 42 vs 62746)")
    ax1.plot(logc, p14_same, "^-", color="#1e8449", label="Paloma-14 (no ptb/wt103, same-code)")
    ax1.set_xlabel(r"$\log_{10}(\mathrm{Training\ FLOPs})$")
    ax1.set_ylabel("Seed SD (Paloma macro loss)")
    ax1.set_title("A. Delphi 11-rung Paloma SD and drift")
    ax1.legend(frameon=False, fontsize=7.5, loc="upper right")

    ax2.plot(logc, gsm7, "o-", color="#c0392b", label="Hinted GSM8K (logit_mix@0.7)")
    ax2.plot(logc, gsm_m, "s--", color="#d35400", label="Hinted GSM8K (mask@0.5)")
    ax2.set_xlabel(r"$\log_{10}(\mathrm{Training\ FLOPs})$")
    ax2.set_ylabel("Seed SD (fraction solved)")
    ax2.set_ylim(0, 0.122)
    ax2.set_title("B. Hinted GSM8K seed SD across 11 rungs")
    ax2.legend(frameon=False, fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "fig4_delphi_11rung_drift_and_noise.pdf")
    fig.savefig(OUT / "fig4_delphi_11rung_drift_and_noise.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig1_eval_selection()
    fig2_random_effects_and_fpr()
    fig3_stopping_mdp()
    fig4_delphi_11rung()
    print("Generated 4 figures in", OUT)
