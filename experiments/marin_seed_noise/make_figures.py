"""Rebuild the study figures from the saved results, with no source downloads."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
NOTES = ROOT / "notes" / "marin" / "final" / "figures"
REPORT = ROOT / "report" / "figures"
PAPER = ROOT / "paper" / "figures"

BLUE, RUST, SLATE = "#145880", "#B0401D", "#526573"
INK, GRID = "#202D35", "#D5DEE3"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.6,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "legend.columnspacing": 1,
    "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.1,
    "lines.markersize": 4.2,
    "pdf.fonttype": 42,
})


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def save(fig, out, name, title):
    meta = {"Author": "Deepak Buddha", "Title": title}
    fig.savefig(out / f"{name}.pdf", metadata={**meta, "CreationDate": None})
    fig.savefig(out / f"{name}.png", dpi=300, metadata=meta)
    plt.close(fig)


def fig1_eval_selection(out):
    dd = load("eval_selection")["300M/k1"]
    swarm = load("swarm_selection")["3A"]
    rows = [swarm[t]["accuracy"] for t in ("T1", "T2", "T3")]
    labels = ["DataDecide", "T1  OBE Easy", "T2  Uncheatable", "T3  Split tasks"]
    rules = [
        ("Average", dd["aggregate"], "R1", "o", BLUE),
        ("Highest SNR", dd["snr_selected"], "R2", "D", RUST),
        ("Best in hindsight", dd["hindsight_best"][1], "R4", "s", SLATE),
    ]
    fig, ax = plt.subplots(figsize=(3.25, 1.76))
    fig.subplots_adjust(left=0.315, right=0.98, bottom=0.23, top=0.83)
    y = np.arange(len(labels))
    ax.grid(axis="x")
    ax.axvline(0.5, color=SLATE, ls="--", lw=0.8)
    for boundary in y[1:] - 0.5:
        ax.axhline(boundary, color=GRID, lw=0.5)
    for (name, first, key, shape, color), offset in zip(rules, (-0.16, 0, 0.16)):
        values = [first] + [r[key] for r in rows]
        ax.plot(values, y + offset, shape, color=color, label=name)
    ax.set(yticks=y, yticklabels=labels, ylim=(3.5, -0.5), xlim=(0.465, 0.855),
           xticks=[0.5, 0.6, 0.7, 0.8], xlabel="Decision accuracy (chance 0.50)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(loc="upper center", ncol=3, handlelength=0.8)
    save(fig, out, "fig1_eval_selection", "Decision accuracy with one run per recipe")


def fig2_random_effects_and_fpr(out):
    dd = load("random_effects")["datadecide"]["300M"]
    swarm = load("part4_calvin_10seed")
    delphi = load("part5_delphi_11rung")["fpr_11rung_3e18_to_1e22"]
    names = {
        "arc_challenge": "ARC Challenge", "arc_easy": "ARC Easy",
        "boolq": "BoolQ", "csqa": "CSQA", "hellaswag": "HellaSwag",
        "mmlu": "MMLU", "openbookqa": "OpenBookQA", "piqa": "PIQA",
        "socialiqa": "Social IQa", "winogrande": "WinoGrande",
    }
    tasks = dd["tasks"]
    share = "task_seed_share_pooled"
    order = sorted(tasks, key=lambda task: -tasks[task]["acc"][share])
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.68, 2.67))
    fig.subplots_adjust(left=0.19, right=0.965, top=0.795, bottom=0.165, wspace=0.83)
    y = np.arange(len(order))
    for metric, label, offset, shape, color in [
        ("acc", "Accuracy", -0.2, "o", BLUE), ("lpc", "Gold LP", 0.2, "s", RUST)
    ]:
        a.plot([tasks[t][metric][share] for t in order], y + offset, shape,
               color=color, label=label, ms=3.3)
    a.set_yticks(y, [names[t] for t in order])
    a.set_title("A   DataDecide 300M", y=1.145)
    a.set_xlabel("Seed variance from task shift")

    # Only the swarm BPB rows cluster the MT-MBPP translations by problem.
    macro = dd["macro_same_recipe_fpr"]
    rates = [
        ("DD accuracy", macro["acc"], "{}_item_se_fpr"),
        ("DD gold LP", macro["lpc"], "{}_item_se_fpr"),
    ]
    for key, model in [("llama_160m_1p2b", "Llama 160M"), ("llama_200m_6b", "Llama 200M"),
                       ("qwen3_360m_1p6b", "Qwen3 360M")]:
        rates.append((f"{model} BPB", swarm[key]["obe_easy_aggregate"], "{}_item_se_fpr_clustered"))
    for key, label in [
        ("gsm8k/bpb", "GSM8K BPB"), ("hellaswag/gold_lpc", "HellaSwag LP"),
        ("arc_easy/gold_lpc", "ARC Easy LP"), ("arc_easy/acc_norm", "ARC Easy acc."),
        ("hellaswag/acc_norm", "HellaSwag acc."),
    ]:
        rates.append((label, delphi[key], "same_code_{}_fpr"))
    for group in (1.5, 4.5):
        b.axhline(group, color=GRID, lw=0.7, xmin=-0.67, clip_on=False)
    b.axvline(0.05, color=SLATE, ls="--", lw=0.8)
    y = np.arange(len(rates))
    for rule, offset, shape, color in [("unpaired", -0.2, "o", BLUE), ("paired", 0.2, "s", RUST)]:
        values = [scores[fmt.format(rule)] for _, scores, fmt in rates]
        b.plot(values, y + offset, shape, color=color, label=rule.capitalize(), ms=3.3)
    b.set_yticks(y, [label for label, _, _ in rates])
    b.set_title("B   Same-recipe pairs", y=1.145)
    b.set_xlabel("False calls (nominal 5%)")
    for ax in (a, b):
        ax.set(xlim=(-0.03, 1.03), xticks=[0, 0.5, 1], ylim=(len(ax.get_yticks()) - 0.5, -0.5))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, handlelength=0.7)
    save(fig, out, "fig2_paired_fpr_random_effects", "Task-level seed shifts and false calls")


def fig3_stopping_mdp(out):
    mdp = load("stopping_mdp")
    fixed = [mdp["fixed_seed_baselines"][f"k={k}"] for k in (1, 2, 3)]
    curve = sorted(mdp["mdp_pareto_curve"], key=lambda r: r["avg_seed_pairs_isolated_ab"])
    point = next(row for row in curve if row["lambda_cost"] == 0.02)
    pairs = point["avg_seed_pairs_isolated_ab"]
    saving = 1 - pairs / fixed[-1]["avg_seed_pairs"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.4, 2.25))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.76, bottom=0.205, wspace=0.31)
    for ax, metric in [(a, "da_vs_1b"), (b, "error_vs_300m_mean")]:
        ax.grid(axis="y")
        ax.plot([row["avg_seed_pairs"] for row in fixed], [row[metric] for row in fixed],
                "o", color=SLATE, label="Fixed count")
        ax.plot([row["avg_seed_pairs_isolated_ab"] for row in curve],
                [row[metric] for row in curve], "s-", ms=3.4, color=BLUE, label="Stopping policy")
        ax.plot(pairs, point[metric], "D", color=RUST, ms=5, mec="white", mew=0.5,
                label=f"λ = {point['lambda_cost']}")
        ax.set(xticks=[1, 1.5, 2, 2.5, 3], xlim=(0.92, 3.08))
    a.set_title("A   1B decision accuracy")
    b.set_title("B   Error vs 300M mean")
    a.set(ylim=(0.818, 0.854), yticks=[0.82, 0.83, 0.84, 0.85])
    b.set(ylim=(-0.004, 0.084), yticks=[0, 0.02, 0.04, 0.06, 0.08])
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    arrow = {"arrowstyle": "->", "lw": 0.7, "color": RUST, "shrinkB": 4}
    a.annotate(f"{point['da_vs_1b']:.4f} at\n{pairs:.2f} pairs",
               (pairs, point["da_vs_1b"]), (1.98, 0.842), arrowprops=arrow, color=RUST)
    b.annotate(f"{point['error_vs_300m_mean']:.2%} error\n{saving:.0%} fewer pairs\nthan the 3-pair rule",
               (pairs, point["error_vs_300m_mean"]), (1.61, 0.052), arrowprops=arrow, color=RUST,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=3, handlelength=1.8)
    fig.supxlabel("Mean seed pairs per isolated comparison", fontsize=8)
    save(fig, out, "fig3_stopping_mdp", "Stopping on DataDecide at 300M")


def fig4_delphi_11rung(out):
    rungs = sorted(load("delphi_wandb")["rungs"].values(), key=lambda row: row["flops"])
    flops = [row["flops"] for row in rungs]
    fig, (a, b) = plt.subplots(1, 2, figsize=(4.4, 2.54))
    fig.subplots_adjust(left=0.1, right=0.96, top=0.66, bottom=0.2, wspace=0.34)
    for measure, seeds, label, style, color in [
        ("paloma_16", "sd_3seed", "Paloma-16, 3 seeds", "o--", SLATE),
        ("paloma_16", "sd_42_62746", "Paloma-16, 2 seeds", "s-", BLUE),
        ("paloma_14", "sd_42_62746", "Paloma-14, 2 seeds", "^-", RUST),
    ]:
        a.plot(flops, [r[measure][seeds] for r in rungs], style, label=label, color=color, ms=3.4)
    for method, label, style, color in [
        ("logit_mix@0.7", "Logit mixing, 0.7", "s-", BLUE),
        ("mask@0.5", "Masking, 0.5", "o--", RUST),
    ]:
        b.plot(flops, [r["hinted_gsm8k_sd"][method] for r in rungs], style,
               label=label, color=color, ms=3.4)
    a.set(ylim=(-0.00025, 0.006), yticks=[0, 0.002, 0.004, 0.006])
    b.set(ylim=(-0.004, 0.1), yticks=[0, 0.025, 0.05, 0.075, 0.1])
    for ax, name in [(a, "A   Paloma loss SD"), (b, "B   Hinted GSM8K SD")]:
        ax.set_xscale("log")
        ax.set_xticks([1e19, 1e20, 1e21, 1e22], ["10¹⁹", "10²⁰", "10²¹", "10²²"])
        ax.minorticks_off()
        ax.set_title(name, y=1.50)
        ax.grid(axis="y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.485), handlelength=1.9)
    fig.supxlabel("Training FLOPs (log scale)", fontsize=8)
    save(fig, out, "fig4_delphi_11rung_drift_and_noise", "Delphi seed SD at 11 training budgets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", action="store_true",
                        help="update the five report figures and the two shared paper PDFs")
    args = parser.parse_args()
    out = REPORT if args.documents else NOTES
    out.mkdir(parents=True, exist_ok=True)
    fig1_eval_selection(out)
    fig2_random_effects_and_fpr(out)
    fig3_stopping_mdp(out)
    fig4_delphi_11rung(out)
    if args.documents:
        subprocess.run([sys.executable, REPORT / "make_q5_forest.py"], check=True)
        for filename in ("fig1_eval_selection.pdf", "fig2_paired_fpr_random_effects.pdf"):
            shutil.copyfile(REPORT / filename, PAPER / filename)
        print("Updated the report figures and shared paper PDFs.")
    else:
        print("Generated 4 figures in", out)
