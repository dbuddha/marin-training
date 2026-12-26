"""Rebuild the Q5 plot from saved results with uv run python report/figures/make_q5_forest.py."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments" / "marin_seed_noise" / "results"
OUT = Path(__file__).resolve().parent


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def intervals():
    p9 = load("p9_swarm")["A_decision"]
    split = load("transfer_checks")["q5_disjoint_tasks"]
    # Part 9 stores BPB minus accuracy. Reverse both the sign and the limits.
    d, lo, hi = p9["contrasts"]["uncheatable minus acc_macro"]
    yield f"Part 9   Same tasks\n{p9['n_mixtures']} mixtures, modified", (-d, -hi, -lo), None
    yield (f"Part 9   Split tasks\n{split['mixtures']} mixtures, exploratory",
           (split["accuracy_minus_perplexity"], *split["ci95"]), None)
    for name, title, status in [
        ("p24_analysis", "Part 24   Llama to Qwen3", "prereg."),
        ("p28_analysis", "Part 28   Qwen3 to Llama", "prereg."),
        ("p29_older_swarm", "Part 29   Older swarm", "provisional"),
    ]:
        result = load(name)["final"]
        primary = result["D_primary"]
        skill = result["D_same_skill"]
        yield (f"{title}\n{result['mixtures']} mixtures, {status}",
               (primary["D"], *primary["ci95"]), (skill["D"], *skill["ci95"]))


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.linewidth": 0.6,
                         "xtick.major.size": 2, "ytick.major.size": 0})
    rows = list(intervals())
    fig, ax = plt.subplots(figsize=(4.12, 2.45))
    fig.subplots_adjust(left=0.37, right=0.985, top=0.88, bottom=0.18)
    ax.axvline(0, color="#526573", lw=0.8, ls="--")
    for i, (_, primary, skill) in enumerate(rows):
        if i:
            ax.axhline(i - 0.5, color="#D5DEE3", lw=0.5)
        for values, offset, shape, color, label in [
            (primary, -0.17 if skill else 0, "o", "#145880", "Accuracy vs Uncheatable BPB"),
            (skill, 0.17, "s", "#B0401D", "Accuracy vs same-skill BPB"),
        ]:
            if values is None:
                continue
            d, lo, hi = values
            ax.errorbar(d, i + offset, xerr=[[d - lo], [hi - d]], fmt=shape, color=color,
                        lw=1.1, ms=4, capsize=2, label=label)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set(ylim=(len(rows) - 0.5, -0.5), xlim=(-0.105, 0.255))
    ax.set_xticks([-0.1, 0, 0.1, 0.2], ["−0.1", "0", "+0.1", "+0.2"])
    ax.set_xlabel("Decision accuracy gap, D (95% CI)")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=2, frameon=False,
               borderaxespad=0)
    meta = {"Author": "Deepak Buddha", "Title": "Ranking recipes by accuracy or bits per byte"}
    fig.savefig(OUT / "fig5_q5_forest.pdf", metadata={**meta, "CreationDate": None})
    fig.savefig(OUT / "fig5_q5_forest.png", dpi=300, metadata=meta)
    plt.close(fig)


if __name__ == "__main__":
    main()
