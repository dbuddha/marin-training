"""Q5 forest plot: accuracy minus BPB decision accuracy across Parts 9, 24, 28, 29.

Reads only experiments/marin_seed_noise/results/*.json and writes into this
folder. Run from the repo root:
  uv run --with matplotlib python report/figures/make_q5_forest.py
"""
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


p9 = load("p9_swarm")["A_decision"]["contrasts"]
tc = load("transfer_checks")["q5_disjoint_tasks"]
p24 = load("p24_analysis")["final"]
p28 = load("p28_analysis")["final"]
p29 = load("p29_older_swarm")["final"]

# Part 9 reports BPB minus accuracy; flip it so every row is accuracy minus BPB.
d9, lo9, hi9 = p9["uncheatable minus acc_macro"]
rows = [
    ("Part 9, same tasks\n(prereg.)", -d9, -hi9, -lo9, None),
    ("Part 9, disjoint halves\n(exploratory)", tc["accuracy_minus_perplexity"], *tc["ci95"], None),
    ("Part 24, Llama160M to Qwen3\n(prereg.)", p24["D_primary"]["D"], *p24["D_primary"]["ci95"],
     (p24["D_same_skill"]["D"], *p24["D_same_skill"]["ci95"])),
    ("Part 28, Qwen3 to Llama200M\n(prereg.)", p28["D_primary"]["D"], *p28["D_primary"]["ci95"],
     (p28["D_same_skill"]["D"], *p28["D_same_skill"]["ci95"])),
    ("Part 29, older swarm\n(prereg., provisional)", p29["D_primary"]["D"], *p29["D_primary"]["ci95"],
     (p29["D_same_skill"]["D"], *p29["D_same_skill"]["ci95"])),
]

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.25, 2.5))
for i, (label, d, lo, hi, skill) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.errorbar(d, y + 0.12, xerr=[[d - lo], [hi - d]], fmt="o", color="#1b4f72", ms=3.5, capsize=2,
                label="vs Uncheatable BPB" if i == 0 else None)
    if skill is not None:
        s, slo, shi = skill
        ax.errorbar(s, y - 0.12, xerr=[[s - slo], [shi - s]], fmt="s", color="#c0392b", ms=3, capsize=2,
                    label="vs same-skill BPB" if i == 2 else None)
ax.axvline(0, color="#555555", lw=0.8, ls="--")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.5)
ax.set_xlabel("D (accuracy minus BPB), 95% CI")
ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.22, 1.14), ncol=2)
fig.tight_layout()
fig.savefig(OUT / "fig5_q5_forest.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig5_q5_forest.png", dpi=200, bbox_inches="tight")
print("wrote", OUT / "fig5_q5_forest.pdf")
