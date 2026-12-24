import csv
import json
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parents[1]
E = V.parents[3] / "experiments" / "marin_seed_noise"
R = E / "results"

runs = list(csv.DictReader(open(E / "ledger" / "runs_part7.csv")))
grid = [[None] * 6 for _ in range(6)]
for r in runs:
    if r["phase"] == "7A" and r["arm"] == "grid_6x6":
        grid[int(r["init_seed"])][int(r["data_seed"])] = float(r["paloma16_final"])
assert all(v is not None for row in grid for v in row)

p7 = json.loads((R / "part7_controlled_pretrain.json").read_text())["part7a_d512_5component"]
c16, cin = p7["crossed_6x6_paloma16"], p7["crossed_6x6_indomain"]

sw = json.loads((R / "p9_swarm.json").read_text())
U = json.loads((R / "p9_units.json").read_text())
keep = sw["kept_units"]
md = {r["run_label"]: r for r in csv.DictReader(open(E.parent / "marin_mixture_research/data/mariner-data/data/swarm_qwen3_360m_1p6b/swarm_qwen3_360m_1p6b.csv"))}
qwen = []
for k, v in U.items():
    if not k.startswith("qwen3_360m_1p6b/run_") or sum(u[3] for u in v["units"].values()) != 68830:
        continue
    lab = k.split("/", 1)[1]
    qwen.append([round(float(md[lab]["bpb__uncheatable"]), 5), round(float(np.mean([v["units"][u][0] for u in keep])), 5)])
rho = float(np.corrcoef(np.argsort(np.argsort([q[0] for q in qwen])), np.argsort(np.argsort([q[1] for q in qwen])))[0, 1])

A = sw["A_decision"]
D = {
    "grid": grid, "grid_shares": {"init": c16["share_init"], "data": c16["share_data"], "inter": c16["share_inter"]},
    "grid_sd": c16["total_sd"], "grid_sd_inter": c16["sd_inter"],
    "indomain_shares": {"init": cin["share_init"], "data": cin["share_data"], "inter": cin["share_inter"]},
    "qwen": qwen, "qwen_spearman_neg_bpb": -rho,
    "llama": {"n": A["n_mixtures"], "pairs": A["pairs"], "unc": A["accuracy"]["uncheatable"], "obe": A["accuracy"]["obe_easy_bpb"],
              "acc": A["accuracy"]["acc_macro"], "diff": A["contrasts"]["uncheatable minus acc_macro"]},
    "same48": {k: sw["B_matched_prefix"][k]["uncheatable"] for k in ["llama_200m_6b", "qwen3_360m_1p6b"]},
    "qwen_all": sw["B_same_scale"]["qwen3_360m_1p6b"]["uncheatable"]["agree_with_acc"],
}
p24 = json.loads((R / "p24_analysis.json").read_text())["final"]
p28 = json.loads((R / "p28_analysis.json").read_text())["final"]
D["p24"] = {
    "n": p24["mixtures"],
    "acc": p24["A_vs_qwen3_accuracy_half_b"]["accuracy_half_a"]["A"],
    "unc": p24["A_vs_qwen3_accuracy_half_b"]["uncheatable_bpb"]["A"],
    "same_skill_bpb": p24["A_vs_qwen3_accuracy_half_b"]["skill_bpb_half_a"]["A"],
    "d_unc": [p24["D_primary"]["D"], *p24["D_primary"]["ci95"]],
    "d_ss": [p24["D_same_skill"]["D"], *p24["D_same_skill"]["ci95"]],
}
D["p28"] = {
    "n": p28["mixtures"],
    "acc": p28["A_vs_llama200_accuracy_half_b"]["qwen3_accuracy_half_a"]["A"],
    "unc": p28["A_vs_llama200_accuracy_half_b"]["qwen3_uncheatable_bpb"]["A"],
    "d_unc": [p28["D_primary"]["D"], *p28["D_primary"]["ci95"]],
}
W = json.loads((R / "delphi_wandb.json").read_text())["rungs"]
D["delphi_mixed"] = {k: str(v["mixed_codebase"]) == "True" for k, v in W.items()}
assert sum(D["delphi_mixed"].values()) == 8
D["q1"] = [
    {"name": "DataDecide 300M → 1B", "sub": "276 pairs · single eval: HellaSwag log-prob", "avg": 0.822, "one": 0.570, "ceil": 0.909, "ci": [-0.447, -0.048]},
    {"name": "DataDecide 150M → 1B", "sub": "same pick · interval crosses 0", "avg": 0.797, "one": 0.600, "ceil": 0.909, "ci": [-0.398, 0.030]},
    {"name": "Swarm 160M → 200M/6B · OBE Easy", "sub": "51 tasks · 28,203 pairs · single: SciQ", "avg": 0.811, "one": 0.520, "ceil": 0.965, "ci": [-0.338, -0.243]},
    {"name": "Swarm 160M → 200M/6B · Uncheatable", "sub": "7 corpora · single: BBC News", "avg": 0.822, "one": 0.513, "ceil": None, "ci": [-0.354, -0.265]},
    {"name": "Swarm · disjoint task halves", "sub": "control: target uses the other half · SciQ", "avg": 0.776, "one": 0.529, "ceil": None, "ci": [-0.295, -0.197]},
]
D["fpr"] = [
    {"name": "Swarm Llama 160M / 1.2B", "sub": "10 seeds · 45 pairs", "u": 13.3, "p": 84.4},
    {"name": "Swarm Llama 200M / 6B", "sub": "10 seeds · 45 pairs", "u": 4.4, "p": 86.7},
    {"name": "Swarm Qwen3 360M / 1.6B", "sub": "data seed only · 45 pairs", "u": 6.7, "p": 75.6},
    {"name": "Delphi GSM8K BPB", "sub": "same-code seeds · 11 budgets", "u": 27, "p": 73},
    {"name": "DataDecide 300M log-prob", "sub": "exploratory · 72 pairs", "u": 27.8, "p": 81.9},
]
D["blind"] = [
    {"name": "Oracle (fit to held-out)", "all": 85.3, "trim": 79.7}, {"name": "Constant from small budgets", "all": 79.5, "trim": 75.8},
    {"name": "Seed SD = c × item SE", "all": 76.9, "trim": 75.7}, {"name": "Item SE", "all": 75.1, "trim": 73.9},
    {"name": "Power law in compute", "all": -333.4, "trim": 55.7},
]
(V / "site" / "data.js").write_text("window.DATA = " + json.dumps(D) + ";\n")

print("qwen points", len(qwen), "spearman(acc, -bpb)", round(-rho, 3), "agree all", round(D["qwen_all"], 3))
print("grid min/max", min(map(min, grid)), max(map(max, grid)))
print("shares p16", {k: round(100 * v, 1) for k, v in D["grid_shares"].items()}, "indomain", {k: round(100 * v, 1) for k, v in D["indomain_shares"].items()})
print("llama", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in D["llama"].items()})
print("same48", D["same48"], "disagree range", round(100 * (1 - max(D["same48"].values()))), round(100 * (1 - min(D["same48"].values()))))
print("seed pairs saved vs 3", round(100 * (1 - 1.34 / 3), 1))
print("calibrated FPR", round(100 * 22 / 72, 1), round(100 * 1 / 72, 1))
