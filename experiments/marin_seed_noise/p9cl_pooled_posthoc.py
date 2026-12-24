"""Post hoc, exploratory: deletion test pooled over the three swarms.

Pools Part 9 analysis C (Qwen3) and Part 9C-L (both Llama swarms): the
Spearman of each deletion's BPB change with its accuracy change, weighted by
the number of deletions. The pooling was chosen after the per-swarm results
were seen, so no p-value here is confirmatory. It also splits OBE Easy BPB
into the 25 tasks that are BPB versions of the 25 accuracy units (20 of them
form the accuracy target) and the 26 math and code tasks, because the shared
tasks measure partly the same questions as the target.
Usage: python p9cl_pooled_posthoc.py -> results/p9cl_pooled_posthoc.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p9_swarm  # noqa: E402
import p9cl_analysis  # noqa: E402

OUT = HERE / "results/p9cl_pooled_posthoc.json"
SW = p9_swarm.SWARMS
MET = ["uncheatable", "obe_easy_bpb", "obe_shared25", "obe_other26"]
PAIRS = [("obe_easy_bpb", "uncheatable"), ("obe_shared25", "uncheatable"),
         ("obe_other26", "uncheatable"), ("obe_shared25", "obe_other26")]
N_PERM, N_BOOT, SEED = 20000, 20000, 7

old = json.loads((HERE / "results/p9_units.json").read_text())
new = json.loads((HERE / "results/p9cl_units.json").read_text())
full = {k: v for k, v in new.items() if sum(u[3] for u in v["units"].values()) == 68830}
assert not set(old) & set(full)
units = {**old, **full}
res9 = p9cl_analysis.run_part9(units)
keep = res9["kept_units"]
acc_units = sorted(units["llama_200m_6b/proportional_repeat_00"]["units"])

D, TASKS = {}, {}
for sw in SW:
    md = p9_swarm.mariner(sw)
    obe = [c[5:] for c in next(iter(md.values())) if c.startswith("bpb__")
           and "uncheatable" not in c and c != "bpb__obe_easy"]
    shared = [t for t in obe if t in acc_units]
    other = [t for t in obe if t not in acc_units]
    assert (len(obe), len(shared), len(other)) == (51, 25, 26), (sw, len(obe), len(shared))
    TASKS[sw] = {"shared25": shared, "other26": other}
    cols = {"uncheatable": ["uncheatable"], "obe_easy_bpb": ["obe_easy"],
            "obe_shared25": shared, "obe_other26": other}
    acc = lambda lab: float(np.mean([units[f"{sw}/{lab}"]["units"][u][0] for u in keep]))
    bpb = lambda lab, m: -float(np.mean([float(md[lab]["bpb__" + c]) for c in cols[m]]))
    base = [r for r in p9_swarm.REPS + ["baseline_proportional"] if f"{sw}/{r}" in units]
    assert len(base) == 11, (sw, len(base))
    dels = sorted(k.split("/")[1] for k in units if k.startswith(sw + "/deletion_"))
    D[sw] = {"dels": dels, "dy": np.array([acc(d) for d in dels]) - np.mean([acc(b) for b in base])}
    for m in MET:
        D[sw][m] = np.array([bpb(d, m) for d in dels]) - np.mean([bpb(b, m) for b in base])
    for m in ["uncheatable", "obe_easy_bpb"]:
        rho = stats.spearmanr(D[sw][m], D[sw]["dy"])[0]
        assert abs(rho - res9["C_deletions"][sw][m]["spearman"]) < 1e-9, (sw, m, rho)


# Within the 10 repeats: does accuracy move with each BPB through seed noise?
COUPLING = {}
for sw in SW:
    md = p9_swarm.mariner(sw)
    a = np.array([np.mean([units[f"{sw}/{r}"]["units"][u][0] for u in keep]) for r in p9_swarm.REPS])
    row = {"seed_sd_acc": float(a.std(ddof=1)), "sd_deletion_acc": float(np.std(D[sw]["dy"], ddof=1))}
    for name, cs in [("obe_shared25", TASKS[sw]["shared25"]), ("obe_other26", TASKS[sw]["other26"])]:
        x = np.array([-np.mean([float(md[r]["bpb__" + c]) for c in cs]) for r in p9_swarm.REPS])
        row[f"pearson_acc_{name}"] = float(stats.pearsonr(a, x)[0])
    COUPLING[sw] = row


def rk(x):
    return stats.rankdata(x)


def analyse(drop=()):
    rng = np.random.default_rng(SEED)
    S = {}
    for sw in SW:
        idx = [i for i, d in enumerate(D[sw]["dels"]) if d not in drop]
        S[sw] = {k: (np.asarray(D[sw][k])[idx] if k != "dels" else [D[sw]["dels"][i] for i in idx])
                 for k in ["dels", "dy"] + MET}
    ns = np.array([len(S[sw]["dy"]) for sw in SW])
    common = sorted(set.intersection(*[set(S[sw]["dels"]) for sw in SW]))
    pos = {sw: np.array([S[sw]["dels"].index(d) for d in common]) for sw in SW}
    R = {sw: {k: rk(S[sw][k]) for k in ["dy"] + MET} for sw in SW}

    def stat(R, perm=None):
        out = {}
        for m in MET:
            r = [np.corrcoef(R[sw][m], R[sw]["dy"] if perm is None else R[sw]["dy"][perm[i]])[0, 1]
                 for i, sw in enumerate(SW)]
            out[m] = float(np.average(r, weights=ns))
        for a, b in PAIRS:
            out[f"{a}-{b}"] = out[a] - out[b]
        return out

    out = {"dropped": list(drop), "n": dict(zip(SW, map(int, ns))), "n_common": len(common), "per_swarm": {}}
    for sw in SW:
        out["per_swarm"][sw] = {m: dict(zip(["rho", "p"], map(float, stats.spearmanr(S[sw][m], S[sw]["dy"]))))
                                for m in MET}
    obs = stat(R)
    pooled = {k: {"mean_rho_n_weighted": v} for k, v in obs.items()}
    w = (ns - 3) / 1.06  # Fieller-Hartley-Pearson variance of Spearman z
    for m in MET:
        z = np.arctanh([out["per_swarm"][sw][m]["rho"] for sw in SW])
        zb, se = float(np.sum(w * z) / w.sum()), float(1 / math.sqrt(w.sum()))
        pooled[m]["fisher_fixed"] = {"rho": math.tanh(zb), "p_two_sided": float(2 * stats.norm.sf(abs(zb / se))),
                                     "ci95": [math.tanh(zb - 1.96 * se), math.tanh(zb + 1.96 * se)]}
    # Accuracy permuted within each swarm, independently across swarms.
    p_ind = [stat(R, [rng.permutation(n) for n in ns]) for _ in range(N_PERM)]
    # Bucket labels permuted jointly across swarms (keeps cross-swarm dependence).
    p_joint = []
    for _ in range(N_PERM):
        p = rng.permutation(len(common))
        perm = []
        for sw in SW:
            f = np.arange(len(S[sw]["dels"]))
            f[pos[sw]] = pos[sw][p]
            perm.append(f)
        p_joint.append(stat(R, perm))
    for m in MET:
        a, b = np.array([s[m] for s in p_ind]), np.array([s[m] for s in p_joint])
        pooled[m]["p_perm_within_swarm"] = float(np.mean(np.abs(a) >= abs(obs[m]) - 1e-12))
        pooled[m]["p_perm_joint_buckets"] = float(np.mean(np.abs(b) >= abs(obs[m]) - 1e-12))
    # Paired difference: swap the two metrics' ranks per bucket, in all swarms.
    for a, b in PAIRS:
        k = f"{a}-{b}"
        sims = []
        for _ in range(N_PERM):
            f = rng.random(len(common)) < 0.5
            Rs = {}
            for sw in SW:
                g = np.zeros(len(S[sw]["dels"]), bool)
                g[pos[sw]] = f
                Rs[sw] = {**R[sw], a: np.where(g, R[sw][b], R[sw][a]), b: np.where(g, R[sw][a], R[sw][b])}
            sims.append(stat(Rs)[k])
        pooled[k]["p_perm_swap_joint"] = float(np.mean(np.abs(sims) >= abs(obs[k]) - 1e-12))
    # Cluster bootstrap over buckets, the same draw in all swarms.
    allb = sorted(set().union(*[S[sw]["dels"] for sw in SW]))
    boots = []
    for _ in range(N_BOOT):
        draw = [allb[j] for j in rng.choice(len(allb), len(allb))]
        Rb = {}
        for sw in SW:
            ix = np.array([S[sw]["dels"].index(d) for d in draw if d in S[sw]["dels"]])
            Rb[sw] = {k: rk(S[sw][k][ix]) for k in ["dy"] + MET}
        nb = np.array([len(Rb[sw]["dy"]) for sw in SW])
        o = {m: float(np.average([np.corrcoef(Rb[sw][m], Rb[sw]["dy"])[0, 1] for sw in SW], weights=nb))
             for m in MET}
        boots.append({**o, **{f"{a}-{b}": o[a] - o[b] for a, b in PAIRS}})
    for k in pooled:
        v = [s[k] for s in boots if not math.isnan(s[k])]
        pooled[k]["cluster_boot_ci95"] = [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    out["pooled"] = pooled
    return out


res = {"label": "post hoc, exploratory: pooling and the OBE Easy task split were chosen after the "
                "per-swarm Part 9 and 9C-L results were seen",
       "reference": "mean of the 10 repeats and baseline_proportional (11 runs) per swarm",
       "kept_units": keep, "obe_tasks": TASKS[SW[0]],
       "obe_tasks_same_in_all_swarms": all(TASKS[sw] == TASKS[SW[0]] for sw in SW),
       "repeat_coupling": COUPLING,
       "n_perm": N_PERM, "n_boot": N_BOOT, "seed": SEED,
       "all": analyse(), "without_synth_qa": analyse(drop=("deletion_dolmino_synth_qa",))}
OUT.write_text(json.dumps(res, indent=1) + "\n")
for k in ["all", "without_synth_qa"]:
    print(k)
    for m, v in res[k]["pooled"].items():
        print(f"  {m:28s} rho {v['mean_rho_n_weighted']:+.3f}", {x: y for x, y in v.items() if x != "mean_rho_n_weighted"})
