# Post hoc (Part 24 review, December 10): not preregistered.
# Independent re-derivation of Part 24. Does not import p24_analysis.py.
import csv, hashlib, json, sys
from itertools import combinations
from pathlib import Path
import numpy as np

SN = Path(__file__).resolve().parents[1]
MD = SN.parent / "marin_mixture_research/data/mariner-data/data"
S, M = "llama_160m_1p2b", "qwen3_360m_1p6b"

def table(sw):
    with open(MD / f"swarm_{sw}" / f"swarm_{sw}.csv") as f:
        return {r["run_label"]: r for r in csv.DictReader(f)}

RS, RM = table(S), table(M)
P9 = json.loads((SN / "results/p9_units.json").read_text())
NEW = json.loads((SN / "results/p24_units.json").read_text())
KEEP = json.loads((SN / "results/p9_swarm.json").read_text())["kept_units"]
tot = lambda v: sum(x[3] for x in v["units"].values())

# 24.2 test set, built from scratch
sampled = sorted(k for k in RS if RS[k]["design_kind"] == "sampled" and k in RM and RM[k]["design_kind"] == "sampled")
seen = [k for k in sampled if f"{S}/{k}" in P9 and tot(P9[f"{S}/{k}"]) == 68830]
order = [f"run_{i:05d}" for i in np.random.default_rng(221).permutation(np.arange(2, 240))]
fresh = [k for k in order if k in set(sampled) and k not in set(seen)]
sha = hashlib.sha256(",".join(fresh).encode()).hexdigest()
runs_txt = (SN / "pod/p24/runs.txt").read_text().split()

# 24.9 analysed set
ok = {k.split("/")[1] for k, v in NEW.items() if tot(v) == 68830 and v.get("scorer") == "official"}
prefix = []
for k in fresh:
    if k not in ok:
        break
    prefix.append(k)
after_gap = [k for k in fresh[len(prefix):] if k in ok]
missing = [k for k in fresh if k not in ok]

# 24.4 groups and splits, written by hand (not the script's GROUP lambda)
def grp(u):
    for p, g in (("arc_", "arc"), ("mmlu_", "mmlu"), ("basic_skills_", "basic_skills")):
        if u.startswith(p):
            return g
    return u
groups = sorted({grp(u) for u in KEEP})
splits = []
for c in combinations(groups, 7):
    a = [u for u in KEEP if grp(u) in c]
    b = [u for u in KEEP if grp(u) not in c]
    splits.append((a, b))

def conc(p, t):
    # share-of-pairs matrix: 1 same order, 0 opposite, 0.5 tie; diagonal 0
    dp = np.sign(p[:, None] - p[None, :]); dt = np.sign(t[:, None] - t[None, :])
    s = dp * dt
    v = (s + 1) / 2
    np.fill_diagonal(v, 0.0)
    return v

def build(labels, acc_src):
    n = len(labels)
    accS = np.array([[acc_src[f"{S}/{k}"]["units"][u][0] for u in KEEP] for k in labels])
    accM = np.array([[P9[f"{M}/{k}"]["units"][u][0] for u in KEEP] for k in labels])
    bpbU = {u: np.array([-float(RS[k][f"bpb__{u}"]) for k in labels]) for u in KEEP}
    unc = np.array([-float(RS[k]["bpb__uncheatable"]) for k in labels])
    obe = np.array([-float(RS[k]["bpb__obe_easy"]) for k in labels])
    ix = {u: i for i, u in enumerate(KEEP)}
    names = ["acc_a", "unc", "obe", "skill_a", "acc_b", "task_b", "qwen_a", "acc_all20"]
    V = {k: np.zeros((n, n)) for k in names}
    per = {k: [] for k in names}
    for a, b in splits:
        ia, ib = [ix[u] for u in a], [ix[u] for u in b]
        t = accM[:, ib].mean(1)
        p = {"acc_a": accS[:, ia].mean(1), "unc": unc, "obe": obe,
             "skill_a": np.mean([bpbU[u] for u in a], 0), "acc_b": accS[:, ib].mean(1),
             "task_b": np.mean([bpbU[u] for u in b], 0), "qwen_a": accM[:, ia].mean(1), "acc_all20": accS.mean(1)}
        for k in names:
            v = conc(p[k], t)
            V[k] += v / len(splits)
            per[k].append(v.sum() / (n * n - n))
    return V, {k: np.array(x) for k, x in per.items()}

def boot_weights(n, seed=221, b=2000):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(b)]

def boot_stat(V, draws):
    # direct form: sum over ordered pairs of draws that are different mixtures
    n = len(next(iter(V.values())))
    out = {k: np.empty(len(draws)) for k in V}
    for j, d in enumerate(draws):
        w = np.bincount(d, minlength=n).astype(float)
        den = w.sum() ** 2 - (w ** 2).sum()
        for k, v in V.items():
            out[k][j] = w @ v @ w / den
    return out

def summary(labels, acc_src, seed=221, b=2000):
    n = len(labels)
    V, per = build(labels, acc_src)
    A = {k: v.sum() / (n * n - n) for k, v in V.items()}
    bs = boot_stat(V, boot_weights(n, seed, b))
    q = lambda x: (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))
    res = {"n": n, "A": {k: (float(A[k]),) + q(bs[k]) for k in V}}
    for name, p, c in [("D_primary", "acc_a", "unc"), ("D_obe_easy", "acc_a", "obe"), ("D_same_skill", "acc_a", "skill_a"),
                       ("D_same_task_vs_unc", "acc_b", "unc"), ("D_same_task_vs_task_bpb", "acc_b", "task_b")]:
        lo, hi = q(bs[p] - bs[c])
        w = hi - lo
        lab = ("not answered at the preregistered width" if n < 100 or not np.isfinite(w) or w > 0.1 else
               "accuracy ranks better" if lo > 0 else "BPB ranks better" if hi < 0 else "no difference outside the interval")
        res[name] = {"D": float(A[p] - A[c]), "lo": lo, "hi": hi, "width": w, "label": lab,
                     "split_range95": q(per[p] - per[c]), "boot_sd": float(np.std(bs[p] - bs[c], ddof=1)),
                     "share_boot_below_0": float(np.mean(bs[p] - bs[c] < 0))}
    return res, V, per

if __name__ == "__main__":
    print("sampled", len(sampled), "seen", len(seen), "fresh", len(fresh), "sha", sha)
    print("fresh == runs.txt", fresh == runs_txt, "| groups", len(groups), "splits", len(splits), "| kept units", len(KEEP))
    print("half sizes (units in A):", sorted({len(a) for a, _ in splits}))
    print("complete", len(ok), "prefix", len(prefix), "after gap", after_gap, "missing", missing)
    print("positions of missing in order:", [fresh.index(k) for k in missing])
    src = {**P9, **NEW}
    res, V, per = summary(prefix, src)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for k, v in res["A"].items():
        print(f"A {k:10s} {v[0]:.4f} ({v[1]:.4f} to {v[2]:.4f})")
    for k in ("D_primary", "D_obe_easy", "D_same_skill", "D_same_task_vs_unc", "D_same_task_vs_task_bpb"):
        d = res[k]
        print(f"{k:26s} D={d['D']:+.6f} ({d['lo']:+.6f} to {d['hi']:+.6f}) width {d['width']:.6f} {d['label']} | split95 {d['split_range95'][0]:+.3f} to {d['split_range95'][1]:+.3f} | boot sd {d['boot_sd']:.4f} | P(D*<0) {d['share_boot_below_0']:.3f}")
    # compare with the script's JSON
    F = json.loads((SN / "results/p24_analysis.json").read_text())["final"]
    mp = {"D_primary": "D_primary", "D_obe_easy": "D_obe_easy", "D_same_skill": "D_same_skill",
          "D_same_task_vs_unc": "D_same_task_vs_uncheatable", "D_same_task_vs_task_bpb": "D_same_task_vs_same_task_bpb"}
    worst = 0
    for k, kk in mp.items():
        worst = max(worst, abs(res[k]["D"] - F[kk]["D"]), abs(res[k]["lo"] - F[kk]["ci95"][0]), abs(res[k]["hi"] - F[kk]["ci95"][1]))
        assert res[k]["label"] == F[kk]["label"], k
    ma = {"acc_a": "accuracy_half_a", "unc": "uncheatable_bpb", "obe": "obe_easy_bpb", "skill_a": "skill_bpb_half_a",
          "acc_b": "accuracy_half_b_shares_problems", "task_b": "task_bpb_half_b_shares_problems", "qwen_a": "qwen3_own_half_a",
          "acc_all20": "accuracy_all20_shares_problems"}
    for k, kk in ma.items():
        f = F["A_vs_qwen3_accuracy_half_b"][kk]
        worst = max(worst, abs(res["A"][k][0] - f["A"]), abs(res["A"][k][1] - f["ci95"][0]), abs(res["A"][k][2] - f["ci95"][1]))
    print("max abs difference from p24_analysis.json final (D, A, interval ends):", worst)
    print("prefix/missing match JSON:", F["prefix"] == len(prefix), F["missing"] == missing, F["complete_outside_prefix"] == len(after_gap))
