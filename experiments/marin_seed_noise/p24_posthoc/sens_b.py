# Post hoc (Part 24 review, December 10): not preregistered.
# Post hoc sensitivity, part B: noise ceilings (reliability) and what a rerun of the 5 missing mixtures could do.
import json, math, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import rederive as R

src = {**R.P9, **R.NEW}
REPS = [f"proportional_repeat_{i:02d}" for i in range(10)]
KEEP = R.KEEP
ix = {u: i for i, u in enumerate(KEEP)}
q = lambda x: (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))
out = {}

def mats(labels, acc_src):
    accS = np.array([[acc_src[f"{R.S}/{k}"]["units"][u][0] for u in KEEP] for k in labels])
    accM = np.array([[R.P9[f"{R.M}/{k}"]["units"][u][0] for u in KEEP] for k in labels])
    bpbU = np.array([[-float(R.RS[k][f"bpb__{u}"]) for u in KEEP] for k in labels])
    unc = np.array([-float(R.RS[k]["bpb__uncheatable"]) for k in labels])
    obe = np.array([-float(R.RS[k]["bpb__obe_easy"]) for k in labels])
    return accS, accM, bpbU, unc, obe

# ---------- B1. reliability, ceilings, noise-adjusted D on the 179 prefix ----------
lab = R.prefix
n = len(lab)
accS, accM, bpbU, unc, obe = mats(lab, src)
repS, repM, repB, repUnc, repObe = mats(REPS, R.P9)
allM = np.array([[R.P9[f"{R.M}/{k}"]["units"][u][0] for u in KEEP] for k in R.sampled])
rel = lambda mix, reps: max(0.0, 1 - np.var(reps, ddof=1) / np.var(mix, ddof=1))
names = ["acc_a", "unc", "obe", "skill_a"]
Bn = 1000
rng = np.random.default_rng(221)
W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(Bn)]).astype(np.float64)
den = n * n - (W ** 2).sum(1)
rs = np.random.default_rng(2401)
RI = rs.integers(0, 10, (Bn, 10))   # resampled S repeats
RJ = rs.integers(0, 10, (Bn, 10))   # resampled M repeats
def wvar(x):  # variance of predictor over each resample (ddof=1)
    m1 = W @ x / n; m2 = W @ (x * x) / n
    return (m2 - m1 ** 2) * n / (n - 1)
pt = {k: {"A": [], "r": [], "ceil": [], "Aadj": [], "clip": 0} for k in names}
rt_all = []
bA = {k: np.zeros(Bn) for k in names}; bAdj = {k: np.zeros(Bn) for k in names}; bRatioNum = {k: np.zeros(Bn) for k in names}; bCeil = {k: np.zeros(Bn) for k in names}
adj = lambda A, rr: 0.5 + np.arcsin(np.clip(np.sin(np.pi * (A - 0.5)) / np.sqrt(np.maximum(rr, 1e-12)), -1, 1)) / np.pi
for a, b in R.splits:
    ia, ib = [ix[u] for u in a], [ix[u] for u in b]
    t = accM[:, ib].mean(1)
    vt_reps = repM[:, ib].mean(1)
    r_t = rel(allM[:, ib].mean(1), vt_reps)
    rt_all.append(r_t)
    r_t_b = np.maximum(0, 1 - np.var(vt_reps[RJ], axis=1, ddof=1) / np.var(allM[:, ib].mean(1), ddof=1))
    P = {"acc_a": (accS[:, ia].mean(1), repS[:, ia].mean(1)), "unc": (unc, repUnc), "obe": (obe, repObe),
         "skill_a": (bpbU[:, ia].mean(1), repB[:, ia].mean(1))}
    for k in names:
        p, reps = P[k]
        v = R.conc(p, t)
        A = v.sum() / (n * n - n)
        r_p = rel(p, reps)
        rr = r_p * r_t
        pt[k]["A"].append(A); pt[k]["r"].append(r_p); pt[k]["ceil"].append(0.5 + math.asin(math.sqrt(rr)) / math.pi)
        raw = math.sin(math.pi * (A - 0.5)) / math.sqrt(max(rr, 1e-12))
        pt[k]["clip"] += abs(raw) > 1
        pt[k]["Aadj"].append(float(adj(np.array(A), np.array(rr))))
        Ab = np.einsum("bi,bi->b", W @ v, W) / den
        r_p_b = np.maximum(0, 1 - np.var(reps[RI], axis=1, ddof=1) / wvar(p))
        rrb = r_p_b * r_t_b
        bA[k] += Ab / len(R.splits)
        bAdj[k] += adj(Ab, rrb) / len(R.splits)
        bCeil[k] += (0.5 + np.arcsin(np.sqrt(rrb)) / np.pi) / len(R.splits)
res = {}
for k in names:
    A = float(np.mean(pt[k]["A"])); c = float(np.mean(pt[k]["ceil"])); Aadj = float(np.mean(pt[k]["Aadj"]))
    res[k] = {"A": A, "reliability_mean": float(np.mean(pt[k]["r"])), "reliability_range": [float(np.min(pt[k]["r"])), float(np.max(pt[k]["r"]))],
              "ceiling": c, "share_of_ceiling": (A - 0.5) / (c - 0.5), "A_noise_adjusted": Aadj, "A_noise_adjusted_ci": q(bAdj[k]),
              "splits_clipped": int(pt[k]["clip"]), "ceiling_ci": q(bCeil[k]),
              "share_of_ceiling_ci": q((bA[k] - 0.5) / (bCeil[k] - 0.5))}
    print(f"{k:8s} A {A:.4f} | reliability {res[k]['reliability_mean']:.3f} ({res[k]['reliability_range'][0]:.3f} to {res[k]['reliability_range'][1]:.3f} over splits) | ceiling {c:.4f} ({res[k]['ceiling_ci'][0]:.3f} to {res[k]['ceiling_ci'][1]:.3f}) | (A-0.5)/(ceiling-0.5) {res[k]['share_of_ceiling']:.3f} ({res[k]['share_of_ceiling_ci'][0]:.3f} to {res[k]['share_of_ceiling_ci'][1]:.3f}) | noise-adjusted A {Aadj:.4f} ({res[k]['A_noise_adjusted_ci'][0]:.3f} to {res[k]['A_noise_adjusted_ci'][1]:.3f}) | clipped splits {pt[k]['clip']}")
print(f"target (Qwen3 half B) reliability mean {np.mean(rt_all):.3f} ({np.min(rt_all):.3f} to {np.max(rt_all):.3f})")
res["target_reliability_mean"] = float(np.mean(rt_all))
for c in ("unc", "obe", "skill_a"):
    d = res["acc_a"]["A_noise_adjusted"] - res[c]["A_noise_adjusted"]
    lo, hi = q(bAdj["acc_a"] - bAdj[c])
    s = res["acc_a"]["share_of_ceiling"] - res[c]["share_of_ceiling"]
    slo, shi = q((bA["acc_a"] - 0.5) / (bCeil["acc_a"] - 0.5) - (bA[c] - 0.5) / (bCeil[c] - 0.5))
    res[f"D_adj_vs_{c}"] = {"D_noise_adjusted": d, "ci": [lo, hi], "diff_share_of_ceiling": s, "diff_share_ci": [slo, shi],
                            "raw_D_boot1000_ci": q(bA["acc_a"] - bA[c])}
    print(f"noise-adjusted D against {c:8s}: {d:+.4f} ({lo:+.4f} to {hi:+.4f}) | difference in share of ceiling {s:+.3f} ({slo:+.3f} to {shi:+.3f}) | raw D interval with these 1000 draws {q(bA['acc_a'] - bA[c])[0]:+.4f} to {q(bA['acc_a'] - bA[c])[1]:+.4f}")
out["noise"] = res
# per-unit reliability of 160M accuracy and of the per-unit BPB on the prefix
ru = {u: (rel(accS[:, ix[u]], repS[:, ix[u]]), rel(bpbU[:, ix[u]], repB[:, ix[u]])) for u in KEEP}
print("per-unit reliability (160M accuracy, 160M task BPB):", {u: (round(a, 2), round(b, 2)) for u, (a, b) in ru.items()})
print("units with accuracy reliability <= 0.16:", sum(a <= 0.16 for a, _ in ru.values()), "of 20; macro of all 20: acc",
      round(rel(accS.mean(1), repS.mean(1)), 3), "| uncheatable", round(rel(unc, repUnc), 3), "| obe", round(rel(obe, repObe), 3))
out["unit_reliability"] = {u: list(v) for u, v in ru.items()}

# ---------- B2. what the 5 missing mixtures could do (rerun) ----------
lab189 = R.fresh
miss = [lab189.index(k) for k in R.missing]
known = [i for i in range(189) if i not in miss]
ph = dict(src)
for k in R.missing:
    ph[f"{R.S}/{k}"] = src[f"{R.S}/{R.prefix[0]}"]          # placeholder, rows overwritten below
accS9, accM9, bpbU9, unc9, obe9 = mats(lab189, ph)
N = 189
MA = np.zeros((20, len(R.splits))); MB = np.zeros((20, len(R.splits)))
for s, (a, b) in enumerate(R.splits):
    MA[[ix[u] for u in a], s] = 1 / len(a); MB[[ix[u] for u in b], s] = 1 / len(b)
T = accM9 @ MB                    # (189, splits)
SK = bpbU9 @ MA
def Vfull(Pm):
    V = np.zeros((N, N))
    for i in range(N):
        s = np.sign(Pm[i][None, :] - Pm) * np.sign(T[i][None, :] - T)
        V[i] = ((s + 1) / 2).mean(1)
    np.fill_diagonal(V, 0)
    return V
Vunc = Vfull(np.repeat(unc9[:, None], len(R.splits), 1)); Vobe = Vfull(np.repeat(obe9[:, None], len(R.splits), 1)); Vsk = Vfull(SK)
Vacc0 = Vfull(accS9 @ MA)
rng = np.random.default_rng(221)
W9 = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(2000)]).astype(float)
den9 = N * N - (W9 ** 2).sum(1)
bst = lambda V: np.einsum("bi,bi->b", W9 @ V, W9) / den9
bu, bo, bk = bst(Vunc), bst(Vobe), bst(Vsk)
pu, po, pk = (V.sum() / (N * N - N) for V in (Vunc, Vobe, Vsk))
def label(lo, hi):
    return "not answered" if hi - lo > 0.1 else "accuracy ranks better" if lo > 0 else "BPB ranks better" if hi < 0 else "no difference"
def evalV(Vacc):
    ba = bst(Vacc); pa = Vacc.sum() / (N * N - N)
    r = {}
    for nm, bc, pc in (("unc", bu, pu), ("obe", bo, po), ("skill", bk, pk)):
        lo, hi = q(ba - bc)
        r[nm] = (pa - pc, lo, hi, label(lo, hi))
    return r
# sanity: the 184 known rows of Vacc0 agree with the pairwise matrix from rederive on the 184
all184 = [k for k in R.fresh if k in R.ok]
V184, _ = R.build(all184, src)
print("\ncheck: 189-matrix restricted to the 184 known equals the 184 build:", float(np.abs(Vacc0[np.ix_(known, known)] - V184["acc_a"]).max()))
# extremes: every pair with a missing mixture discordant (0) or concordant (1) for accuracy
ext = {}
for nm, val in (("all pairs of the 5 discordant", 0.0), ("all pairs of the 5 at 0.5", 0.5), ("all pairs of the 5 concordant", 1.0)):
    V = Vacc0.copy(); V[miss, :] = val; V[:, miss] = val; np.fill_diagonal(V, 0)
    ext[nm] = evalV(V)
    print(f"bound, {nm}: " + " | ".join(f"{k} D={v[0]:+.4f} ({v[1]:+.4f} to {v[2]:+.4f}) {v[3]}" for k, v in ext[nm].items()))
out["rerun_bounds"] = {k: {kk: list(vv) for kk, vv in v.items()} for k, v in ext.items()}
# imputation: unit accuracy = linear fit on the unit's own 160M task BPB (184 known) + residual vector of a random donor mixture
K = np.array(known)
fit = []; resid = np.zeros((len(K), 20))
for u in range(20):
    x = bpbU9[K, u]; y = accS9[K, u]
    b1, b0 = np.polyfit(x, y, 1)
    fit.append((b0, b1)); resid[:, u] = y - (b0 + b1 * x)
r2 = [1 - resid[:, u].var() / accS9[K, u].var() for u in range(20)]
print("imputation model R2 per unit, min/median/max:", round(min(r2), 3), round(float(np.median(r2)), 3), round(max(r2), 3))
rg = np.random.default_rng(24005)
NI = 500
sims = {"unc": [], "obe": [], "skill": []}
for _ in range(NI):
    A9 = accS9.copy()
    for i in miss:
        d = rg.integers(0, len(K))
        A9[i] = np.array([fit[u][0] + fit[u][1] * bpbU9[i, u] for u in range(20)]) + resid[d]
    Pm = A9 @ MA
    V = Vacc0.copy()
    for i in miss:
        s = np.sign(Pm[i][None, :] - Pm) * np.sign(T[i][None, :] - T)
        row = ((s + 1) / 2).mean(1)
        V[i, :] = row; V[:, i] = row
    np.fill_diagonal(V, 0)
    r = evalV(V)
    for k in sims:
        sims[k].append(r[k])
for k, v in sims.items():
    D = np.array([x[0] for x in v]); lo = np.array([x[1] for x in v]); hi = np.array([x[2] for x in v])
    labs = {}
    for x in v:
        labs[x[3]] = labs.get(x[3], 0) + 1
    out[f"rerun_sim_{k}"] = {"D_range": [float(D.min()), float(D.max())], "D_mean": float(D.mean()), "hi_range": [float(hi.min()), float(hi.max())],
                             "lo_range": [float(lo.min()), float(lo.max())], "width_mean": float((hi - lo).mean()), "labels": labs}
    print(f"rerun simulation ({NI} imputations) against {k}: D {D.mean():+.4f} (min {D.min():+.4f}, max {D.max():+.4f}); upper end {hi.min():+.4f} to {hi.max():+.4f}; lower end {lo.min():+.4f} to {lo.max():+.4f}; mean width {(hi - lo).mean():.4f}; labels {labs}")
json.dump(out, open(sys.argv[2], "w"), indent=1)
