# Post hoc (Part 24 review, December 10): not preregistered.
# Post hoc sensitivity, part C: 99% intervals, prefix-size path, accuracy on units above the noise floor.
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import rederive as R
src = {**R.P9, **R.NEW}
out = {}
lab = R.prefix; n = len(lab)
V, per = R.build(lab, src)
bs = R.boot_stat(V, R.boot_weights(n))
pairs = [("D_primary", "acc_a", "unc"), ("D_obe_easy", "acc_a", "obe"), ("D_same_skill", "acc_a", "skill_a"),
         ("D_same_task_vs_unc", "acc_b", "unc"), ("D_same_task_vs_task_bpb", "acc_b", "task_b")]
print("99% percentile intervals (Bonferroni for 5 comparisons), prefix 179:")
for name, p, c in pairs:
    d = bs[p] - bs[c]
    lo, hi = np.quantile(d, [0.005, 0.995])
    out[name + "_ci99"] = [float(lo), float(hi)]
    print(f"  {name:26s} {lo:+.4f} to {hi:+.4f}  excludes 0: {bool(lo > 0 or hi < 0)}")
print("prefix-size path (post hoc; same rule, bootstrap seed 221 at each n):")
out["path"] = {}
for m in (50, 75, 100, 125, 150, 179):
    r, _, _ = R.summary(lab[:m], src)
    d = r["D_primary"]; e = r["D_same_skill"]; o = r["D_obe_easy"]
    out["path"][m] = {"primary": d, "obe": o, "skill": e}
    print(f"  n={m:3d} primary D={d['D']:+.4f} ({d['lo']:+.4f} to {d['hi']:+.4f}) width {d['width']:.3f} | obe {o['D']:+.4f} ({o['lo']:+.4f} to {o['hi']:+.4f}) | same-skill {e['D']:+.4f} ({e['lo']:+.4f} to {e['hi']:+.4f})")
# accuracy restricted to units whose 160M repeat reliability is above 0.16 on the prefix (exploratory)
REPS = [f"proportional_repeat_{i:02d}" for i in range(10)]
accS = np.array([[src[f"{R.S}/{k}"]["units"][u][0] for u in R.KEEP] for k in lab])
repS = np.array([[R.P9[f"{R.S}/{k}"]["units"][u][0] for u in R.KEEP] for k in REPS])
accM = np.array([[R.P9[f"{R.M}/{k}"]["units"][u][0] for u in R.KEEP] for k in lab])
relu = np.maximum(0, 1 - repS.var(0, ddof=1) / accS.var(0, ddof=1))
good = relu > 0.16
print("units kept above 0.16:", int(good.sum()), [u for u, g in zip(R.KEEP, good) if g])
ix = {u: i for i, u in enumerate(R.KEEP)}
Vg = np.zeros((n, n)); Vw = np.zeros((n, n)); cnt = []
for a, b in R.splits:
    ia = [ix[u] for u in a if good[ix[u]]]; ib = [ix[u] for u in b]
    iall = [ix[u] for u in a]
    t = accM[:, ib].mean(1)
    Vg += R.conc(accS[:, ia].mean(1), t) / len(R.splits)
    w = relu[iall] / relu[iall].sum()
    Vw += R.conc(accS[:, iall] @ w, t) / len(R.splits)
    cnt.append(len(ia))
print("reliable units in half A per split: min", min(cnt), "max", max(cnt))
for nm, VV in (("accuracy on half A units above the floor", Vg), ("reliability-weighted accuracy on half A", Vw)):
    b2 = R.boot_stat({"g": VV}, R.boot_weights(n))["g"]
    A = VV.sum() / (n * n - n)
    row = {"A": float(A), "A_ci": [float(np.quantile(b2, 0.025)), float(np.quantile(b2, 0.975))]}
    s = f"{nm}: A={A:.4f} ({row['A_ci'][0]:.4f} to {row['A_ci'][1]:.4f})"
    for c in ("unc", "obe", "skill_a"):
        d = b2 - bs[c]
        row[c] = [float(A - V[c].sum() / (n * n - n)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
        s += f" | D vs {c} {row[c][0]:+.4f} ({row[c][1]:+.4f} to {row[c][2]:+.4f})"
    out[nm] = row
    print(s)
json.dump(out, open(sys.argv[2], "w"), indent=1, default=float)
