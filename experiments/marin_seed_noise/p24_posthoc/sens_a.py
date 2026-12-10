# Post hoc (Part 24 review, December 10): not preregistered.
# Post hoc sensitivity, part A: all 184, duplicate choice, bootstrap seed, brute-force check of the formulas.
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import rederive as R

src = {**R.P9, **R.NEW}
out = {}
fmt = lambda d: f"D={d['D']:+.4f} ({d['lo']:+.4f} to {d['hi']:+.4f}) width {d['width']:.4f} [{d['label']}]"
KEYS = ("D_primary", "D_obe_easy", "D_same_skill", "D_same_task_vs_unc", "D_same_task_vs_task_bpb")

# 0. brute-force check of A and of the bootstrap weight formula on the prefix (3 splits, 3 resamples)
lab = R.prefix
n = len(lab)
accS = {k: src[f"{R.S}/{k}"]["units"] for k in lab}
accM = {k: R.P9[f"{R.M}/{k}"]["units"] for k in lab}
unc = {k: -float(R.RS[k]["bpb__uncheatable"]) for k in lab}
def pairshare(p, t, idx):
    num = den = 0.0
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            if i == j:
                continue
            s = np.sign(p[i] - p[j]) * np.sign(t[i] - t[j])
            num += 1.0 if s > 0 else 0.0 if s < 0 else 0.5
            den += 1
    return num / den
draws = R.boot_weights(n)[:3]
V, per = R.build(lab, src)
chk = []
for si in (0, 1716, 3431):
    a, b = R.splits[si]
    p = np.array([np.mean([accS[k][u][0] for u in a]) for k in lab]); t = np.array([np.mean([accM[k][u][0] for u in b]) for k in lab])
    u_ = np.array([unc[k] for k in lab])
    chk.append(abs(pairshare(p, t, list(range(n))) - per["acc_a"][si]) + abs(pairshare(u_, t, list(range(n))) - per["unc"][si]))
print("brute-force A on 3 splits, max abs diff from matrix form:", max(chk))
# weight formula against direct pair counting on resampled lists, one split
a, b = R.splits[100]
p = np.array([np.mean([accS[k][u][0] for u in a]) for k in lab]); t = np.array([np.mean([accM[k][u][0] for u in b]) for k in lab])
v = R.conc(p, t)
d2 = []
for d in draws:
    w = np.bincount(d, minlength=n).astype(float)
    d2.append(abs(w @ v @ w / (n * n - (w ** 2).sum()) - pairshare(p, t, list(d))))
print("bootstrap weight formula against direct pair count on 3 resamples, max abs diff:", max(d2))

# 1. all 184 complete mixtures, in the 24.2 order (post hoc)
all184 = [k for k in R.fresh if k in R.ok]
r184, V184, per184 = R.summary(all184, src)
out["all184"] = r184
print("\nALL 184 complete (post hoc):")
for k in KEYS:
    print(f"  {k:26s} {fmt(r184[k])}")
print("  A:", {k: round(v[0], 4) for k, v in r184["A"].items()})

# 2. duplicate choice: run_00231 from pod 9 (1 instance differs)
alt = json.load(open(sys.argv[2]))
src2 = dict(src)
src2[f"{R.S}/run_00231"] = alt["run_00231|9"]
r2, _, _ = R.summary(R.prefix, src2)
r1, V179, per179 = R.summary(R.prefix, src)
out["prefix179"] = r1
out["dup_run_00231_pod9"] = {k: r2[k] for k in KEYS}
print("\nrun_00231 taken from pod 9 instead of pod 2, prefix 179:")
for k in KEYS[:3]:
    print(f"  {k:26s} {fmt(r2[k])}  change in D {r2[k]['D'] - r1[k]['D']:+.2e}")

# 3. bootstrap seed and size
print("\nbootstrap stability, primary D interval on the prefix:")
out["boot_seeds"] = {}
for seed, b in [(221, 2000), (1, 2000), (2, 2000), (3, 2000), (4, 2000), (5, 2000), (12345, 20000)]:
    bs = R.boot_stat({"acc_a": V179["acc_a"], "unc": V179["unc"], "obe": V179["obe"], "skill_a": V179["skill_a"]}, R.boot_weights(n, seed, b))
    q = lambda x: (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))
    row = {c: q(bs["acc_a"] - bs[c]) for c in ("unc", "obe", "skill_a")}
    out["boot_seeds"][f"{seed}_{b}"] = row
    print(f"  seed {seed:6d} B {b:6d}: vs unc {row['unc'][0]:+.4f} to {row['unc'][1]:+.4f} (width {row['unc'][1]-row['unc'][0]:.4f}) | vs obe {row['obe'][0]:+.4f} to {row['obe'][1]:+.4f} | vs skill {row['skill_a'][0]:+.4f} to {row['skill_a'][1]:+.4f}")

# 4. split dependence
for name, c in (("unc", "unc"), ("obe", "obe"), ("skill_a", "skill_a")):
    d = per179["acc_a"] - per179[c]
    print(f"splits with D<0 against {name}: {np.mean(d < 0):.3f} of 3432; min {d.min():+.3f} max {d.max():+.3f}")
    out[f"split_share_neg_{name}"] = float(np.mean(d < 0))
json.dump(out, open(sys.argv[3], "w"), indent=1)
