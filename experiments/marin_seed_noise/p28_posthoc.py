# Post hoc, not used for any label: the Part 28 checks listed in results.md.
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
import p28_analysis as p28

OUT = HERE / "results/p28_posthoc.json"
REF = json.loads((HERE / "results/p28_analysis.json").read_text())
KEEP, GROUP, G = p28.KEEP, p28.GROUP, p28.G
IDX = lambda units: [KEEP.index(u) for u in units]
SPLITS = [(IDX(a), IDX(b)) for a, b in p28.SPLITS]
SEEDS = range(40)
GAP_SD = 2.8
NAMES = ["q_acc_a", "q_unc", "q_obe", "q_skill_a", "t_own_a", "t_unc"]
DS = [("D_primary", "q_acc_a", "q_unc"), ("D_obe_easy", "q_acc_a", "q_obe"), ("D_same_skill", "q_acc_a", "q_skill_a")]


def load_final():
    new = {k: v for k, v in json.loads(p28.NEW.read_text()).items() if p28.complete(v) and v.get("scorer") == "official"}
    done = []
    for k in p28.FRESH:
        if k in p28.EXCLUDED:
            continue
        if f"{p28.T}/{k}" not in new:
            break
        done.append(k)
    return done, {**p28.U, **new}


def mats(labels, src):
    acc = lambda sw: np.array([[src[f"{sw}/{k}"]["units"][u][0] for u in KEEP] for k in labels])
    bpb = lambda sw, cols: np.array([[-float(p28.R[sw][k][c]) for c in cols] for k in labels])
    M = {"q_acc": acc(p28.P), "t_acc": acc(p28.T), "q_bpb": bpb(p28.P, [f"bpb__{u}" for u in KEEP]),
         "t_bpb": bpb(p28.T, [f"bpb__{u}" for u in KEEP]),
         "q_unc": bpb(p28.P, ["bpb__uncheatable"])[:, 0], "q_obe": bpb(p28.P, ["bpb__obe_easy"])[:, 0],
         "t_unc": bpb(p28.T, ["bpb__uncheatable"])[:, 0]}
    if all(f"{p28.L}/{k}" in src for k in labels):
        M |= {"l_acc": acc(p28.L), "l_bpb": bpb(p28.L, [f"bpb__{u}" for u in KEEP]),
              "l_unc": bpb(p28.L, ["bpb__uncheatable"])[:, 0]}
    return M


def preds(M, ia):
    p = {"q_acc_a": M["q_acc"][:, ia].mean(1), "q_unc": M["q_unc"], "q_obe": M["q_obe"],
         "q_skill_a": M["q_bpb"][:, ia].mean(1), "t_own_a": M["t_acc"][:, ia].mean(1), "t_unc": M["t_unc"]}
    if "l_acc" in M:
        p |= {"l_acc_a": M["l_acc"][:, ia].mean(1), "l_unc": M["l_unc"], "l_skill_a": M["l_bpb"][:, ia].mean(1)}
    return p


def vsum(M, splits, names):
    n = len(M["q_unc"])
    V = {k: np.zeros((n, n)) for k in names}
    for ia, ib in splits:
        t, p = M["t_acc"][:, ib].mean(1), preds(M, ia)
        for k in names:
            V[k] += p28.vmat(p[k], t) / len(splits)
    return V


def summarize(V, ds=DS, seed=221):
    n = V[next(iter(V))].shape[0]
    bs = p28.boot(V, n, seed)
    pt = {k: float(v.sum() / (n * n - n)) for k, v in V.items()}
    out = {"mixtures": n, "A": {k: {"A": pt[k], "ci95": p28.ci(bs[k])} for k in V}}
    for name, a, b in ds:
        lo, hi = p28.ci(bs[a] - bs[b])
        out[name] = {"D": pt[a] - pt[b], "ci95": [lo, hi], "label": p28.verdict(lo, hi, n)}
    return out


def logo_splits(g):
    keep = [u for u in KEEP if GROUP(u) != g]
    gs = [x for x in G if x != g]
    out = []
    for m in (6, 7):
        for c in combinations(range(13), m):
            a = [u for u in keep if GROUP(u) in {gs[i] for i in c}]
            out.append((IDX(a), IDX([u for u in keep if u not in a])))
    return out


def a_of(p, t):
    n = len(p)
    return float(p28.vmat(p, t).sum() / (n * n - n))


def main():
    done, src = load_final()
    assert p28.EXCLUDED == REF["final"]["excluded"] == [] and len(done) == REF["final"]["prefix"] == 188
    M = mats(done, src)
    n = len(done)
    V = vsum(M, SPLITS, NAMES)
    base = summarize(V)
    ref_a = REF["final"]["A_vs_llama200_accuracy_half_b"]
    rmap = {"q_acc_a": "qwen3_accuracy_half_a", "q_unc": "qwen3_uncheatable_bpb", "q_obe": "qwen3_obe_easy_bpb",
            "q_skill_a": "qwen3_skill_bpb_half_a", "t_own_a": "llama200_own_half_a"}
    diffs = [abs(base["A"][k]["A"] - ref_a[r]["A"]) for k, r in rmap.items()]
    diffs += [abs(x - y) for k, r in rmap.items() for x, y in zip(base["A"][k]["ci95"], ref_a[r]["ci95"])]
    diffs += [abs(x - y) for d, _, _ in DS for x, y in zip([base[d]["D"]] + base[d]["ci95"],
                                                         [REF["final"][d]["D"]] + REF["final"][d]["ci95"])]
    res = {"note": "Post hoc, not used for any label.", "prefix": n,
           "reproduction_check": {"max_abs_diff_vs_p28_analysis_json": max(diffs)}}

    seeds = {}
    for s in SEEDS:
        bs = p28.boot(V, n, s)
        seeds[s] = {d: p28.ci(bs[a] - bs[b]) for d, a, b in DS}
    res["bootstrap_seeds"] = {
        "seeds": f"{SEEDS.start}..{SEEDS.stop - 1}",
        "primary_labels": sorted({p28.verdict(*seeds[s]["D_primary"], n) for s in SEEDS}),
        "same_skill_lower_end_le_0": int(sum(seeds[s]["D_same_skill"][0] <= 0 for s in SEEDS)),
        "same_skill_labels": {lab: int(sum(p28.verdict(*seeds[s]["D_same_skill"], n) == lab for s in SEEDS))
                              for lab in {p28.verdict(*seeds[s]["D_same_skill"], n) for s in SEEDS}},
        "per_seed": seeds}

    logo = {g: summarize(vsum(M, logo_splits(g), ["q_acc_a", "q_unc", "q_skill_a"]), DS[::2]) for g in G}
    res["leave_one_group_out"] = {
        "D_primary_min": min(r["D_primary"]["D"] for r in logo.values()),
        "D_primary_max": max(r["D_primary"]["D"] for r in logo.values()),
        "primary_labels": sorted({r["D_primary"]["label"] for r in logo.values()}),
        "same_skill_no_difference": int(sum(r["D_same_skill"]["label"] == "no difference outside the interval"
                                        for r in logo.values())),
        "per_group": {g: {d: r[d] for d in ("D_primary", "D_same_skill")} for g, r in logo.items()}}

    p150 = summarize(vsum(mats(done[:150], src), SPLITS, ["q_acc_a", "q_unc", "q_obe", "q_skill_a"]))
    res["prefix_150"] = {d: p150[d] for d, _, _ in DS}
    pooled = p28.SEEN + done
    pool = summarize(vsum(mats(pooled, src), SPLITS, ["q_acc_a", "q_unc", "q_obe", "q_skill_a"]))
    res["pooled_with_seen_50"] = {"mixtures": len(pooled), **{d: pool[d] for d, _, _ in DS}}

    res["target_own_uncheatable_to_target_accuracy_half_b"] = base["A"]["t_unc"]

    reps = mats(p28.REPS, src)
    num = {k: 0.0 for k in ("q_acc_a", "q_unc", "t_own_a")}
    cnt, tot = 0, 0
    off = ~np.eye(n, dtype=bool)
    for ia, ib in SPLITS:
        t = M["t_acc"][:, ib].mean(1)
        sd = np.std(reps["t_acc"][:, ib].mean(1), ddof=1)
        mask = (np.abs(t[:, None] - t[None, :]) > GAP_SD * sd) & off
        p = preds(M, ia)
        for k in num:
            num[k] += p28.vmat(p[k], t)[mask].sum()
        cnt += int(mask.sum())
        tot += int(off.sum())
    res["pairs_target_gap_above_2p8_repeat_sd"] = {"share_of_pairs": cnt / tot, **{k: v / cnt for k, v in num.items()}}

    lab_l = [k for k in done if f"{p28.L}/{k}" in src]
    ML = mats(lab_l, src)
    lq = ["l_acc_a", "q_acc_a", "l_unc", "q_unc", "l_skill_a", "q_skill_a"]
    res["llama160_minus_qwen3_same_mixtures"] = summarize(vsum(ML, SPLITS, lq), [
        ("accuracy_half_a", "l_acc_a", "q_acc_a"), ("uncheatable_bpb", "l_unc", "q_unc"),
        ("skill_bpb_half_a", "l_skill_a", "q_skill_a")])
    res["llama160_minus_qwen3_same_mixtures"]["A"] = {k: v["A"] for k, v in
                                                       res["llama160_minus_qwen3_same_mixtures"]["A"].items()}

    res["qwen3_uncheatable_to_target_uncheatable"] = a_of(M["q_unc"], M["t_unc"])

    f_hi_rel, f_lo_rel = 9 / stats.chi2.ppf(0.975, 9), 9 / stats.chi2.ppf(0.025, 9)
    rel = lambda mix, rep, f: max(0.0, 1 - f * np.var(rep, ddof=1) / np.var(mix, ddof=1))
    ceil = {}
    for k in ("q_acc_a", "q_unc"):
        row = {}
        for name, ft, fp in (("point", 1, 1), ("both_low_rep_var", f_hi_rel, f_hi_rel),
                             ("both_high_rep_var", f_lo_rel, f_lo_rel), ("target_low_rep_var", f_hi_rel, 1),
                             ("target_high_rep_var", f_lo_rel, 1)):
            c = []
            for ia, ib in SPLITS:
                t, tr = M["t_acc"][:, ib].mean(1), reps["t_acc"][:, ib].mean(1)
                p, pr = preds(M, ia)[k], preds(reps, ia)[k]
                c.append(p28.ceiling(rel(p, pr, fp), rel(t, tr, ft)))
            row[name] = float(np.mean(c))
        ceil[k] = row
    res["ceiling_chi2_95"] = {"repeat_var_factors": [f_hi_rel, f_lo_rel], "ceilings": ceil}

    t20, b20 = M["t_acc"].mean(1), M["t_bpb"].mean(1)
    rng = np.random.default_rng(221)
    perm = [a_of(rng.permutation(t20), b20) for _ in range(1000)]
    per_unit = [a_of(M["t_acc"][:, i], M["t_bpb"][:, i]) for i in range(len(KEEP))]
    res["review_target_accuracy_vs_target_bpb"] = {
        "acc20_vs_bpb20_same_units": a_of(t20, b20), "permuted_1000_max": max(perm),
        "permuted_1000_p99": float(np.quantile(perm, 0.99)),
        "per_unit_mean": float(np.mean(per_unit)), "per_unit_min": min(per_unit), "per_unit_max": max(per_unit),
        "acc20_vs_uncheatable": a_of(t20, M["t_unc"])}
    OUT.write_text(json.dumps(res, indent=1, default=float) + "\n")
    show = {k: v for k, v in res.items() if k not in ("bootstrap_seeds", "leave_one_group_out")}
    show["bootstrap_seeds"] = {k: v for k, v in res["bootstrap_seeds"].items() if k != "per_seed"}
    show["leave_one_group_out"] = {k: v for k, v in res["leave_one_group_out"].items() if k != "per_group"}
    print(json.dumps(show, indent=1, default=float))


if __name__ == "__main__":
    main()
