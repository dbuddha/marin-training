"""Part 31 post hoc (chosen after the results): the control tree split and how it enters checks 1(a) and 1(b)."""

import gzip
import json
from collections import Counter

import numpy as np
from scipy import stats

from p31_belay_checks import (
    CACHE,
    DILUTION_REFERENCES,
    HERE,
    REFERENCE_SEEDS,
    SHARE,
    SOURCE_KEYS,
    VERDICTS,
    YES,
    J,
    control_means,
    judge_np,
    load_runs,
    metrics_of,
)

OUT = HERE / "results" / "p31_posthoc.json"
LATE = set(range(9, 15))


def main():
    runs = load_runs(gzip.open(CACHE).read().decode())
    out = {"note": "Post hoc, chosen after the Part 31 results; no label reads it."}

    # 1. control means by tree, per task and per rung
    split = {"d512": (range(9), range(9, 15)), "d768": (range(3), range(3, 6))}
    keys = SOURCE_KEYS + ["eval/eval_policy/commonsense/boolq/bpb"]
    tree = {}
    for rung, (early, late) in split.items():
        ctl = {r["seed"]: r for r in runs.values() if r["rung"] == rung and r["label"] == "control"}
        rows = {}
        for k in keys:
            a = np.array([ctl[s]["summary"][k] for s in early])
            b = np.array([ctl[s]["summary"][k] for s in late])
            rows[k] = {
                "late_minus_early_pct": float(100 * (b.mean() - a.mean()) / a.mean()),
                "welch_p": float(stats.ttest_ind(a, b, equal_var=False).pvalue),
                "sd_pct_early": float(100 * a.std(ddof=1) / a.mean()),
                "sd_pct_late": float(100 * b.std(ddof=1) / b.mean()),
            }
        tree[rung] = {"early_seeds": list(early), "late_seeds": list(late), "trees": sorted({(ctl[s]["commit"], ctl[s]["tree"]) for s in ctl}), "keys": rows}
    out["control_tree_split"] = tree

    # 2. check 1(a) by how many null-arm and control seeds come from the later tree
    res1a = json.loads(gzip.open(CACHE.parent / "judged_1a.json.gz").read())
    by = {}
    for N, C, v, calls in res1a:
        key = (len(LATE & set(N)), len(LATE & set(C)))
        by.setdefault(key, [0, 0, 0])
        by[key][0] += 1
        by[key][1] += int(YES[v])
        by[key][2] += int(calls[J_MATH] == 0)
    out["check_1a_by_late_seeds"] = {
        f"null_late={n},control_late={c}": {"splits": t, "yes_rate": y / t, "math_better_rate": mb / t} for (n, c), (t, y, mb) in sorted(by.items())
    }
    same = [(t, y) for (n, c), (t, y, _) in by.items() if (n == 0 and c == 0) or (n == 3 and c == 6)]
    tot_n = sum(t for t, _ in same)
    out["check_1a_same_tree_splits"] = {"splits": tot_n, "yes_rate": sum(y for _, y in same) / tot_n if tot_n else None,
                                        "note": "null arm and control from one tree; only seeds 0 to 8 allow that (84 splits), since the later tree has 6 seeds"}

    # 3. check 1(b) by the number of later-tree seeds in the control subset
    res1b = {tuple(C): np.array(v) for C, v in json.loads(gzip.open(CACHE.parent / "judged_1b.json.gz").read())}
    subsets = sorted(res1b)
    V = np.array([res1b[C] for C in subsets])
    official = res1b[tuple(range(6))]
    k = np.array([len(LATE & set(C)) for C in subsets])
    agree_by_k = {int(j): float((V[k == j] == official[None]).mean()) for j in sorted(set(k))}
    early_only = k == 0
    ag_early = (V[early_only] == official[None]).mean(0)
    out["check_1b_by_late_seeds"] = {
        "mean_agreement_by_late_seeds_in_subset": agree_by_k,
        "subsets_from_seeds_0_8_only": int(early_only.sum()),
        "arms_agreement_below_0_9_within_seeds_0_8": int((ag_early < 0.9).sum()),
        "share_below_0_9_within_seeds_0_8": float((ag_early < 0.9).mean()),
        "yes_no_arms_below_0_9_within_seeds_0_8": int(((YES[V[early_only]] == YES[official][None]).mean(0) < 0.9).sum()),
        "verdict_counts_by_late_seeds": {int(j): dict(Counter(str(VERDICTS[x]) for x in V[k == j].ravel())) for j in sorted(set(k))},
    }

    # 4. check 1(b) split into its two moving parts: control values, and harm limits from the subset
    out["check_1b_parts"] = parts_1b(runs, subsets, V, official)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "control_tree_split"}, indent=1))
    for rung in tree:
        for key, r in tree[rung]["keys"].items():
            print(rung, f"{key:48s} {r['late_minus_early_pct']:+.2f}% p={r['welch_p']:.4f}")


def parts_1b(runs, subsets, V, official):
    """Rejudge 1(b) with the official harm limits held fixed, and with the official control values held fixed."""
    met = {n: metrics_of(r) for n, r in runs.items()}
    ctl = {s: met[f"dbelay-main-d512-control-s{s}"] for s in range(15)}
    labs = sorted({r["label"] for r in runs.values() if r["rung"] == "d512" and r["label"] != "control" and r["share"] == SHARE})
    off = tuple(range(6))
    G = list(J.GROUP_METRICS)
    rows = {k: np.zeros_like(V) for k in ("fixed_limits", "fixed_control", "fixed_limits_15")}
    om = control_means(ctl, off)
    olim = J.harm_limits({g: [J.group_values(ctl[s], om)[g] for s in off] for g in G})
    pooled = control_means(ctl, range(15))
    limits15 = J.harm_limits({g: [J.group_values(ctl[s], pooled)[g] for s in ctl] for g in G})
    for si, C in enumerate(subsets):
        m = control_means(ctl, C)
        cv = {s: J.group_values(ctl[s], m) for s in range(15)}
        lim = J.harm_limits({g: [cv[s][g] for s in C] for g in G})
        ref = {lab: [met[f"dbelay-main-d512-{lab}-s{s}"] for s in REFERENCE_SEEDS] for lab in DILUTION_REFERENCES}
        gvl = lambda x: list(J.group_values(x, m).values())  # noqa: E731
        T = np.array([[gvl(met[f"dbelay-main-d512-{lab}-s{s}"]) for s in range(3)] for lab in labs])
        Dm = {lab: np.mean([gvl(x) for x in ref[lab]], 0) for lab in DILUTION_REFERENCES}
        D = np.array([[Dm[r] for r in DILUTION_REFERENCES if r != lab] + ([Dm[DILUTION_REFERENCES[0]]] if lab in DILUTION_REFERENCES else []) for lab in labs])
        nd = np.array([3 if lab in DILUTION_REFERENCES else 4 for lab in labs])
        Cs = np.array([[cv[s][g] for g in G] for s in C])
        Co = np.array([[cv[s][g] for g in G] for s in off])
        cases = {"fixed_limits": (Cs, olim), "fixed_control": (Co, lim), "fixed_limits_15": (Cs, limits15)}
        for key, (cvals, L) in cases.items():
            Lv = np.array([L[g] for g in G])
            for n in (3, 4):
                idx = np.where(nd == n)[0]
                v, *_ = judge_np(np.repeat(cvals.T[None], len(idx), 0), T[idx].transpose(0, 2, 1), np.repeat(Lv[None], len(idx), 0), D[idx, :n].transpose(0, 2, 1))
                rows[key][si, idx] = v
    res = {"arms": len(labs), "note": "numpy copy of the judge, knowledge scaled by the subset's means in every case"}
    for key, Vk in rows.items():
        ok = Vk[subsets.index(off)]
        if key != "fixed_limits_15":
            assert (ok == official).all()
        ag = (Vk == ok[None]).mean(0)
        res[key] = {"arms_agreement_below_0_9": int((ag < 0.9).sum()), "share": float((ag < 0.9).mean()),
                    "yes_no_below_0_9": int(((YES[Vk] == YES[ok][None]).mean(0) < 0.9).sum())}
        if key == "fixed_limits_15":
            res[key].update(
                note="Post hoc. Agreement relative to seeds 0 to 5 with the same fixed limits.",
                limits_6=olim, limits_15=limits15,
                baseline_changes=int((ok != official).sum()),
                baseline_yes_no_changes=int((YES[ok] != YES[official]).sum()),
                below_0_9_vs_original=int(((Vk == official[None]).mean(0) < 0.9).sum()),
            )
    return res


J_MATH = list(J.GROUP_METRICS).index("math")

if __name__ == "__main__":
    main()
