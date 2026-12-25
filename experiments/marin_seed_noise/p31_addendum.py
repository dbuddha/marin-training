"""Part 31 addendum (December 25, post hoc): the tree shift in arms, d1024 pairing, and interval widths."""

import gzip
import json
import re
import statistics
from collections import Counter

import numpy as np
from scipy import stats

from p31_belay_checks import (
    CACHE,
    CALLS,
    DILUTION_REFERENCES,
    ENTITY,
    EXTRA_KEYS,
    GROUPS,
    HERE,
    PROJECT,
    SOURCE_KEYS,
    J,
    control_means,
    gql,
    label_pair,
    load_runs,
    metrics_of,
    sha,
)

OUT = HERE / "results" / "p31_addendum.json"
CACHE_1024 = CACHE.parent / "wandb_runs_d1024.json.gz"
LATE = set(range(9, 15))
GSM8K = "eval/eval_policy/math/gsm8k/bpb"
ONE_LANGUAGE = re.compile(r"^dk-finepdfs-[a-z]{3}_[a-z]{4}-p20-")
FINEWEB = "fineweb-sample-10bt-p20-cb6b5a"
JA_PAIR = ("dk-finepdfs-jpn_jpan-p20-d56ece", "dk-climblab-ja-p20-cb41c3")


def pull_d1024():
    keys = json.dumps(SOURCE_KEYS + EXTRA_KEYS)
    q = (
        f'query($c:String,$f:JSONString){{project(name:"{PROJECT}",entityName:"{ENTITY}"){{runs(first:100,after:$c,'
        f"filters:$f){{pageInfo{{hasNextPage endCursor}} edges{{node{{name displayName state createdAt config "
        f"summaryMetrics(keys:{keys})}}}}}}}}}}"
    )
    f = json.dumps({"display_name": {"$regex": "^dbelay-main-d1024-"}})
    out, c = [], None
    while True:
        R = gql(q, {"c": c, "f": f})["project"]["runs"]
        out += [e["node"] for e in R["edges"]]
        if not R["pageInfo"]["hasNextPage"]:
            break
        c = R["pageInfo"]["endCursor"]
    text = json.dumps(sorted(out, key=lambda r: r["displayName"]), sort_keys=True)
    with gzip.GzipFile(CACHE_1024, "wb", mtime=0) as fh:
        fh.write(text.encode())
    return text


def welch(a, b):
    t = stats.ttest_ind(a, b, equal_var=False)
    lo, hi = t.confidence_interval(0.95)
    return {"difference": float(np.mean(a) - np.mean(b)), "ci95": [float(lo), float(hi)], "t": float(t.statistic), "p": float(t.pvalue), "df": float(t.df)}


def by_label(runs, rung):
    """label -> seed -> (run, metrics) for one rung; runs without every judge key are left out."""
    out = {}
    for r in runs.values():
        m = metrics_of(r)
        if r["rung"] == rung and m is not None:
            out.setdefault(r["label"], {})[r["seed"]] = (r, m)
    return out


def values(m, cm):
    """The 6 judge group values of one run, plus GSM8K alone."""
    return {**J.group_values(m, cm), "gsm8k": m[GSM8K]}


def tree_in_arms(runs, rung, late_ctl, early_ctl):
    """Arms on the later trees against the 4 dirty-tree references, each as a change against the control of its seed."""
    L = by_label(runs, rung)
    ctl = {s: m for s, (_, m) in L["control"].items()}
    cm = control_means(ctl, (0, 1, 2))
    cv = {s: values(m, cm) for s, m in ctl.items()}
    keys = list(cv[0])

    def change(lab, seeds, k):
        return 100 * statistics.fmean(values(L[lab][s][1], cm)[k] / cv[s][k] - 1 for s in seeds)

    arms = sorted(lab for lab in L if ONE_LANGUAGE.match(lab) and lab not in DILUTION_REFERENCES and all(not L[lab][s][0]["dirty"] for s in (0, 1, 2)))
    refs = list(DILUTION_REFERENCES)
    assert all(L[r][s][0]["dirty"] for r in refs for s in (0, 1, 2)) and all(L["control"][s][0]["dirty"] for s in (0, 1, 2))
    rows = {}
    for k in keys:
        a = [change(lab, (0, 1, 2), k) for lab in arms]
        b = [change(lab, (0, 1, 2), k) for lab in refs]
        early = statistics.fmean(cv[s][k] for s in early_ctl)
        rows[k] = {
            "arms_mean_pct": statistics.fmean(a),
            "arms_min_max_pct": [min(a), max(a)],
            "references_pct": b,
            "references_mean_pct": statistics.fmean(b),
            "arms_minus_references": welch(a, b),
            "control_late_minus_early_pct": 100 * (statistics.fmean(cv[s][k] for s in late_ctl) / early - 1),
        }
    res = {
        "arms": arms,
        "arm_commits": dict(Counter(L[lab][0][0]["commit"] for lab in arms)),
        "references": refs,
        "control_seeds_for_the_change": [0, 1, 2],
        "rows": rows,
        "ja_pair_math_pct": {lab: change(lab, (0, 1, 2), "math") for lab in JA_PAIR},
    }
    if rung == "d512":
        f = L[FINEWEB]
        res["fineweb_sample"] = {
            "trees_by_seed": {s: [f[s][0]["commit"], bool(f[s][0]["dirty"])] for s in range(6)},
            "rows": {
                k: {
                    "seeds_0_2_pct": change(FINEWEB, (0, 1, 2), k),
                    "seeds_3_5_pct": change(FINEWEB, (3, 4, 5), k),
                    "later_minus_dirty": welch(
                        [100 * (values(f[s][1], cm)[k] / cv[s][k] - 1) for s in (3, 4, 5)],
                        [100 * (values(f[s][1], cm)[k] / cv[s][k] - 1) for s in (0, 1, 2)],
                    ),
                }
                for k in keys
            },
        }
    return res


def null_direction():
    """Check 1(a) in Belay's own direction: the null arm from seeds 9 to 14, the control from seeds 0 to 8."""
    res1a = json.loads(gzip.open(CACHE.parent / "judged_1a.json.gz").read())
    jm = GROUPS.index("math")
    names = [str(c) for c in CALLS]
    verdicts, math = Counter(), Counter()
    for N, C, v, calls in res1a:
        if len(LATE & set(N)) == 3 and not LATE & set(C):
            verdicts[str(list(J.Verdict)[v])] += 1
            math[names[calls[jm]]] += 1
    return {"splits": sum(verdicts.values()), "verdicts": dict(verdicts), "math_calls": dict(math)}


def pairing(T, C, seed):
    """R = var of a matched-seed difference over var of an unpaired one, pooled over arms. T (arms, seeds, G), C (seeds, G)."""
    num = (T - C[None]).var(1, ddof=1)
    den = T.var(1, ddof=1) + C.var(0, ddof=1)[None]
    R = num.sum(0) / den.sum(0)
    idx = np.random.default_rng(seed).integers(0, T.shape[0], size=(10_000, T.shape[0]))
    lo, hi = np.percentile(num[idx].sum(1) / den[idx].sum(1), [2.5, 97.5], axis=0)
    pairs = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        n2 = (T[:, [i, j]] - C[None, [i, j]]).var(1, ddof=1)
        d2 = T[:, [i, j]].var(1, ddof=1) + C[[i, j]].var(0, ddof=1)[None]
        pairs[f"{i}{j}"] = dict(zip(GROUPS, (n2.sum(0) / d2.sum(0)).tolist()))
    return {
        "R": dict(zip(GROUPS, R.tolist())),
        "interval": dict(zip(GROUPS, np.stack([lo, hi], 1).tolist())),
        "label": {g: label_pair(R[j], lo[j], hi[j]) for j, g in enumerate(GROUPS)},
        "seed_pairs_R": pairs,
    }


def d1024_pairing(runs):
    L = by_label(runs, "d1024")
    ctl = {s: m for s, (_, m) in L["control"].items()}
    assert sorted(ctl) == [0, 1, 2]
    cm = control_means(ctl, (0, 1, 2))
    arms = sorted(lab for lab in L if lab != "control" and all(s in L[lab] for s in (0, 1, 2)))
    gv = lambda m: [J.group_values(m, cm)[g] for g in GROUPS]  # noqa: E731
    C = np.array([gv(ctl[s]) for s in (0, 1, 2)])
    T = np.array([[gv(L[lab][s][1]) for s in (0, 1, 2)] for lab in arms])
    all_runs = [r for r in runs.values() if r["rung"] == "d1024"]
    res = pairing(T, C, 34)
    res.update(
        arms=len(arms),
        labels_in_wandb=len({r["label"] for r in all_runs}) - 1,
        control_trees=sorted({(L["control"][s][0]["commit"], bool(L["control"][s][0]["dirty"])) for s in ctl}),
        arm_commits=dict(Counter(L[lab][0][0]["commit"] for lab in arms)),
        dirty_arm_runs=sum(bool(L[lab][s][0]["dirty"]) for lab in arms for s in (0, 1, 2)),
        references_in_arms=sum(r in arms for r in DILUTION_REFERENCES),
        seeds_per_arm=dict(Counter(len(L[lab]) for lab in arms)),
        note="knowledge is K1 (answer BPB), as in the main run; 3 controls, so no control-subset check is possible",
    )
    return res


def widths(Rs, draws=200_000):
    """Mean 95% half-width of a paired interval over that of Belay's Welch interval, normal draws with equal variances."""
    rng = np.random.default_rng(35)
    out = {}
    for R in Rs:
        rho = 1 - R
        z, e = rng.standard_normal((draws, 6)), rng.standard_normal((draws, 6))
        C, T = z, rho * z + np.sqrt(1 - rho**2) * e
        row = {"se_ratio": float(np.sqrt(R))}
        for name, nt, nc, npair in (("paired_3_over_welch_3v3", 3, 3, 3), ("paired_3_over_welch_3v6", 3, 6, 3), ("paired_6_over_welch_6v6", 6, 6, 6)):
            vt, vc = T[:, :nt].var(1, ddof=1) / nt, C[:, :nc].var(1, ddof=1) / nc
            df = (vt + vc) ** 2 / (vt**2 / (nt - 1) + vc**2 / (nc - 1))
            hw = stats.t.ppf(0.975, df) * np.sqrt(vt + vc)
            d = T[:, :npair] - C[:, :npair]
            hp = stats.t.ppf(0.975, npair - 1) * d.std(1, ddof=1) / np.sqrt(npair)
            row[name] = {"mean_width_ratio": float(hp.mean() / hw.mean()), "share_paired_narrower": float((hp < hw).mean())}
        out[f"R={R:.2f}"] = row
    return out


def schedab():
    """#13751's own ladder: the MoE d512 schedule A/B at 1e19, seeds 0 to 2 in both arms (results/p25_asartran_1e19.json)."""
    d = json.loads((HERE / "results" / "p25_asartran_1e19.json").read_text())
    out = {"pairs": 3, "df": 2, "note": "descriptive; 3 matched seeds give a very wide interval"}
    for k in ("eval_dropless/uncheatable_eval/macro_bpb", "eval_dropless/paloma/macro_loss"):
        a = np.array([d["runs"][f"h100-schedab-d512-harrier-s{s}"][k] for s in range(3)])
        b = np.array([d["runs"][f"h100-schedab-d512-main0-s{s}"][k] for s in range(3)])
        out[k] = {"R": float((a - b).var(ddof=1) / (a.var(ddof=1) + b.var(ddof=1)))}
    return out


def rerun_power(runs, shift_pct):
    """Power of a paired t-test of rerun minus original on math, if a rerun differs like a new seed (worst case)."""
    L = by_label(runs, "d512")
    ctl = {s: m for s, (_, m) in L["control"].items()}
    cm = control_means(ctl, (0, 1, 2))
    v = [values(ctl[s], cm)["math"] for s in range(6)]
    sd_pct = 100 * statistics.stdev(v) / statistics.fmean(v)
    out = {"shift_pct": shift_pct, "math_seed_sd_pct_seeds_0_5": sd_pct, "sd_of_difference_pct": sd_pct * 2**0.5, "alpha": 0.05, "power": {}}
    for n in (3, 6):
        nc = shift_pct / (sd_pct * 2**0.5 / n**0.5)
        crit = stats.t.ppf(0.975, n - 1)
        out["power"][f"n={n}"] = float(stats.nct.sf(crit, n - 1, nc) + stats.nct.cdf(-crit, n - 1, nc))
    return out


def main():
    runs = load_runs(gzip.open(CACHE).read().decode())
    text = gzip.open(CACHE_1024).read().decode() if CACHE_1024.exists() else pull_d1024()
    runs1024 = load_runs(text)
    out = {
        "note": "Post hoc, written on December 25 after the Part 31 results and after two reviewers' numbers were seen; no preregistered label reads it.",
        "pull_d1024_sha256": sha(CACHE_1024),
        "tree_in_arms": {"d512": tree_in_arms(runs, "d512", range(9, 15), range(9)), "d768": tree_in_arms(runs, "d768", range(3, 6), range(3))},
        "check_1a_belay_direction": null_direction(),
        "d1024_pairing": d1024_pairing(runs1024),
        "schedab_13751": schedab(),
    }
    main_run = json.loads((HERE / "results" / "p31_belay_checks.json").read_text())["check_2_pairing"]
    Rs = {round(main_run[r]["R"][g], 2) for r in ("d512", "d768") for g in ("paloma", "uncheatable", "commonsense")}
    Rs = sorted(Rs | {round(out["d1024_pairing"]["R"][g], 2) for g in ("paloma", "uncheatable")})
    out["interval_widths"] = widths(Rs)
    out["rerun_power"] = rerun_power(runs, out["tree_in_arms"]["d512"]["rows"]["math"]["control_late_minus_early_pct"])
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for rung, t in out["tree_in_arms"].items():
        for k in ("math", "gsm8k", "code", "commonsense", "paloma", "uncheatable", "knowledge"):
            r = t["rows"][k]
            print(f"{rung} {k:12s} arms {r['arms_mean_pct']:+.2f}% refs {r['references_mean_pct']:+.2f}% diff {r['arms_minus_references']['difference']:+.2f} (t {r['arms_minus_references']['t']:.2f}, p {r['arms_minus_references']['p']:.3f}) | control late-early {r['control_late_minus_early_pct']:+.2f}%")
    print(json.dumps({k: out[k] for k in ("check_1a_belay_direction", "schedab_13751", "interval_widths")}, indent=1))
    d = out["d1024_pairing"]
    print(json.dumps({k: v for k, v in d.items() if k != "seed_pairs_R"}, indent=1))
    fw = out["tree_in_arms"]["d512"]["fineweb_sample"]
    print(fw["trees_by_seed"], {k: round(v["later_minus_dirty"]["difference"], 2) for k, v in fw["rows"].items()}, out["tree_in_arms"]["d512"]["ja_pair_math_pct"])


if __name__ == "__main__":
    main()
