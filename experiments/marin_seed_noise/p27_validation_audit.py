import collections
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "marin_mixture_research/data/mariner-data/data/validation_3e18/validation_3e18.csv"
SHA = "0bae9d67b0c18e1d935c1843d4a11fb70240b2a211656b68e04d674601dd8fc4"
REL = {"uncheatable": "mix_4c2c8b25f9e6d5ca", "obe_easy": "mix_dcbcb8cd4cfc72df"}
MET = {"uncheatable": "bpb__uncheatable", "obe_easy": "bpb__obe_easy"}
GAPS = {"uncheatable": [0.001, 0.002, 0.005], "obe_easy": [0.005, 0.01]}
BASE = {"olmix", "regmix", "quadratic", "spline", "krr", "best_swarm_run"}
VAR = {"mariner", "mariner_variant"}
STRATUM = {"uncheatable": "uncheatable", "uncheatable_worsened": "uncheatable", "none": "other"}


def need(gap, sd):
    for n in range(2, 100000):
        df = 2 * n - 2
        if stats.nct.sf(stats.t.ppf(0.975, df), df, gap / (sd * math.sqrt(2 / n))) >= 0.8:
            return n


def ci(sd, df):
    return [sd * math.sqrt(df / stats.chi2.ppf(0.975, df)), sd * math.sqrt(df / stats.chi2.ppf(0.025, df))]


def holm(p):
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj


assert hashlib.sha256(CSV.read_bytes()).hexdigest() == SHA
R = list(csv.DictReader(CSV.open()))
for r in R:
    for v in MET.values():
        r[v] = float(r[v])

by_seed = collections.defaultdict(list)
for r in R:
    by_seed[r["mixture_id"], r["data_seed"], r["trainer_seed"]].append(r)
dups = [v for v in by_seed.values() if len(v) > 1]
dup_gap = {m: max(max(r[c] for r in v) - min(r[c] for r in v) for v in dups) for m, c in MET.items()}
identical = all(g < 1e-6 for g in dup_gap.values())


def groups(collapse):
    g = collections.defaultdict(list)
    if collapse:
        for (mix, _, _), v in by_seed.items():
            g[mix].append({**v[0], **{c: float(np.mean([r[c] for r in v])) for c in MET.values()}})
    else:
        for r in R:
            g[r["mixture_id"]].append(r)
    return g


def yardstick(G, metric, keep=None):
    rep = [v for k, v in G.items() if len(v) > 1 and (keep is None or keep(v))]
    ss = sum(((np.array([r[metric] for r in v]) - np.mean([r[metric] for r in v])) ** 2).sum() for v in rep)
    df = sum(len(v) - 1 for v in rep)
    sd = math.sqrt(ss / df)
    return {"sd": sd, "df": df, "groups": len(rep), "runs": sum(map(len, rep)), "sd_ci95": ci(sd, df)}


def hetero(G, metric):
    rep = [[r[metric] for r in v] for v in G.values() if len(v) > 1]
    sds = [float(np.std(x, ddof=1)) for x in rep]
    return {"bartlett_p": float(stats.bartlett(*rep).pvalue), "brown_forsythe_p": float(stats.levene(*rep, center="median").pvalue),
            "group_sd_q10_q50_q90": [float(q) for q in np.quantile(sds, [0.1, 0.5, 0.9])], "group_sd_min_max": [min(sds), max(sds)]}


def families(G):
    out = {}
    for obj in ("uncheatable", "obe_easy"):
        rel = G[REL[obj]]
        for fam, keep in (("B", lambda v: v[0]["method"] in BASE and v[0]["proposal_objective"] == obj or v[0]["method"] == "unimax8"),
                          ("V", lambda v: v[0]["method"] in VAR and v[0]["proposal_objective"] == obj)):
            arms = sorted((k for k, v in G.items() if k != REL[obj] and keep(v)), key=lambda k: G[k][0]["variant"])
            out[f"{fam}_{'u' if obj == 'uncheatable' else 'o'}"] = (obj, rel, [(k, G[k]) for k in arms])
    return out


def compare(G, sds):
    res = {}
    for name, (obj, rel, arms) in families(G).items():
        for metric_obj, col in MET.items():
            sd, df = sds[metric_obj]
            mr = np.mean([r[col] for r in rel])
            rows = []
            for k, v in arms:
                d = float(np.mean([r[col] for r in v]) - mr)
                se = sd * math.sqrt(1 / len(v) + 1 / len(rel))
                t = d / se
                rows.append({"mixture_id": k, "method": v[0]["method"], "variants": sorted({r["variant"] for r in v}), "launches": sorted({r["launch"] for r in v}),
                             "n": len(v), "mean": float(np.mean([r[col] for r in v])), "d": d, "se": se, "t": t, "p": float(2 * stats.t.sf(abs(t), df)),
                             "ci95": [d - stats.t.ppf(0.975, df) * se, d + stats.t.ppf(0.975, df) * se]})
            adj = holm(np.array([x["p"] for x in rows]))
            for x, a in zip(rows, adj):
                x["p_holm"] = float(a)
                x["label"] = ("separated, released proposal " + ("lower" if x["d"] > 0 else "higher")) if a < 0.05 else "not separated"
            res[f"{name}_on_{metric_obj}"] = {"primary": metric_obj == obj, "released_n": len(rel), "released_mean": float(mr), "sd": sd, "df": df,
                                             "n_arms": len(rows), "n_separated": sum(x["p_holm"] < 0.05 for x in rows),
                                             "n_separated_released_lower": sum(x["p_holm"] < 0.05 and x["d"] > 0 for x in rows), "rows": rows}
    return res


def summary(c):
    return {k: {"primary": v["primary"], "n_arms": v["n_arms"], "n_separated": v["n_separated"], "n_separated_released_lower": v["n_separated_released_lower"]} for k, v in c.items()}


def resolvable(sd, df):
    return {f"{a}v{b}": {"critical": stats.t.ppf(0.975, df) * sd * math.sqrt(1 / a + 1 / b),
                         "power80": float(next(g for g in np.arange(1e-5, 0.2, 1e-5) if stats.nct.sf(stats.t.ppf(0.975, df), df, g / (sd * math.sqrt(1 / a + 1 / b))) >= 0.8))}
            for a, b in ((1, 1), (1, 3), (3, 3))}


out = {"input": {"csv": str(CSV.relative_to(HERE.parent.parent)), "sha256": SHA, "rows": len(R), "mixtures": len({r["mixture_id"] for r in R})},
       "same_seed_duplicates": {"pairs_or_sets": len(dups), "extra_rows": sum(len(v) - 1 for v in dups), "max_abs_gap": dup_gap, "identical_within_1e-6": identical,
                                "exploratory_not_preregistered": {m: {"rerun_sd": math.sqrt(np.mean([(v[0][c] - v[1][c]) ** 2 for v in dups]) / 2), "df": len(dups),
                                                                      "abs_gaps": [abs(v[0][c] - v[1][c]) for v in dups]} for m, c in MET.items()}}}
primary_collapse = identical
out["primary_yardstick"] = "collapsed (72 df)" if primary_collapse else "all rows (77 df)"
Y = {}
for collapse in (False, True):
    G = groups(collapse)
    tag = "collapsed" if collapse else "all_rows"
    Y[tag] = {m: yardstick(G, c) for m, c in MET.items()}
    for m, c in MET.items():
        Y[tag][m]["heterogeneity"] = hetero(G, c)
        Y[tag][m]["strata"] = {s: yardstick(G, c, keep=lambda v, s=s: STRATUM.get(v[0]["proposal_objective"], "obe_easy") == s) for s in ("uncheatable", "obe_easy", "other")}
        Y[tag][m]["seeds_per_arm"] = {str(g): {"at_sd": need(g, Y[tag][m]["sd"]), "at_ci95": [need(g, x) for x in Y[tag][m]["sd_ci95"]]} for g in GAPS[m]}
        Y[tag][m]["resolvable_gap"] = resolvable(Y[tag][m]["sd"], Y[tag][m]["df"])
out["yardstick"] = Y
P = "collapsed" if primary_collapse else "all_rows"
S = "all_rows" if primary_collapse else "collapsed"
GP, GS = groups(primary_collapse), groups(not primary_collapse)
het = {m: Y[P][m]["heterogeneity"]["bartlett_p"] < 0.05 or Y[P][m]["heterogeneity"]["brown_forsythe_p"] < 0.05 for m in MET}
out["heterogeneous"] = het
for m in MET:
    if het[m]:
        for s, v in Y[P][m]["strata"].items():
            if s != "other":
                v["seeds_per_arm"] = {str(g): {"at_sd": need(g, v["sd"]), "at_ci95": [need(g, x) for x in v["sd_ci95"]]} for g in GAPS[m]}
out["comparisons"] = compare(GP, {m: (Y[P][m]["sd"], Y[P][m]["df"]) for m in MET})
sens = {"S1_other_yardstick": compare(GS, {m: (Y[S][m]["sd"], Y[S][m]["df"]) for m in MET}),
        "S2_q90_group_sd": compare(GP, {m: (Y[P][m]["heterogeneity"]["group_sd_q10_q50_q90"][2], Y[P][m]["df"]) for m in MET})}
if any(het.values()):
    s3 = {}
    for name, (obj, _, _) in families(GP).items():
        c = compare(GP, {m: ((Y[P][m]["strata"][obj]["sd"], Y[P][m]["strata"][obj]["df"]) if het[m] else (Y[P][m]["sd"], Y[P][m]["df"])) for m in MET})
        s3.update({k: v for k, v in c.items() if k.startswith(name)})
    sens["S3_stratum_sd"] = s3
out["sensitivity_summary"] = {k: summary(v) for k, v in sens.items()}
out["sensitivity"] = sens
out["summary"] = summary(out["comparisons"])
(HERE / "results/p27_validation_audit.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({"dups": out["same_seed_duplicates"], "primary": out["primary_yardstick"], "het": het, "summary": out["summary"], "sens": out["sensitivity_summary"]}, indent=1))
for m in MET:
    y = Y[P][m]
    print(m, {k: y[k] for k in ("sd", "df", "groups", "runs", "sd_ci95")}, y["heterogeneity"], {s: (round(v["sd"], 5), v["df"]) for s, v in y["strata"].items()}, y["seeds_per_arm"], y["resolvable_gap"])
