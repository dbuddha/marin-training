# Post hoc, not preregistered: the Part 27 review checks (27.B to 27.H), from Calvin's data and public W&B.
import collections
import csv
import datetime
import hashlib
import itertools
import json
import math
import re
import urllib.request
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "marin_mixture_research/data/mariner-data"
CACHE = HERE / "results/p27_wandb_tags.json"
GRID = "delphi_3e18_seed_replicates_20261023"
REL = {"u": "mix_4c2c8b25f9e6d5ca", "o": "mix_dcbcb8cd4cfc72df"}
MET = {"u": "bpb__uncheatable", "o": "bpb__obe_easy"}
OBJ = {"u": "uncheatable", "o": "obe_easy"}
DSEED = {"u": "666200", "o": "662009"}
CC = ["mix_db1d7fb7016cd2c7", "mix_a1dd74a99c5a447b"]
BASE = {"olmix", "regmix", "quadratic", "spline", "krr", "best_swarm_run"}
VAR = {"mariner", "mariner_variant"}

MAN = json.loads((DATA / "MANIFEST.json").read_text())
assert MAN["commit"].startswith("e23a974")
TAB = {t["table"]: t for t in MAN["tables"]}


def table(name):
    p = DATA / TAB[name]["path"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == TAB[name]["sha256"]
    return list(csv.DictReader(p.open()))


V = table("validation_3e18")
H = [r for r in table("heldout") if r["swarm"] == "qwen3_360m_1p6b" and r["proposal_method"] == "center_control"]
REP = [r for r in table("swarm_qwen3_360m_1p6b") if r["design_kind"] == "repeat"]
BUCKETS = [r["bucket_id"] for r in table("partition")]
TASKS = [t for t in table("tasks") if t["objective"] == "uncheatable"]
KEYS = ["eval/uncheatable_eval/" + t["task_id"].split("/")[1] + "/bpb" for t in TASKS]
AW = np.array([float(t["aggregate_weight"]) for t in TASKS])
SUM = KEYS + ["eval/uncheatable_eval/macro_bpb"]
for r in V + H + REP:
    for c in MET.values():
        r[c] = float(r[c])

G = collections.defaultdict(list)
S = collections.defaultdict(list)
for r in V:
    G[r["mixture_id"]].append(r)
    S[r["mixture_id"], r["data_seed"], r["trainer_seed"]].append(r)
PAIRS = [sorted(v, key=lambda r: r["launch"]) for v in S.values() if len(v) > 1]


def flat(d, p=""):
    if isinstance(d, dict) and d:
        return {k2: v2 for k, v in d.items() for k2, v2 in flat(v, p + "." + k if p else k).items()}
    return {p: d}


def runs(filters):
    q = ('query($f:JSONString,$c:String){project(name:"marin",entityName:"marin-community"){runs(first:50,after:$c,filters:$f)'
         "{pageInfo{hasNextPage endCursor} edges{node{name createdAt tags config summaryMetrics}}}}}")
    out, c = [], None
    while True:
        body = json.dumps({"query": q, "variables": {"f": json.dumps(filters), "c": c}}).encode()
        req = urllib.request.Request("https://api.wandb.ai/graphql", body, {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=300))["data"]["project"]["runs"]
        out += [e["node"] for e in r["edges"]]
        if not r["pageInfo"]["hasNextPage"]:
            return out
        c = r["pageInfo"]["endCursor"]


def keep(r, full):
    c, s = flat(json.loads(r["config"])), json.loads(r["summaryMetrics"] or "{}") or {}
    x = {"createdAt": r["createdAt"], "tags": r["tags"], "per_device_parallelism": c.get("trainer.value.per_device_parallelism"),
         "seed": c.get("trainer.value.seed"), "data_seed": c.get("data_seed.value"), "summary": {k: s[k] for k in SUM if k in s}}
    if full:
        comp = {k: v for k, v in c.items() if k.startswith("data.value.components.")}
        x["config"] = {k: v for k, v in c.items() if k not in comp}
        x["config"]["data.value.components.sha256"] = hashlib.sha256(json.dumps(comp, sort_keys=True).encode()).hexdigest()
    return x


if not CACHE.exists():
    full = {r["observation_id"] for v in PAIRS for r in v}
    ids = [r["observation_id"] for r in V]
    val = {}
    for i in range(0, len(ids), 40):
        val.update({r["name"]: keep(r, r["name"] in full) for r in runs({"name": {"$in": ids[i:i + 40]}})})
    grid = {r["name"]: keep(r, False) for r in runs({"group": GRID})}
    CACHE.write_text(json.dumps({"source": "https://api.wandb.ai/graphql, project marin-community/marin, public, no key",
                                 "fetched": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                                 "kept": "tags, per-device parallelism, seeds and Uncheatable summary per run; for the 10 same-seed runs the flattened config, with data.value.components as a sha256",
                                 "validation": val, "grid_group": GRID, "grid": grid}, indent=1, sort_keys=True) + "\n")
W = json.loads(CACHE.read_text())


def tagdict(x):
    return dict(t.split("=", 1) for t in x.get("tags", []) if "=" in t)


for r in V:
    w = W["validation"].get(r["observation_id"], {})
    r["tpu"], r["zone"], r["pdp"] = tagdict(w).get("tpu_type"), tagdict(w).get("tpu_zone"), w.get("per_device_parallelism")


def mean(v, c):
    return float(np.mean([r[c] for r in v]))


def pooled(groups, c):
    groups = [v for v in groups if len(v) > 1]
    ss = sum(((np.array([r[c] for r in v]) - mean(v, c)) ** 2).sum() for v in groups)
    df = sum(len(v) - 1 for v in groups)
    return math.sqrt(ss / df), df


def ci(sd, df):
    return [sd * math.sqrt(df / stats.chi2.ppf(0.975, df)), sd * math.sqrt(df / stats.chi2.ppf(0.025, df))]


def holm(p):
    adj, run = np.empty(len(p)), 0.0
    for i, k in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj


Y = {m: pooled(G.values(), c) for m, c in MET.items()}


def family(kind, o):
    if kind == "B":
        ok = lambda v: v[0]["method"] in BASE and v[0]["proposal_objective"] == OBJ[o] or v[0]["method"] == "unimax8"
    else:
        ok = lambda v: v[0]["method"] in VAR and v[0]["proposal_objective"] == OBJ[o]
    return [k for k, v in G.items() if k != REL[o] and ok(v)]


def test(kind, o, m, extra=0.0):
    c, (s, df), rel = MET[m], Y[m], G[REL[o]]
    rows = []
    for k in family(kind, o):
        v = G[k]
        d = mean(v, c) - mean(rel, c)
        se = math.sqrt(s * s * (1 / len(v) + 1 / len(rel)) + extra)
        rows.append({"mixture_id": k, "variant": ",".join(sorted({r["variant"] for r in v})), "method": v[0]["method"], "n": len(v),
                     "d": d, "se": se, "t": d / se, "p": float(2 * stats.t.sf(abs(d / se), df))})
    for x, a in zip(rows, holm(np.array([x["p"] for x in rows]))):
        x["p_holm"] = float(a)
    return rows


out = {"inputs": {"manifest_commit": MAN["commit"], "tables_hash_checked": ["validation_3e18", "heldout", "swarm_qwen3_360m_1p6b", "partition", "tasks"],
                  "wandb_cache": str(CACHE.relative_to(HERE)), "wandb_fetched": W["fetched"]},
       "yardstick": {m: {"sd": s, "df": df} for m, (s, df) in Y.items()}}

# 27.B: hardware of each run and the five same-seed pairs
found = [r for r in V if r["observation_id"] in W["validation"]]
both = [r for r in V if all(k in W["validation"].get(r["observation_id"], {}).get("summary", {}) for k in KEYS)]
gap = [abs(float(AW @ [W["validation"][r["observation_id"]]["summary"][k] for k in KEYS]) - r[MET["u"]]) for r in both]
out["hardware"] = {
    "runs_found": len(found), "runs": len(V),
    "seeds_match_wandb": all(str(W["validation"][r["observation_id"]]["seed"]) == r["trainer_seed"] and str(W["validation"][r["observation_id"]]["data_seed"]) == r["data_seed"] for r in found),
    "by_tpu_zone_parallelism": {f"{a} {b} {c}": n for (a, b, c), n in collections.Counter((r["tpu"], r["zone"], r["pdp"]) for r in V).items()},
    "v5p8_by_launch": dict(collections.Counter(r["launch"] for r in V if r["tpu"] == "v5p-8")),
    "untagged_methods": dict(collections.Counter(r["method"] for r in V if r["tpu"] is None)),
    "released_tpu": {o: sorted({f"{r['tpu']} {r['pdp']}" for r in G[REL[o]]}) for o in REL},
    "uncheatable_objective_check": {"runs_with_7_components_on_wandb": len(gap), "within_1e-6_of_csv": sum(g < 1e-6 for g in gap)},
}
pairs, diff, only = [], set(), {}
for a, b in PAIRS:
    ca, cb = W["validation"][a["observation_id"]]["config"], W["validation"][b["observation_id"]]["config"]
    diff |= {k for k in set(ca) & set(cb) if ca[k] != cb[k]}
    only.update({k: {"only_in": "rerun" if k in cb else "original", "value": cb.get(k, ca.get(k))} for k in set(ca) ^ set(cb)})
    pairs.append({x["launch"]: {"run": x["observation_id"], "created": W["validation"][x["observation_id"]]["createdAt"][:10], "tpu": x["tpu"], "zone": x["zone"],
                                "per_device_parallelism": x["pdp"]} for x in (a, b)})
out["hardware"]["pairs"] = pairs
out["hardware"]["pair_config_keys_differing"] = sorted(diff)
out["hardware"]["pair_config_keys_in_one_launch_only"] = only

cells = collections.defaultdict(list)
for r in V:
    cells[r["mixture_id"], r["tpu"]].append(r)
mixed = [v for v in G.values() if len({r["tpu"] for r in v}) > 1]
out["cross_hardware"] = {}
for m, c in MET.items():
    var = np.mean([(a[c] - b[c]) ** 2 for a, b in PAIRS]) / 2
    share = var / Y[m][0] ** 2
    dd = np.array([mean([r for r in v if r["tpu"] == "v5p-8"], c) - mean([r for r in v if r["tpu"] == "v6e-8"], c) for v in mixed])
    s1, df1 = pooled(cells.values(), c)
    out["cross_hardware"][m] = {"pairs": len(PAIRS), "max_abs_gap": max(abs(a[c] - b[c]) for a, b in PAIRS), "sd": math.sqrt(var), "df": len(PAIRS),
                                "share_of_yardstick_variance": share, "share_f95": [share / stats.f.ppf(0.975, len(PAIRS), Y[m][1]), share / stats.f.ppf(0.025, len(PAIRS), Y[m][1])],
                                "groups_with_two_tpu_types": len(mixed), "v5p_minus_v6e_mean": dd.mean(), "v5p_minus_v6e_t": dd.mean() / (dd.std(ddof=1) / math.sqrt(len(dd))),
                                "pooled_sd_within_mixture_and_tpu_type": s1, "df_within_tpu_type": df1}
for o in "uo":
    b, rows = family("B", o), {x["mixture_id"]: x for x in test("B", o, o)}
    v5 = [k for k in b if any(r["tpu"] == "v5p-8" for r in G[k])]
    vr = {x["mixture_id"]: x for x in test("V", o, o)}
    out["cross_hardware"]["baselines_" + o] = {"arms_with_v5p8_runs": len(v5), "arms": len(b), "methods": sorted({G[k][0]["method"] for k in v5}),
                                               "min_gap": min(rows[k]["d"] for k in v5), "all_separated": all(rows[k]["p_holm"] < 0.05 for k in v5)}
    out["cross_hardware"]["variants_with_v5p8_runs_" + o] = [{k2: vr[k][k2] for k2 in ("variant", "n", "d", "p_holm")} for k in vr if any(r["tpu"] == "v5p-8" for r in G[k])]

# 27.C: shared trainer-seed effect, center controls
def seed_matrix(ds, c, same_tpu=False):
    M = []
    for v in G.values():
        if v[0]["data_seed"] != ds or same_tpu and len({r["tpu"] for r in v}) > 1:
            continue
        by = collections.defaultdict(list)
        for r in v:
            by[r["trainer_seed"]].append(r[c])
        if set(by) == {"0", "1", "2"}:
            M.append([np.mean(by[s]) for s in "012"])
    return np.array(M)


def twoway(M):
    g, res = len(M), M - M.mean(1, keepdims=True)
    eff = res.mean(0)
    F = (g * (eff ** 2).sum() / 2) / (((res - eff) ** 2).sum() / (2 * (g - 1)))
    return {"groups": g, "seed_effects_0_1_2": eff.tolist(), "F": F, "p": stats.f.sf(F, 2, 2 * (g - 1))}


out["trainer_seed"] = {"one_run_arm_trainer_seeds": dict(collections.Counter(v[0]["trainer_seed"] for v in G.values() if len(v) == 1))}
SI = {}
for m, c in MET.items():
    t = out["trainer_seed"][m] = {}
    ssw = dfw = ssi = dfi = 0
    for ds in ("666200", "662009"):
        M = seed_matrix(ds, c)
        t["data_seed_" + ds] = twoway(M)
        t["data_seed_" + ds + "_one_tpu_type"] = twoway(seed_matrix(ds, c, True))
        res = M - M.mean(1, keepdims=True)
        ssw, dfw = ssw + (res ** 2).sum(), dfw + 2 * len(M)
        ssi, dfi = ssi + ((res - res.mean(0)) ** 2).sum(), dfi + 2 * (len(M) - 1)
    SI[m] = (math.sqrt(ssw / dfw), math.sqrt(ssi / dfi), dfi)
    t.update({"within_sd": SI[m][0], "within_df": dfw, "interaction_sd": SI[m][1], "interaction_df": dfi, "shared_share": 1 - ssi / dfi / (ssw / dfw)})
    rep = [v for v in G.values() if len(v) > 1]
    t["spearman_group_sd_vs_mean"] = stats.spearmanr([mean(v, c) for v in rep], [np.std([r[c] for r in v], ddof=1) for v in rep]).statistic
rows = test("V", "u", "u")
rel = {r["trainer_seed"]: r[MET["u"]] for r in G[REL["u"]]}
paired = {}
for x in rows:
    by = {r["trainer_seed"]: r[MET["u"]] for r in G[x["mixture_id"]]}
    if len(G[x["mixture_id"]]) == 3 and set(by) == {"0", "1", "2"}:
        d = np.mean([by[s] - rel[s] for s in "012"])
        tp = d / (math.sqrt(2) * SI["u"][1] / math.sqrt(3))
        paired[x["variant"]] = {"d": d, "t_unpaired": x["t"], "t_paired": tp}
        x["p"] = float(2 * stats.t.sf(abs(tp), SI["u"][2]))
for x, a in zip(rows, holm(np.array([x["p"] for x in rows]))):
    if x["variant"] in paired:
        paired[x["variant"]]["p_holm_paired"] = float(a)
out["trainer_seed"]["V_u_paired_3_run_arms"] = paired
out["trainer_seed"]["V_u_separated_with_pairing"] = int(sum(holm(np.array([x["p"] for x in rows])) < 0.05))

def paired_spread(a, b):
    """Post hoc Pitman-Morgan test and interval for SD(a)/SD(b), normal pairs."""
    df = len(a) - 2
    ratio = a.std(ddof=1) / b.std(ddof=1)
    rho = stats.pearsonr(a, b).statistic
    # Invert the test of zero correlation between a + k*b and a - k*b.
    h = stats.t.ppf(0.975, df) * math.sqrt((1 - rho**2) / df)
    factor = math.hypot(1, h) + h
    return {
        "sd_ratio": ratio,
        "ci95": [ratio / factor, ratio * factor],
        "equal_sd_p": stats.pearsonr(a + b, a - b).pvalue,
    }


cc = collections.defaultdict(dict)
for r in H:
    cc[r["mixture_id"]][r["data_seed"]] = r
assert sorted(cc) == sorted(CC)
seeds = sorted(set(cc[CC[0]]) & set(cc[CC[1]]))
wt = lambda r: np.array([float(r["w__" + b]) for b in BUCKETS])
mixes = {CC[0]: wt(cc[CC[0]][seeds[0]]), CC[1]: wt(cc[CC[1]][seeds[0]]), "proportional": wt(REP[0])}
out["center_controls"] = {"runs": len(H), "shared_data_seeds": len(seeds), "trainer_seeds": sorted({r["trainer_seed"] for r in H}),
                          "proposal_objective": {k: cc[k][seeds[0]]["proposal_objective"] for k in CC},
                          "tv": {f"{a} | {b}": 0.5 * abs(mixes[a] - mixes[b]).sum() for a, b in itertools.combinations(mixes, 2)}}
SD_D, R_D, SD_P = {}, {}, {}
for m, c in MET.items():
    a, b, p = (np.array(x) for x in ([cc[CC[0]][s][c] for s in seeds], [cc[CC[1]][s][c] for s in seeds], [r[c] for r in REP]))
    df = len(a) + len(b) + len(p) - 3
    SD_D[m] = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1) + (len(p) - 1) * p.var(ddof=1)) / df)
    R_D[m], rp = stats.pearsonr(a, b)
    SD_P[m] = p.std(ddof=1)
    out["center_controls"][m] = {"sd": {CC[0]: a.std(ddof=1), CC[1]: b.std(ddof=1), "proportional": SD_P[m]}, "n": [len(a), len(b), len(p)],
                                 "paired_centers_first_over_second": paired_spread(a, b),
                                 "pooled_sd": SD_D[m], "df": df, "ci95": ci(SD_D[m], df), "bartlett_p": stats.bartlett(a, b, p).pvalue,
                                 "corr_same_data_seed": R_D[m], "corr_p": rp, "sd_difference": (a - b).std(ddof=1),
                                 "sd_difference_if_independent": math.sqrt(a.var(ddof=1) + b.var(ddof=1)),
                                 "variance_removed_by_sharing": 1 - (a - b).var(ddof=1) / (a.var(ddof=1) + b.var(ddof=1))}

# 27.D: baselines
out["baselines"] = {}
for o in "uo":
    rows = test("B", o, o)
    best = {}
    for x in rows:
        if x["method"] not in best or x["d"] < best[x["method"]]["d"]:
            best[x["method"]] = x
    tq = stats.t.ppf(0.975, Y[o][1])
    out["baselines"][o] = {"arms": len(rows), "separated": sum(x["p_holm"] < 0.05 for x in rows), "methods": dict(collections.Counter(x["method"] for x in rows)),
                           "one_run_arms": sum(x["n"] == 1 for x in rows),
                           "other_data_seed": sorted({G[x["mixture_id"]][0]["method"] for x in rows if G[x["mixture_id"]][0]["data_seed"] != DSEED[o]}),
                           "closest_per_method": [{k: x[k] for k in ("method", "variant", "n", "d", "t", "p_holm")} | {"ci95": [x["d"] - tq * x["se"], x["d"] + tq * x["se"]]}
                                                  for x in sorted(best.values(), key=lambda x: x["d"])]}
for o, m in (("o", "u"), ("u", "o")):
    rows = test("B", o, m)
    out["baselines"][f"B_{o}_on_{OBJ[m]}"] = {"separated_released_higher": [[x["variant"], x["d"], x["t"]] for x in rows if x["p_holm"] < 0.05 and x["d"] < 0],
                                              "not_separated": [[x["variant"], x["d"], x["t"]] for x in rows if x["p_holm"] >= 0.05]}


def sens(o, sd, r):
    rows = test("B", o, o, extra=2 * sd ** 2 * (1 - r))
    return {"sd_per_run": sd, "corr": r, "separated": sum(x["p_holm"] < 0.05 for x in rows), "arms": len(rows),
            "not_separated": [[x["variant"], x["d"], x["t"]] for x in rows if x["p_holm"] >= 0.05]}


out["data_seed_sensitivity"] = {"u_independent": sens("u", SD_D["u"], 0), "u_corr_as_center_controls": sens("u", SD_D["u"], R_D["u"]),
                                "o_independent": sens("o", SD_D["o"], 0), "o_independent_proportional_sd": sens("o", SD_P["o"], 0)}

# 27.E: variants
out["variants"] = {}
for o in "uo":
    rows, (s, df) = test("V", o, o), Y[o]
    ns = [x for x in rows if x["p_holm"] >= 0.05]
    tq, tn = stats.t.ppf(0.975, df), stats.t.ppf(1 - 0.05 / (2 * len(ns)), df)
    kl = sorted((float("0." + re.search(r"_kl0p(\d+)_", x["variant"]).group(1)), x["d"]) for x in rows if re.fullmatch(r"lwspu_\w+_kl0p\d+_cap\d+", x["variant"]))
    ry = stats.rankdata([d for _, d in kl])
    P = np.array(list(itertools.permutations(range(1, len(kl) + 1))))
    n = len(kl)
    rho = 1 - 6 * ((np.arange(1, n + 1) - ry) ** 2).sum() / (n * (n * n - 1))
    perm = 1 - 6 * ((P - ry) ** 2).sum(1) / (n * (n * n - 1))
    tv = [0.5 * abs(wt(G[x["mixture_id"]][0]) - wt(G[REL[o]][0])).sum() for x in rows]
    near = [x for x, t in zip(rows, tv) if t <= 0.10]
    out["variants"][o] = {"arms": len(rows), "one_run_arms": sum(x["n"] == 1 for x in rows), "not_separated": len(ns),
                          "largest_gap": max(([x["d"], x["variant"], x["n"]] for x in ns)), "largest_gap_3_runs": max([x["d"], x["variant"], x["n"]] for x in ns if x["n"] == 3),
                          "median_abs_gap": float(np.median([abs(x["d"]) for x in ns])), "ci95_bound": max(abs(x["d"]) + tq * x["se"] for x in ns),
                          "unadjusted_p_below_05": [[x["variant"], x["d"], x["p"]] for x in ns if x["p"] < 0.05],
                          "holm_next_step_gap": {"1v3": tn * s * math.sqrt(4 / 3), "3v3": tn * s * math.sqrt(2 / 3)},
                          "kl_gaps": kl, "kl_spearman": rho, "kl_exact_p_two_sided": float((np.abs(perm) >= abs(rho) - 1e-12).mean()),
                          "kl_scipy_p": stats.spearmanr([k for k, _ in kl], [d for _, d in kl]).pvalue,
                          "within_tv_010": len(near), "within_tv_010_gap_range": [min(x["d"] for x in near), max(x["d"] for x in near)],
                          "within_tv_010_separated": sum(x["p_holm"] < 0.05 for x in near), "spearman_tv_gap": stats.spearmanr(tv, [x["d"] for x in rows]).statistic}

# 27.F: seeds per arm
def need(gap, sd, alpha=0.05):
    for n in range(2, 100000):
        if stats.nct.sf(stats.t.ppf(1 - alpha / 2, 2 * n - 2), 2 * n - 2, gap / (sd * math.sqrt(2 / n))) >= 0.8:
            return n


def need_fixed(gap, sd, df, n0=3):
    if stats.nct.sf(stats.t.ppf(0.975, df), df, gap / (sd / math.sqrt(n0))) < 0.8:
        return "not reachable"
    return next(n for n in range(1, 100000) if stats.nct.sf(stats.t.ppf(0.975, df), df, gap / (sd * math.sqrt(1 / n + 1 / n0))) >= 0.8)


def need_paired(gap, sd):
    return next(n for n in range(2, 100000) if stats.nct.sf(stats.t.ppf(0.975, n - 1), n - 1, gap / (math.sqrt(2) * sd / math.sqrt(n))) >= 0.8)


su, so = Y["u"][0], Y["o"][0]
ratio = {m: (Y[m][0] ** 2 + SD_P[m] ** 2) / Y[m][0] ** 2 for m in MET}
med = {o: out["variants"][o]["median_abs_gap"] for o in "uo"}
out["seeds_per_arm"] = {
    "draft_gaps_0.002_0.005": [need(0.002, su), need(0.005, so)],
    "median_unseparated_gap": [need(med["u"], su), need(med["o"], so)],
    "bonferroni_18_29": [need(0.002, su, 0.05 / 18), need(0.005, so, 0.05 / 29)],
    "released_kept_at_3_runs": [need_fixed(0.002, su, Y["u"][1]), need_fixed(0.005, so, Y["o"][1])],
    "full_seed_ratio_from_proportional_repeats": ratio,
    "full_seed_variance_uncheatable_ratio_both": [need(0.002, su * math.sqrt(ratio["u"])), need(0.005, so * math.sqrt(ratio["u"]))],
    "full_seed_variance_own_ratio": [need(0.002, su * math.sqrt(ratio["u"])), need(0.005, so * math.sqrt(ratio["o"]))],
    "paired_against_unpaired_u_gap_0.001": [need_paired(0.001, SI["u"][1]), need(0.001, SI["u"][0])],
    "paired_against_unpaired_o_gap_0.005": [need_paired(0.005, SI["o"][1]), need(0.005, SI["o"][0])],
}

# 27.G: Calvin's 4 by 2 seed grid at this recipe
grid = {(tagdict(x)["panel_source"], x["data_seed"], x["seed"]): x for x in W["grid"].values()}
recipe = sorted(set.intersection(*[set(x["tags"]) for x in W["grid"].values()]))
out["seed_grid"] = {"group": W["grid_group"], "runs": len(W["grid"]), "arms": sorted({k[0] for k in grid}),
                    "recipe_tags_validation_runs_with_tag": {t: sum(t in x["tags"] for x in W["validation"].values()) for t in recipe if t.startswith(("N=", "D=", "label=", "issue-"))},
                    "tpu_parallelism": dict(collections.Counter(f"{tagdict(x).get('tpu_type')} {x['per_device_parallelism']}" for x in W["grid"].values())),
                    "off_type_runs": sorted(n for n, x in W["grid"].items() if tagdict(x).get("tpu_type") != "v5p-8")}


def grid_stats(f, drop=()):
    res, tss, tdf, dss, ddf, iss, idf = {}, 0, 0, 0, 0, 0, 0
    for a in out["seed_grid"]["arms"]:
        M = np.array([[f(grid[a, d, t]["summary"]) for t in (0, 1)] for d in sorted({k[1] for k in grid if k[0] == a}) if (a, d) not in drop])
        tr, da = M - M.mean(1, keepdims=True), M - M.mean(0, keepdims=True)
        it = tr - M.mean(0, keepdims=True) + M.mean()
        tss, tdf, dss, ddf, iss, idf = tss + (tr ** 2).sum(), tdf + len(M), dss + (da ** 2).sum(), ddf + 2 * (len(M) - 1), iss + (it ** 2).sum(), idf + len(M) - 1
        full = np.mean([(M[i, 0] - M[j, 1]) ** 2 / 2 for i in range(len(M)) for j in range(len(M)) if i != j])
        res[a] = {"full_seed_sd": math.sqrt(full), "full_over_trainer_variance": full / ((tr ** 2).sum() / len(M)), "trainer1_minus_trainer0": float((M[:, 1] - M[:, 0]).mean())}
    res.update({"trainer_only_sd": math.sqrt(tss / tdf), "trainer_df": tdf, "data_only_sd": math.sqrt(dss / ddf), "data_df": ddf,
                "interaction_sd": math.sqrt(iss / idf), "interaction_df": idf,
                "full_over_trainer_variance_pooled": np.mean([res[a]["full_seed_sd"] ** 2 for a in out["seed_grid"]["arms"]]) / (tss / tdf)})
    return res


off = {(tagdict(W["grid"][n])["panel_source"], W["grid"][n]["data_seed"]) for n in out["seed_grid"]["off_type_runs"]}
out["seed_grid"]["uncheatable_weighted"] = grid_stats(lambda s: float(AW @ [s[k] for k in KEYS]))
out["seed_grid"]["uncheatable_macro"] = grid_stats(lambda s: s["eval/uncheatable_eval/macro_bpb"])
out["seed_grid"]["uncheatable_weighted_without_off_type_data_seed"] = grid_stats(lambda s: float(AW @ [s[k] for k in KEYS]), off)
out["seed_grid"]["additive_factor_center_control_sd"] = {m: (Y[m][0] ** 2 + SD_D[m] ** 2) / Y[m][0] ** 2 for m in MET}

# 27.G: paper tables that read validation_3e18
out["paper_tables_reading_validation"] = [r["label"] for r in csv.DictReader((DATA / "figures_tables.csv").open()) if r["kind"] == "table" and "validation_3e18" in r["configs"].split(";")]

(HERE / "results/p27_posthoc.json").write_text(json.dumps(out, indent=1, default=lambda x: x.item()) + "\n")
print(json.dumps(out, indent=1, default=lambda x: x.item()))
