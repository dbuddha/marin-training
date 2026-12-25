import csv
import json
import math
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from swarm_select import QWEN, SMALL, TASKS, swarm

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CACHE = HERE / "local" / "p20"
ENTITY = "marin-community"
PAPER = "https://raw.githubusercontent.com/tatsu-lab/hinted-scaling-laws/c0490e53ba8eae58bf5375f6b56956f0d57dad30/data/results/"
NB40 = "https://github.com/marin-community/marin-logbooks/blob/028da3f4b04b34ddb5ac85f7d8033263c3407001/logbooks/40-lce-replay-junk-filter/notebook.md"
IDENTITY = re.compile(r"(^|\.)id$|\.name$|path|tracker\.|_wandb|git_|checkpoint|cache_dir|completion_marker", re.I)
GAPS = (0.001, 0.002, 0.005)


def gql(q, v=None):
    r = urllib.request.Request("https://api.wandb.ai/graphql", data=json.dumps({"query": q, "variables": v or {}}).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))["data"]


def runs(project, filters, fields="name displayName state createdAt group user{username} config summaryMetrics"):
    q = f'query($p:String!,$f:JSONString,$c:String){{project(name:$p,entityName:"{ENTITY}"){{runs(first:50,after:$c,filters:$f){{pageInfo{{hasNextPage endCursor}} edges{{node{{{fields}}}}}}}}}}}'
    out, c = [], None
    while True:
        R = gql(q, {"p": project, "f": json.dumps(filters), "c": c})["project"]["runs"]
        out += [e["node"] for e in R["edges"]]
        if not R["pageInfo"]["hasNextPage"]:
            return out
        c = R["pageInfo"]["endCursor"]


def last_logged(project, name, key):
    spec = json.dumps({"keys": ["_step", key], "samples": 1000})
    q = f'query{{project(name:"{project}",entityName:"{ENTITY}"){{run(name:"{name}"){{sampledHistory(specs:[{json.dumps(spec)}])}}}}}}'
    h = [r for r in gql(q)["project"]["run"]["sampledHistory"][0] if key in r]
    return max(h, key=lambda r: r["_step"])


def flat(d, p=""):
    if isinstance(d, dict):
        o = {}
        for k, v in d.items():
            o.update(flat(v, f"{p}.{k}" if p else k))
        return o
    return {p: json.dumps(d, sort_keys=True) if isinstance(d, list) else d}


def ci(sd, df):
    return [sd * math.sqrt(df / stats.chi2.ppf(0.975, df)), sd * math.sqrt(df / stats.chi2.ppf(0.025, df))]


def need(gap, sd):
    for n in range(2, 100000):
        df = 2 * n - 2
        if stats.nct.sf(stats.t.ppf(0.975, df), df, gap / (sd * math.sqrt(2 / n))) >= 0.8:
            return n


def row(source, kind, flops, metric, values=None, sd=None, df=None, n=None, note=""):
    if values is not None:
        sd, df, n = float(np.std(values, ddof=1)), len(values) - 1, len(values)
    lo, hi = ci(sd, df)
    return {"source": source, "kind": kind, "flops": flops, "metric": metric, "n": n, "df": df, "sd": sd, "sd_ci95": [lo, hi], "note": note}


def pooled(rows, source, kind, metric, note=""):
    df = sum(r["df"] for r in rows)
    sd = math.sqrt(sum(r["df"] * r["sd"] ** 2 for r in rows) / df)
    return row(source, kind, [min(r["flops"] for r in rows), max(r["flops"] for r in rows)], metric, sd=sd, df=df, n=sum(r["n"] for r in rows), note=note)


# Task 1: asartran's 1.0e19 schedule A/B repeats
DROP = ["eval_dropless/uncheatable_eval/macro_bpb", "eval_dropless/paloma/macro_bpb", "eval_dropless/paloma/macro_loss", "eval_dropless/uncheatable_eval/macro_loss"]
CAPACITY = ["eval/uncheatable_eval/macro_bpb", "eval/paloma/macro_bpb"]
sched = sorted([r for r in runs("marin_moe", {"display_name": {"$regex": "^h100-schedab-"}}) if r["state"] == "finished"], key=lambda r: r["displayName"])
assert [r["displayName"] for r in sched] == [f"h100-schedab-d512-{a}-s{i}" for a in ("harrier", "main0") for i in range(3)]
cfg = {r["displayName"]: json.loads(r["config"]) for r in sched}
summ = {r["displayName"]: json.loads(r["summaryMetrics"]) for r in sched}
weights = {n: [(s, w) for s, w in c["data"]["value"]["train_weights"]] for n, c in cfg.items()}
t1 = {"runs": {}, "arms": {}, "source": f"W&B {ENTITY}/marin_moe, user asartran, group moe-hero-ep-h100-scaling-ladder"}
for r in sched:
    n, c, s = r["displayName"], cfg[r["displayName"]], summ[r["displayName"]]
    tr = c["trainer"]["value"]
    t1["runs"][n] = {"created": r["createdAt"], "user": r["user"]["username"], "group": r["group"], "git_commit": c["git_commit"]["value"], "git_dirty": c["git_dirty"]["value"],
                     "trainer_seed": tr["trainer"]["seed"], "data_seed": tr["data_seed"], "initialize_from": tr["trainer"]["initialize_from"],
                     "load_checkpoint_path_is_own_run": all(n in p for p in tr["trainer"]["load_checkpoint_path"]), "final_step": s["_step"], "num_train_steps": tr["trainer"]["num_train_steps"],
                     "flops": s["throughput/total_gflops"] * 1e9, "tokens": s["throughput/total_tokens"], "batch": tr["trainer"]["train_batch_size"], "seq_len": c["model"]["value"]["max_seq_len"],
                     "model": {k: c["model"]["value"][k] for k in ("hidden_dim", "num_layers", "num_experts", "num_experts_per_token", "num_shared_experts", "capacity_factor")},
                     "mixture_phase_starts": [p for p, _ in weights[n]], **{m: s[m] for m in DROP + CAPACITY}}
for arm in ("harrier", "main0"):
    names = [f"h100-schedab-d512-{arm}-s{i}" for i in range(3)]
    fl = {n: flat(cfg[n]) for n in names}
    diff = sorted(k for k in set().union(*fl.values()) if len({str(f.get(k)) for f in fl.values()}) > 1)
    same_mix = all(len(weights[n]) == len(weights[names[0]]) and all(p == q and a == b for (p, a), (q, b) in zip(weights[n], weights[names[0]])) for n in names)
    other = [k for k in diff if not IDENTITY.search(k) and k != "data.value.train_weights"]
    arm_out = {"runs": names, "config_keys_that_differ": diff, "non_identity_differences": other, "same_mixture_schedule_parsed": same_mix,
               "metrics": {m: {"values": [summ[n][m] for n in names], "mean": float(np.mean([summ[n][m] for n in names])), "sd": float(np.std([summ[n][m] for n in names], ddof=1)),
                               "sd_ci95": ci(float(np.std([summ[n][m] for n in names], ddof=1)), 2)} for m in DROP + CAPACITY}}
    arm_out["summary_equals_last_logged"] = all(abs(last_logged("marin_moe", r["name"], m)[m] - summ[r["displayName"]][m]) < 1e-9 for r in sched if r["displayName"] in names for m in DROP[:2])
    t1["arms"][arm] = arm_out
h, m0 = weights["h100-schedab-d512-harrier-s0"], weights["h100-schedab-d512-main0-s0"]
t1["schedule"] = {"harrier_phases": [p for p, _ in h], "main0_phases": [p for p, _ in m0],
                  "harrier_phase_1104_equals_main0_phase_0": h[1][1] == m0[0][1], "last_phase_same": h[2][1] == m0[1][1],
                  "first_phase_l1_distance": sum(abs(h[0][1].get(k, 0) - m0[0][1].get(k, 0)) for k in set(h[0][1]) | set(m0[0][1])),
                  "reading": "both arms run one fixed mixture schedule; they differ only in steps 0 to 1103 (28% of 3930 steps)"}
t1["seed_code"] = {"file": "experiments/grug/moe_hero_ep/train.py (marin main, read 2026-12-09)", "rule": "data_key, model_key = split(PRNGKey(trainer.seed)); data_key is replaced only if trainer.data_seed is set",
                   "consequence": "data_seed is None in all six runs, so each seed changes both init and data order"}
for m in DROP + CAPACITY:
    g = [t1["arms"][a]["metrics"][m] for a in ("harrier", "main0")]
    sd = math.sqrt((g[0]["sd"] ** 2 + g[1]["sd"] ** 2) / 2)
    d = [summ[f"h100-schedab-d512-harrier-s{i}"][m] - summ[f"h100-schedab-d512-main0-s{i}"][m] for i in range(3)]
    t1.setdefault("pooled", {})[m] = {"sd": sd, "df": 4, "sd_ci95": ci(sd, 4), "arm_gap_harrier_minus_main0": g[0]["mean"] - g[1]["mean"],
                                      "gap_in_pooled_sd": (g[0]["mean"] - g[1]["mean"]) / sd, "welch_p": float(stats.ttest_ind([summ[f"h100-schedab-d512-harrier-s{i}"][m] for i in range(3)], [summ[f"h100-schedab-d512-main0-s{i}"][m] for i in range(3)], equal_var=False).pvalue),
                                      "paired_by_seed_diffs": d, "paired_sd": float(np.std(d, ddof=1))}
t1["first_step"] = {"ask": "3 to 4 full seeds of one fixed mixture at 1e19 or 3e19", "flops": t1["runs"]["h100-schedab-d512-main0-s0"]["flops"], "seeds_per_mixture": 3, "mixtures": 2,
                    "full_seed": True, "fixed_mixture": True, "from_scratch": True, "recipe": "Marin MoE hero EP recipe on H100 (d512, 384 experts, top 8)",
                    "reading": "partly: three full seeds per mixture (the low end of 3 to 4) at 1.0e19, on Marin's MoE stack, from scratch; df 2 per mixture and 4 pooled, so the SD is known only to a factor of about 0.6 to 2.9"}
(RES / "p25_asartran_1e19.json").write_text(json.dumps(t1, indent=1) + "\n")

# Task 2: pooled seed-SD table
full, partial, rerun = [], [], []
belay = json.loads((RES / "data_belay_seeds.json").read_text())
BM = {"eval/uncheatable_eval/macro_bpb": "uncheatable_bpb", "eval/paloma/macro_bpb": "paloma_bpb", "eval/paloma/macro_loss": "paloma_loss"}
for g in belay["groups"]:
    fam = "Data Belay main (fast-track)" if "main" in g["group"] else "Data Belay vanilla"
    if g["group"].endswith("-rno"):
        continue
    for k, m in BM.items():
        full.append(row(f"{fam} {g['group']}", "full seed", g["flops"], m, values=g["metrics"][k]["values"], note="dense (dense_mlp true); eval/ keys drop no tokens"))
for r in belay["same_seed_reruns"]:
    for k, m in BM.items():
        rerun.append(row("Data Belay vanilla d512, same seed us-east against rno", "same-seed rerun", 9.03e16, m, sd=r[k]["rerun_sd"], df=len(r[k]["diffs"]), n=2 * len(r[k]["diffs"]),
                         note="sd = SD(diff)/sqrt(2) with mean-centered diffs; cluster and caches differ"))
dw = json.loads((RES / "delphi_wandb.json").read_text())["rungs"]
for rung, v in dw.items():
    for k, m in [("uncheatable", "uncheatable_bpb"), ("paloma_16", "paloma_loss")]:
        a, b = v[k]["values"][1], v[k]["values"][2]
        assert abs(float(np.std([a, b], ddof=1)) - v[k]["sd_42_62746"]) < 1e-9
        full.append(row(f"Delphi dense seeds 42, 62746 at {rung}", "full seed", v["flops"], m, values=[a, b], note="same code (Sept 2026); Paloma is the 16-subset macro loss"))
for lo_, hi_, tag in [(8e18, 1e20, "9e18 to 9e19"), (1e20, 2e22, "2e20 to 1e22")]:
    for m in ("uncheatable_bpb", "paloma_loss"):
        full.append(pooled([x for x in full if x["source"].startswith("Delphi dense seeds") and x["metric"] == m and lo_ <= x["flops"] < hi_], f"Delphi dense pairs pooled {tag}", "full seed", m))
obe = json.loads((RES / "delphi_obe_seed.json").read_text())["pooled_same_code_9e18_9e19"]
full.append(row("Delphi dense pairs pooled 9e18 to 9e19 (Part 19)", "full seed", [9e18, 9e19], "obe_easy_bpb", sd=obe["sd"], df=obe["df"], n=10))
grid = json.loads((RES / "delphi_seed_grid.json").read_text())
GM = {"eval/uncheatable_eval/macro_bpb": "uncheatable_bpb", "eval/paloma/macro_bpb": "paloma_bpb", "eval/paloma/macro_loss": "paloma_loss"}
for k, m in GM.items():
    arms = grid["metrics"][k]["per_arm"]
    v = [sum(a["components"].values()) for a in arms.values()]
    full.append(row("Calvin Delphi 3e18 grid (Part 13), 4 data x 2 trainer seeds per arm", "full seed", 3e18, m, sd=math.sqrt(np.mean(v)), df=6, n=16,
                    note="SD from summed variance components; df 6 is a rough effective value (2 trainer seeds, shared across arms)"))
mix = {r["displayName"]: json.loads(r["summaryMetrics"]) for r in runs("marin_moe", {"display_name": {"$in": ["h100-mix25-20260912-d768", "h100-mix25-dup-seed1-d768"]}})}
for k, m in [("eval_dropless/uncheatable_eval/macro_bpb", "uncheatable_bpb"), ("eval_dropless/paloma/macro_bpb", "paloma_bpb"), ("eval_dropless/paloma/macro_loss", "paloma_loss")]:
    full.append(row("Mix25 d768 pair (held seed 0 Sep 12, david-m-lundgren seed 1 Dec 1)", "full seed", mix["h100-mix25-20260912-d768"]["throughput/total_gflops"] * 1e9, m,
                    values=[mix[n][k] for n in sorted(mix)], note="3 months apart; code changed between runs"))
for k, m in [("eval_dropless/uncheatable_eval/macro_bpb", "uncheatable_bpb"), ("eval_dropless/paloma/macro_bpb", "paloma_bpb"), ("eval_dropless/paloma/macro_loss", "paloma_loss")]:
    for arm in ("harrier", "main0"):
        full.append(row(f"asartran h100-schedab-d512-{arm}", "full seed", t1["runs"]["h100-schedab-d512-main0-s0"]["flops"], m, values=t1["arms"][arm]["metrics"][k]["values"], note="MoE hero recipe, dropless eval"))
    full.append(pooled([x for x in full if x["source"].startswith("asartran") and x["metric"] == m], "asartran 1.0e19, both arms pooled", "full seed", m))
p7 = json.loads((RES / "part7_controlled_pretrain.json").read_text())["part7a_d512_5component"]
full.append(row("Part 7A PyTorch dense d512, crossed 6 x 6 init x data", "full seed", None, "paloma16_loss", sd=p7["crossed_6x6_paloma16"]["total_sd"], df=35, n=36, note="our runs, not Marin's stack"))
rerun.append(row("Part 7A, both seeds fixed, nondeterministic BF16 reruns", "same-seed rerun", None, "paloma16_loss", sd=p7["hw_nondet_bf16"]["pooled_sd_paloma16"], df=6, n=12,
                 note=f"variance share of the full-seed SD: {p7['hw_nondet_bf16']['var_share_of_total_p16']:.2f}"))
for rung, v in json.loads((RES / "delphi_wandb.json").read_text())["same_seed_control_drift"].items():
    rerun.append({"source": f"Delphi seed 0, Feb run against Sept rerun at {rung}", "kind": "same seed, code 7 months apart", "metric": "uncheatable_bpb and paloma_loss",
                  "uncheatable_diff": v["uncheatable"]["drift_rerun_minus_orig"], "paloma_loss_diff": v["paloma_16"]["drift_rerun_minus_orig"]})
lad = json.loads((RES / "ladder_seed_signal.json").read_text())["objectives"]
for k, m in [("bpb__uncheatable", "uncheatable_bpb"), ("bpb__obe_easy", "obe_easy_bpb")]:
    partial.append(row("Calvin ladder 3e18, trainer seeds (Part 17)", "trainer seed only", 3e18, m, sd=lad[k]["sd_trainer_pooled_3e18"], df=lad[k]["df_pooled"], n=16))
    partial.append(row("Calvin swarm proportional repeats, Qwen3 3e18 (Part 17)", "data seed only", 3e18, m, sd=lad[k]["sd_data_seed_proportional_3e18"], df=10, n=11))
wg = json.loads((RES / "wandb_seed_groups.json").read_text())["experiments"]
partial.append(row("Will d512 MoE branches from one trunk (Part 18)", "data order after step 393 only", 1.0e19, "uncheatable_bpb", sd=wg["will_d512_mix"]["pooled_sd"], df=wg["will_d512_mix"]["df"], n=wg["will_d512_mix"]["df"] + wg["will_d512_mix"]["groups"],
                   note="shared init, trainer seed and first 10% of training; a lower bound on full-seed noise"))
cal = runs("marin", {"display_name": {"$regex": "^(fiberrep|optfiberrep|wsd80_repeat)_"}, "state": "finished"}, "displayName config")
by = defaultdict(list)
for r in cal:
    by[re.sub(r"seed\d+$", "", r["displayName"])].append(flat(json.loads(r["config"])))
vary = sorted({k for cs in by.values() for k in set().union(*cs) if "seed" in k.lower() and len({str(c.get(k)) for c in cs}) > 1})
for name in ("calvin_fiberrep", "calvin_wsd80"):
    e = wg[name]
    partial.append(row(f"Calvin {name[7:]} groups (Part 18), 1.1e18", f"varies: {', '.join(vary)}", min(e["flops"]), "uncheatable_bpb", sd=e["pooled_sd"], df=e["df"], n=e["df"] + e["groups"],
                       note="W&B eval/ macro; a seed key named in the kind column changes within each group"))
scan_path = RES / "p25_seed_scan.json"
scan = json.loads(scan_path.read_text()) if scan_path.exists() else None
excluded = []
if scan:
    sets = defaultdict(list)
    for g in scan["groups"]:
        if g["user"] in ("asartran", "rohithk") or "uncheatable_bpb" not in g["metrics"]:
            continue
        gap = g["eval_loss_median"] - g["train_loss_median"] if g["eval_loss_median"] and g["train_loss_median"] else None
        if any("_10k" in r for r in g["runs"]):
            excluded.append({"runs": g["runs"], "eval_minus_train_loss": gap, "reason": "10k-document corpus repeated for many epochs, as in Part 18"})
            continue
        sets[(g["user"], g["kind"], float(f"{g['flops']:.1e}"))].append(g)
    for (user, kind, fl), gs in sorted(sets.items(), key=str):
        dest = full if kind == "full seed" else partial
        for m in ("uncheatable_bpb", "paloma_bpb", "paloma_loss"):
            hs = [g for g in gs if m in g["metrics"]]
            if not hs:
                continue
            df = sum(g["n"] - 1 for g in hs)
            sd = math.sqrt(sum((g["n"] - 1) * g["metrics"][m]["sd"] ** 2 for g in hs) / df)
            dest.append(row(f"scan: {user}, {len(hs)} groups, largest n {max(g['n'] for g in hs)}, e.g. {hs[0]['runs'][0][:60]}", kind, float(fl), m, sd=sd, df=df, n=sum(g["n"] for g in hs),
                            note=f"key {hs[0]['metrics'][m]['key']}; median group SD {float(np.median([g['metrics'][m]['sd'] for g in hs])):.5f}; group means {min(g['metrics'][m]['mean'] for g in hs):.3f} to {max(g['metrics'][m]['mean'] for g in hs):.3f}"))
table = {"full_seed": full, "partial_seed": partial, "same_seed_rerun": rerun, "scan_summary": scan["summary"] if scan else "p25_seed_scan.py not run", "scan_excluded": excluded}
power = []
for r in full:
    if r["metric"] in ("uncheatable_bpb", "paloma_bpb", "paloma_loss", "obe_easy_bpb") and r["df"] >= 1:
        gaps = (0.005,) if r["metric"] == "paloma_loss" else GAPS
        power.append({"source": r["source"], "flops": r["flops"], "metric": r["metric"], "sd": r["sd"], "df": r["df"],
                      "seeds_per_arm": {str(g): {"at_sd": need(g, r["sd"]), "at_ci95": [need(g, r["sd_ci95"][0]), need(g, r["sd_ci95"][1])]} for g in gaps}})
table["seeds_per_arm"] = {"rule": "two-sample t test, two-sided 0.05, power 0.8, SD treated as the true SD; paloma_loss uses Belay's 0.005 band only", "rows": power}
(RES / "p25_pooled_seed_sd.json").write_text(json.dumps(table, indent=1) + "\n")

# Task 3: same-size P1 on the 238 Qwen3 mixtures
U = json.loads((RES / "p9_units.json").read_text())
KEEP = json.loads((RES / "p9_swarm.json").read_text())["kept_units"]
M = "qwen3_360m_1p6b"
qd, _, qr = swarm(QWEN)
sd_, _, sr = swarm(SMALL)
labs = sorted(qd)
assert len(labs) == 238 and all(f"{M}/{k}" in U for k in labs) and all(k in sd_ for k in labs)
reps = [r["run_label"] for r in qr]
rowq = {r["run_label"]: r for r in qr} | qd
acc = lambda k, units=KEEP: float(np.mean([U[f"{M}/{k}"]["units"][u][0] for u in units]))
neg = lambda rows, k, c: -float(rows[k][c])
QA = [f"bpb__{t['task_id']}" for t in TASKS if t["objective"] == "obe_easy" and t["family"] == "Question answering"]


def kacc(p, t, W=None):
    s = np.sign(p[:, None] - p[None, :]) * np.sign(t[:, None] - t[None, :])
    v = np.where(s > 0, 1.0, np.where(s < 0, 0.0, 0.5))
    np.fill_diagonal(v, 0.0)
    n = len(v)
    return float(v.sum() / (n * n - n)) if W is None else np.einsum("bi,bi->b", W @ v, W) / (n * n - (W ** 2).sum(1))


rng = np.random.default_rng(221)
W = np.stack([np.bincount(rng.integers(0, 238, 238), minlength=238) for _ in range(2000)]).astype(float)
T = np.array([acc(k) for k in labs])
Trep = np.array([acc(k) for k in reps])
rel = lambda mix, rep: max(0.0, 1 - float(np.var(rep, ddof=1) / np.var(mix, ddof=1)))
ceil = lambda a, b: 0.5 + math.asin(math.sqrt(a * b)) / math.pi
F = lambda q: stats.f.ppf(q, len(reps) - 1, len(labs) - 1)
rel_T = rel(T, Trep)
ratio = np.var(Trep, ddof=1) / np.var(T, ddof=1)
rel_T_ci = [max(0.0, 1 - ratio / F(0.025)), max(0.0, 1 - ratio / F(0.975))]
preds = {"uncheatable_bpb": [("bpb__uncheatable",)], "obe_easy_bpb": [("bpb__obe_easy",)], "qa_bpb_25": [tuple(QA)]}
t3 = {"mixtures": 238, "pairs": 238 * 237 // 2, "target": "Qwen3 360M accuracy macro over the 20 kept Part 9 units", "bootstrap": "2000 resamples of mixtures, seed 221",
      "target_reliability": {"value": rel_T, "f_interval95": rel_T_ci, "repeat_sd": float(Trep.std(ddof=1)), "mixture_sd": float(T.std(ddof=1)), "repeats": len(reps),
                             "note": "repeats change only the data seed, so this reliability is an upper bound"}, "same_size": {}, "small_to_qwen3": {}}
for name, (cols,) in preds.items():
    for where, rows, rep_rows in [("same_size", rowq, [rowq[k] for k in reps]), ("small_to_qwen3", sd_, sr)]:
        P = np.array([-float(np.mean([float(rows[k][c]) for c in cols])) for k in labs])
        Pr = np.array([-float(np.mean([float(r[c]) for c in cols])) for r in rep_rows])
        rp = rel(P, Pr)
        t3[where][name] = {"decision_accuracy": kacc(P, T), "ci95": [float(x) for x in np.quantile(kacc(P, T, W), [0.025, 0.975])], "predictor_reliability": rp,
                           "ceiling": ceil(rp, rel_T), "ceiling_at_target_reliability_ci": [ceil(rp, x) for x in rel_T_ci], "bpb_to_bpb_ceiling": ceil(rp, rp)}
Pu = np.array([-float(qd[k]["bpb__uncheatable"]) for k in labs])
Po = np.array([-float(qd[k]["bpb__obe_easy"]) for k in labs])
d = kacc(Po, T, W) - kacc(Pu, T, W)
t3["same_size"]["obe_minus_uncheatable"] = {"diff": kacc(Po, T) - kacc(Pu, T), "ci95": [float(x) for x in np.quantile(d, [0.025, 0.975])]}
hs = []
for _ in range(200):
    p = rng.permutation(KEEP)
    a, b = list(p[:10]), list(p[10:])
    Ta, Tb = np.array([acc(k, a) for k in labs]), np.array([acc(k, b) for k in labs])
    hs.append((kacc(Ta, Tb), kacc(Pu, Tb), kacc(Po, Tb)))
hs = np.array(hs)
t3["same_size"]["task_halves"] = {"splits": 200, "accuracy_half_ranks_other_half": float(hs[:, 0].mean()), "uncheatable_ranks_half": float(hs[:, 1].mean()), "obe_easy_ranks_half": float(hs[:, 2].mean()),
                                  "split_range95_accuracy_minus_uncheatable": [float(x) for x in np.quantile(hs[:, 0] - hs[:, 1], [0.025, 0.975])],
                                  "note": "accuracy on 10 units against accuracy on the other 10; descriptive, no mixture bootstrap"}
t3["review_values"] = {"uncheatable": 0.70, "obe_easy": 0.73, "ceilings": [0.86, 0.98]}
(RES / "p25_p1_same_size.json").write_text(json.dumps(t3, indent=1) + "\n")

# Task 4: C1, Marin's masking at H = 1 on Delphi GSM8K
def get(name):
    p = CACHE / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(urllib.request.urlopen(PAPER + "rollouts/" + name, timeout=120).read())
    return p


cells = defaultdict(lambda: defaultdict(list))
for meth in ("mask", "truncate", "no_hint"):
    for r in csv.DictReader(open(get(f"gsm8k__{meth}.csv"))):
        if r["model"].startswith("delphi_") and (meth == "no_hint" or float(r["hint"]) == 1.0):
            cells[meth, r["model"][7:], r["seed"]][r["problem_id"]].append(r["passed"].count("1") / len(r["passed"]))
order = lambda s: (float(s.replace("e", "e+")) if "e" in s else 0)
t4 = {"source": "tatsu-lab/hinted-scaling-laws@c0490e53 data/results/rollouts", "method": "PR 11905 masking at H = 1 (full reference solution shown), pass rate over rollouts, mean over problems", "rungs": {}}
for rung in sorted({k[1] for k in cells}, key=order):
    per = {}
    for meth in ("mask", "truncate", "no_hint"):
        seeds = sorted(s for (m_, r_, s) in cells if m_ == meth and r_ == rung)
        per[meth] = {s: float(np.mean([np.mean(v) for v in cells[meth, rung, s].values()])) for s in seeds}
    mk = per["mask"]
    pp = {s: np.array([np.mean(v) for v in cells["mask", rung, s].values()]) for s in mk}
    same = [mk[s] for s in ("42", "62746") if s in mk]
    t4["rungs"][rung] = {"problems": len(next(iter(pp.values()))), "unhinted_mean": float(np.mean(list(per["no_hint"].values()))) if per["no_hint"] else None,
                         "mask_h1_by_seed": mk, "mask_h1_mean": float(np.mean(list(mk.values()))), "mask_h1_seed_sd": float(np.std(list(mk.values()), ddof=1)) if len(mk) > 1 else None,
                         "mask_h1_sd_same_code_42_62746": float(np.std(same, ddof=1)) if len(same) == 2 else None,
                         "mask_h1_problem_se_mean": float(np.mean([v.std(ddof=1) / math.sqrt(len(v)) for v in pp.values()])),
                         "truncate_h1_mean": float(np.mean(list(per["truncate"].values()))) if per["truncate"] else None, "seeds": sorted(mk)}
t4["swarm_sizes_flops"] = {"llama_160m_1p2b": 1.1e18, "qwen3_360m_1p6b": 3e18, "llama_200m_6b": 7.2e18}
(RES / "p25_c1_masking.json").write_text(json.dumps(t4, indent=1) + "\n")

# Task 5: post-training seed noise from public data
pt = {r["displayName"]: r for r in runs("marin_moe", {"display_name": {"$regex": "^(arm-(control|filtered)|lce40-replay-loss-(control|filtered|base))"}})}
MR = "eval/mrcr/two_shot/cap_262144/"
HEAD = ["micro_needle_recovery_ratio", "macro_needle_recovery_ratio", "micro_context_gain_nll", "micro_real_gain_nll", "micro_oracle_gain_nll", "micro_interaction_nll"]
t5 = {"mrcr_probe": {}, "replay_loss": {}, "sources": {"wandb": f"{ENTITY}/marin_moe groups snowball-mrcr-eval and snowball-replay-loss-eval", "notebook": NB40}}
for st in ("s119", "s238"):
    s0, s1, f = (json.loads(pt[f"arm-{a}-{st}-mrcr-full"]["summaryMetrics"]) for a in ("control", "control-seed1", "filtered"))
    c0, c1 = flat(json.loads(pt[f"arm-control-{st}-mrcr-full"]["config"])), flat(json.loads(pt[f"arm-control-seed1-{st}-mrcr-full"]["config"]))
    cells_ = sorted(k for k in s0 if k.startswith(MR) and k.endswith("/micro_needle_recovery_ratio") and k.count("/") == 6)
    sd_cells = [s1[k] - s0[k] for k in cells_]
    fd_cells = [f[k] - (s0[k] + s1[k]) / 2 for k in cells_]
    t5["mrcr_probe"][st] = {"config_differences": sorted(k for k in set(c0) | set(c1) if str(c0.get(k)) != str(c1.get(k))),
                            "headline": {h: {"seed0": s0[MR + h], "seed1": s1[MR + h], "filtered": f[MR + h], "seed1_minus_seed0": s1[MR + h] - s0[MR + h],
                                             "filtered_minus_control_mean": f[MR + h] - (s0[MR + h] + s1[MR + h]) / 2,
                                             "seed0_source_ci95": [s0.get(MR + h + "_ci95_low"), s0.get(MR + h + "_ci95_high")]} for h in HEAD},
                            "needle_by_distance_cells": {"cells": len(cells_), "seed_diff_rms": float(np.sqrt(np.mean(np.square(sd_cells)))), "filtered_minus_mean_rms": float(np.sqrt(np.mean(np.square(fd_cells)))),
                                                         "cells_where_filtered_gap_exceeds_seed_gap": int(sum(abs(a) > abs(b) for a, b in zip(fd_cells, sd_cells)))}}
rl = {a: json.loads(pt[f"lce40-replay-loss-{a}"]["summaryMetrics"]) for a in ("base-s0", "control-s238", "control-seed1-s238", "filtered-s238")}
for k in ("all", "kept", "flagged"):
    v = {a: rl[a][f"eval/heldout_replay/{k}/loss"] for a in rl}
    t5["replay_loss"][k] = {**v, "documents": rl["control-s238"][f"eval/heldout_replay/{k}/documents"], "seed1_minus_seed0": v["control-seed1-s238"] - v["control-s238"],
                            "filtered_minus_control_mean": v["filtered-s238"] - (v["control-s238"] + v["control-seed1-s238"]) / 2, "base_minus_seed0": v["base-s0"] - v["control-s238"]}
t5["notebook_40"] = {"what_varies": "seed: 0 against seed: 1 in the SFT training config; same base checkpoint (Snowball 67B-A2B), recipe, 238 updates, 16 x 8 H100 on cw-rno2a; seed 1 was preempted and resumed from its step-23 checkpoint",
                     "generative_mrcr_65k": {"seed0": 0.219, "seed1": 0.195, "filtered": 0.203, "seed1_minus_seed0_ci95": [-0.042, -0.005], "filtered_minus_mean": -0.005},
                     "bfcl_parity_one_attempt": {"seed0": 0.770, "seed1": 0.664, "filtered": 0.691, "seed_mcnemar_p": 0.011},
                     "ds1000_five_attempts": {"seed0": 0.230, "seed1": 0.226, "filtered": 0.244, "seed1_minus_seed0_ci95": [-0.032, 0.022]},
                     "ds1000_one_attempt": {"seed0": 0.235, "seed1": 0.235, "filtered": 0.206},
                     "training_heldout_loss_step237_seed0_filtered": {"all": [0.5239, 0.5238], "sft": [0.4059, 0.4055], "replay": [0.8460, 0.8464]}}
rsr = json.loads((RES / "rl_seed_repeats.json").read_text())
t5["rl"] = {"groups_scanned": len(rsr["groups"]), "same_config_repeats": sum(bool(g.get("same_config_repeat")) for g in rsr["groups"]),
            "snowball_gate_controls": {k: rsr["snowball_controls"][k] for k in ("pr", "seed", "replicates_share_one_seed", "n_controls", "wandb_project", "wandb_project_public", "public_runs_with_commit_in_name")},
            "hf_e6_pair": rsr["hf_e6_pair"]["comparison"]}
t5["part6b"] = json.loads((RES / "part6_paloma_and_sft.json").read_text()).get("part6b_sft_gen", "see results.md Part 6B")
(RES / "p25_post_training_noise.json").write_text(json.dumps(t5, indent=1) + "\n")

print("T1", {m: (round(v["sd"], 5), [round(x, 5) for x in v["sd_ci95"]], round(v["arm_gap_harrier_minus_main0"], 5)) for m, v in t1["pooled"].items()})
for r in full + partial + rerun:
    if "sd" in r:
        print(f"{r['kind'][:22]:22s} {str(r['flops'])[:22]:22s} {r['metric']:15s} n={r['n']:3d} df={r['df']:3d} sd={r['sd']:.5f} [{r['sd_ci95'][0]:.5f}, {r['sd_ci95'][1]:.5f}] {r['source'][:70]}")
print("T3", json.dumps({w: {k: (round(v["decision_accuracy"], 3), [round(x, 3) for x in v["ci95"]], round(v["ceiling"], 3)) for k, v in t3[w].items() if "decision_accuracy" in v} for w in ("same_size", "small_to_qwen3")}))
print("T3 diff", t3["same_size"]["obe_minus_uncheatable"], "halves", t3["same_size"]["task_halves"], "relT", rel_T, rel_T_ci)
for r, v in t4["rungs"].items():
    print("T4", r, v["unhinted_mean"], {s: round(x, 3) for s, x in v["mask_h1_by_seed"].items()}, round(v["mask_h1_mean"], 3), v["mask_h1_seed_sd"], v["mask_h1_sd_same_code_42_62746"], round(v["mask_h1_problem_se_mean"], 4), v["truncate_h1_mean"])
print("T5", json.dumps({st: {h: (round(v["seed1_minus_seed0"], 4), round(v["filtered_minus_control_mean"], 4)) for h, v in x["headline"].items()} for st, x in t5["mrcr_probe"].items()}))
print("T5 cells", {st: x["needle_by_distance_cells"] for st, x in t5["mrcr_probe"].items()}, json.dumps(t5["replay_loss"]))
