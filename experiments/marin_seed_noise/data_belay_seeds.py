import collections
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
ENTITY = "marin-community"
METRICS = ["uncheatable_eval/macro_bpb", "uncheatable_eval/macro_loss", "paloma/macro_bpb", "paloma/macro_loss"]
PREFIXES = ["eval/", "eval_dropless/"]
IDENTITY = re.compile(r"(^|\.)id$|\.name$|path|tracker\.|_wandb|completion_marker", re.I)


def gql(q, v=None):
    r = urllib.request.Request("https://api.wandb.ai/graphql", data=json.dumps({"query": q, "variables": v or {}}).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))["data"]


def runs(project, filters, fields):
    q = f'query($p:String!,$f:JSONString,$c:String){{project(name:$p,entityName:"{ENTITY}"){{runs(first:100,after:$c,filters:$f){{pageInfo{{hasNextPage endCursor}} edges{{node{{{fields}}}}}}}}}}}'
    out, c = [], None
    while True:
        R = gql(q, {"p": project, "f": json.dumps(filters), "c": c})["project"]["runs"]
        out += [e["node"] for e in R["edges"]]
        if not R["pageInfo"]["hasNextPage"]:
            return out
        c = R["pageInfo"]["endCursor"]


def flat(d, p=""):
    if isinstance(d, dict):
        o = {}
        for k, v in d.items():
            o.update(flat(v, f"{p}.{k}" if p else k))
        return o
    return {p: json.dumps(d) if isinstance(d, list) else d}


def last_logged(project, name, key):
    spec = json.dumps({"keys": ["_step", key], "samples": 1000})
    q = f'query{{project(name:"{project}",entityName:"{ENTITY}"){{run(name:"{name}"){{sampledHistory(specs:[{json.dumps(spec)}])}}}}}}'
    h = [r for r in gql(q)["project"]["run"]["sampledHistory"][0] if key in r]
    return max(h, key=lambda r: r["_step"]) if h else None


def summarize(v):
    v = np.array(v, dtype=float)
    n, sd = len(v), float(np.std(v, ddof=1))
    lo, hi = sd * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1)), sd * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
    return {"n": n, "values": v.tolist(), "mean": float(v.mean()), "sd": sd, "sd_ci95": [float(lo), float(hi)], "sd_pct_of_mean": 100 * sd / float(v.mean())}


projects = [e["node"]["name"] for e in gql(f'{{entity(name:"{ENTITY}"){{projects(first:200){{edges{{node{{name}}}}}}}}}}')["entity"]["projects"]["edges"]]
allruns = {p: runs(p, {"display_name": {"$regex": "dbelay"}}, "name displayName state user{username} summaryMetrics(keys:[\"throughput/total_gflops\",\"_step\"])") for p in projects}
allruns = {p: r for p, r in allruns.items() if r}
out = {"source": f"W&B {ENTITY}, projects searched: {projects}", "belay_data_project_public": "belay-data" in projects,
       "projects_with_dbelay": {p: len(r) for p, r in allruns.items()},
       "states": {p: dict(collections.Counter(x["state"] for x in r)) for p, r in allruns.items()}, "groups": [], "same_seed_reruns": [], "rungs": {},
       "metric_note": "Data Belay runs have expert_axis_size 1. In experiments/grug/fast_track/train.py the dropless evaluator runs only when mesh.shape['expert'] > 1 and then logs under 'eval'; at expert size 1 grug_moe falls back to the local scatter/sonic path, which drops no tokens. So eval_dropless/ is never logged and eval/ is already dropless here. The Data Belay README names eval/ keys as its metrics."}

for p, rs in allruns.items():
    flops = collections.defaultdict(list)
    for r in rs:
        m = re.match(r"dbelay-(main-)?(d\d+)", r["displayName"])
        g = json.loads(r["summaryMetrics"] or "{}").get("throughput/total_gflops")
        if m and g:
            flops[("fast-track " if m.group(1) else "vanilla ") + m.group(2)].append(g * 1e9)
    out["rungs"][p] = {k: {"runs": len(v), "min_flops": min(v), "max_flops": max(v)} for k, v in sorted(flops.items())}

    names = [r["displayName"] for r in rs if r["state"] == "finished" and re.search(r"control.*-s\d+(-|$)", r["displayName"])]
    out["unfinished_controls"] = [r["displayName"] for r in rs if r["state"] != "finished" and "control" in r["displayName"]]
    groups = collections.defaultdict(list)
    for n in names:
        groups[re.sub(r"-s\d+(?=-|$)", "-s#", n)].append(n)
    full = {r["displayName"]: r for r in runs(p, {"display_name": {"$in": names}}, "name displayName state user{username} config summaryMetrics")}

    for key, members in sorted(groups.items()):
        members.sort(key=lambda n: int(re.search(r"-s(\d+)", n).group(1)))
        cfg = {n: flat(json.loads(full[n]["config"] or "{}")) for n in members}
        summ = {n: json.loads(full[n]["summaryMetrics"] or "{}") for n in members}
        keys = set().union(*cfg.values())
        diff = sorted(k for k in keys if len({str(c.get(k)) for c in cfg.values()}) > 1)
        other = {k: {n: cfg[n].get(k) for n in members} for k in diff if not IDENTITY.search(k) and not k.endswith(".seed")}
        c0 = cfg[members[0]]
        g = {"group": key, "project": p, "user": sorted({(full[n]["user"] or {}).get("username") for n in members}), "n": len(members), "runs": members,
             "seeds": [cfg[n].get("trainer.value.trainer.seed") for n in members],
             "model": {k.split(".")[-1]: c0.get(k) for k in ["model.value.hidden_dim", "model.value.num_layers", "model.value.num_experts", "model.value.num_experts_per_token", "model.value.capacity_factor"]},
             "expert_axis_size": c0.get("trainer.value.expert_axis_size"), "dropless_eval_config": c0.get("eval.value.dropless_eval"),
             "train_steps": c0.get("trainer.value.trainer.num_train_steps"), "batch_size": c0.get("trainer.value.trainer.train_batch_size"),
             "final_step": sorted({s.get("_step") for s in summ.values()}),
             "flops": float(np.median([s["throughput/total_gflops"] * 1e9 for s in summ.values()])),
             "tokens": float(np.median([s.get("throughput/total_tokens", np.nan) for s in summ.values()])),
             "config_diff_identity_or_path": [k for k in diff if IDENTITY.search(k)],
             "config_diff_other": other, "metrics": {}}
        for pre in PREFIXES:
            for m in METRICS:
                k = pre + m
                v = [summ[n].get(k) for n in members]
                if not any(x is not None for x in v):
                    continue
                last = [last_logged(p, full[n]["name"], k) for n in members]
                g["metrics"][k] = summarize([x for x in v if x is not None]) | {"last_logged_step": sorted({x["_step"] for x in last if x}),
                                                                              "summary_equals_last_logged": all(x and abs(x[k] - y) < 1e-12 for x, y in zip(last, v) if y is not None)}
        g["metrics_absent"] = [pre + m for pre in PREFIXES for m in METRICS if pre + m not in g["metrics"]]
        out["groups"].append(g)

out["max_dbelay_flops"] = max(v["max_flops"] for r in out["rungs"].values() for v in r.values())
out["any_rung_1e19_to_3e19"] = any(1e19 <= v["max_flops"] and v["min_flops"] <= 3e19 for r in out["rungs"].values() for v in r.values())
by = {g["group"]: g for g in out["groups"]}
for a, b in [("dbelay-d512-control-s#", "dbelay-d512-control-s#-rno")]:
    if a in by and b in by:
        sa = {s: i for i, s in enumerate(by[a]["seeds"])}
        pairs = [(sa[s], j) for j, s in enumerate(by[b]["seeds"]) if s in sa]
        ca, cb = (flat(json.loads(full[n]["config"])) for n in (by[a]["runs"][0], by[b]["runs"][0]))
        d = [k for k in set(ca) | set(cb) if str(ca.get(k)) != str(cb.get(k)) and not IDENTITY.search(k)]
        row = {"groups": [a, b], "seeds": [by[b]["seeds"][j] for _, j in pairs], "note": "same seed, different cluster (us-east vs rno)",
               "config_diff_non_identity": sorted(k for k in d if "cache_dir" not in k), "cache_dirs_differ": sum("cache_dir" in k for k in d)}
        for k in by[a]["metrics"]:
            if k in by[b]["metrics"]:
                d = [by[b]["metrics"][k]["values"][j] - by[a]["metrics"][k]["values"][i] for i, j in pairs]
                row[k] = {"diffs": d, "mean_abs_diff": float(np.mean(np.abs(d))), "rerun_sd": float(np.std(d, ddof=1) / np.sqrt(2)) if len(d) > 1 else None}
        out["same_seed_reruns"].append(row)

(HERE / "results" / "data_belay_seeds.json").write_text(json.dumps(out, indent=1))
for g in out["groups"]:
    print(f"{g['group']:34s} n={g['n']:2d} flops={g['flops']:.2e} steps={g['final_step']} other_diff={list(g['config_diff_other'])}")
    for k, v in g["metrics"].items():
        print(f"   {k:40s} mean={v['mean']:.4f} sd={v['sd']:.4f} ({v['sd_pct_of_mean']:.2f}%) ci=[{v['sd_ci95'][0]:.4f}, {v['sd_ci95'][1]:.4f}] last_step={v['last_logged_step']} ok={v['summary_equals_last_logged']}")
    print("   absent:", g["metrics_absent"])
for r in out["same_seed_reruns"]:
    print("same-seed reruns", r["seeds"], {k: round(v["rerun_sd"], 5) for k, v in r.items() if isinstance(v, dict)})
print("rungs", json.dumps(out["rungs"], indent=1))
print("any rung 1e19-3e19:", out["any_rung_1e19_to_3e19"], "max", f"{out['max_dbelay_flops']:.2e}", "unfinished controls:", out["unfinished_controls"])
