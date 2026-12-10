import collections
import json
import math
import re
import urllib.request
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
METRICS = ["eval/uncheatable_eval/macro_bpb", "eval/paloma/macro_bpb", "eval_dropless/uncheatable_eval/macro_bpb"]
SKIP_USERS = {"moojink"}
SKIP_PREFIX = ("evalchemy", "olmo-base-eval")
SEED = r"(seed[_-]?\d+|trainer[_-]?\d+|dup[-_]seed\d+[-_]?|[-_]\d{8}\b|-[0-9a-f]{6}$|\d{4}\.\d{2}\.\d{2}|-s\d+(?=(-[a-z]+)?$))"
IGNORE = re.compile(r"seed|(^|\.)id$|path|name|wandb|git_|cache_dir|tmp|checkpoint|hf_|load_|tracker|run_id|tags|group|notes|_dirty|output|ray|resume|uuid", re.I)
Z = 1.96 + 0.84


def gql(q, v):
    r = urllib.request.Request("https://api.wandb.ai/graphql", data=json.dumps({"query": q, "variables": v}).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=180))


def runs(project, pattern, full=False):
    fields = "name displayName state user{username}" + (" config summaryMetrics" if full else "")
    q = f'query($p:String!,$f:JSONString,$c:String){{project(name:$p,entityName:"marin-community"){{runs(first:100,after:$c,filters:$f){{pageInfo{{hasNextPage endCursor}} edges{{node{{{fields}}}}}}}}}}}'
    out, c = [], None
    while True:
        R = gql(q, {"p": project, "f": json.dumps(pattern), "c": c})["data"]["project"]["runs"]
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
    return {p: json.dumps(d, sort_keys=True) if isinstance(d, list) else d}


def compute(s, c):
    if s.get("throughput/total_gflops"):
        return s["throughput/total_gflops"] * 1e9
    bs = c.get("trainer.value.train_batch_size") or c.get("trainer.value.trainer.train_batch_size")
    if s.get("throughput/flops_per_example") and bs:
        return s["throughput/flops_per_example"] * s["_step"] * bs
    return None


groups = collections.defaultdict(list)
for project in ["marin_moe", "marin"]:
    for pat in ["seed", "dup|repeat|replicate|rerun|noise|twin", "-s[0-9]+(-[a-z]+)?$"]:
        for r in runs(project, {"display_name": {"$regex": pat}, "state": "finished"}):
            u = (r["user"] or {}).get("username")
            if u in SKIP_USERS or r["displayName"].startswith(SKIP_PREFIX):
                continue
            groups[(project, u, re.sub(SEED, "#", r["displayName"].lower()))].append(r["displayName"])

out = {"groups": [], "experiments": {}}
for (project, user, key), names in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
    names = sorted(set(names))
    if len(names) < 2:
        continue
    full = runs(project, {"display_name": {"$in": names}}, full=True)
    cfg = [flat(json.loads(r["config"] or "{}")) for r in full]
    summ = [json.loads(r["summaryMetrics"] or "{}") for r in full]
    keys = set().union(*cfg)
    diff = sorted(k for k in keys if not IGNORE.search(k) and len({str(c.get(k)) for c in cfg}) > 1)
    steps = {s.get("_step") for s in summ}
    g = {"project": project, "user": user, "key": key, "n": len(full), "runs": [r["displayName"] for r in full], "config_diff": diff[:12], "same_step": len(steps) == 1}
    fl = [compute(s, c) for s, c in zip(summ, cfg)]
    g["flops"] = float(np.median([x for x in fl if x])) if any(fl) else None
    for m in METRICS:
        v = [s.get(m) for s in summ]
        if all(isinstance(x, (int, float)) for x in v):
            g[m] = {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
    g["clean"] = not diff and g["same_step"]
    out["groups"].append(g)

for name, pat in {"will_d512_mix": r"^h100-d512-mix", "calvin_prefix": r"^prefix_", "calvin_branch": r"^branch_", "calvin_fiberrep": r"fiberrep_", "calvin_wsd80": r"^wsd80_repeat"}.items():
    gs = [g for g in out["groups"] if re.search(pat, g["key"]) and g["clean"] and METRICS[0] in g]
    if len(gs) < 2:
        continue
    m = METRICS[2] if all(METRICS[2] in g for g in gs) else METRICS[0]
    pooled = math.sqrt(sum((g["n"] - 1) * g[m]["sd"] ** 2 for g in gs) / sum(g["n"] - 1 for g in gs))
    means = {g["key"]: g[m]["mean"] for g in gs}
    gaps = sorted(abs(a - b) for i, a in enumerate(means.values()) for b in list(means.values())[i + 1:])
    need = lambda d: {"z": math.ceil(2 * Z ** 2 * pooled ** 2 / d ** 2), "t": next(n for n in range(2, 10000) if stats.nct.sf(stats.t.ppf(0.975, 2 * n - 2), 2 * n - 2, d / pooled / math.sqrt(2 / n)) >= 0.8)}
    out["experiments"][name] = {"metric": m, "groups": len(gs), "df": sum(g["n"] - 1 for g in gs), "pooled_sd": pooled,
                                "flops": [g["flops"] for g in gs], "gap_min": gaps[0], "gap_median": float(np.median(gaps)), "gap_median_in_sd": float(np.median(gaps)) / pooled,
                                "seeds_for": {str(d): need(d) for d in (0.001, 0.002, 0.005)}}

(HERE / "results" / "wandb_seed_groups.json").write_text(json.dumps(out, indent=1))
for g in out["groups"]:
    if METRICS[0] in g and g["n"] >= 3:
        print(f"{str(g["user"])[:10]:10s} n={g['n']:2d} clean={g['clean']!s:5s} flops={g['flops'] or 0:.1e} sd={g[METRICS[0]]['sd']:.4f} {g['key'][:60]} {g['config_diff'][:3] if not g['clean'] else ''}")
for k, v in out["experiments"].items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a != "flops"}, f"{min(x for x in v['flops'] if x):.1e}-{max(x for x in v['flops'] if x):.1e}")
