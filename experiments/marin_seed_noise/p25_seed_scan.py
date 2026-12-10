import collections
import hashlib
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ENTITY = "marin-community"
LO, HI = 5e18, 5e19
IGNORE = re.compile(r"seed|(^|\.)id$|path|name|wandb|git_|cache_dir|tmp|checkpoint|hf_|load_|tracker|run_id|tags|group|notes|_dirty|output|ray|resume|uuid|replicate|timestamp|date|watchdog|profiler", re.I)
IDENT = re.compile(r"(^|\.)id$|tracker|checkpoint|wandb|git_|cache_dir|replicate|load_checkpoint|\.name$", re.I)
INIT = re.compile(r"initiali[sz]e_from|init_from|initialize_model_from|initialize_from_checkpoint_path|initialize_from_hf", re.I)
METRICS = {"uncheatable_bpb": ["eval_dropless/uncheatable_eval/macro_bpb", "eval/uncheatable_eval/macro_bpb"],
           "paloma_bpb": ["eval_dropless/paloma/macro_bpb", "eval/paloma/macro_bpb"],
           "paloma_loss": ["eval_dropless/paloma/macro_loss", "eval/paloma/macro_loss"]}
SUMMARY_KEYS = ["throughput/total_gflops", "_step", "train/loss", "eval/loss"] + [k for v in METRICS.values() for k in v]


def gql(q, v=None):
    for i in range(5):
        try:
            r = urllib.request.Request("https://api.wandb.ai/graphql", data=json.dumps({"query": q, "variables": v or {}}).encode(), headers={"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(r, timeout=300))["data"]
        except Exception as e:
            print("retry", e, file=sys.stderr)
            time.sleep(10)
    raise RuntimeError("W&B query failed")


def runs(project, filters, fields, per=200):
    q = f'query($p:String!,$f:JSONString,$c:String){{project(name:$p,entityName:"{ENTITY}"){{runs(first:{per},after:$c,filters:$f){{pageInfo{{hasNextPage endCursor}} edges{{node{{{fields}}}}}}}}}}}'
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
    return {p: json.dumps(d, sort_keys=True) if isinstance(d, list) else d}


def pick(s, keys):
    for k in keys:
        if isinstance(s.get(k), (int, float)):
            return s[k], k
    return None, None


fields = "name displayName state createdAt group user{username} summaryMetrics(keys:" + json.dumps(SUMMARY_KEYS) + ")"
buckets = collections.defaultdict(list)
counts = {}
for p in ["marin_moe", "marin"]:
    rs = [r for r in runs(p, {"summary_metrics.throughput/total_gflops": {"$gte": LO / 1e9, "$lte": HI / 1e9}, "state": "finished"}, fields)]
    counts[p] = len(rs)
    for r in rs:
        s = json.loads(r["summaryMetrics"] or "{}")
        buckets[(p, (r["user"] or {}).get("username"), round(s["throughput/total_gflops"], -3), s.get("_step"))].append(r)
    print(p, len(rs), file=sys.stderr)

groups = []
Q = 'query($p:String!,$f:JSONString){project(name:$p,entityName:"' + ENTITY + '"){runs(first:100,filters:$f){edges{node{name config}}}}}'
for i, ((p, user, fl, step), members) in enumerate(sorted(buckets.items(), key=str)):
    if len(members) < 2:
        continue
    cfg = {}
    names = [m["name"] for m in members]
    for j in range(0, len(names), 50):
        for e in gql(Q, {"p": p, "f": json.dumps({"name": {"$in": names[j:j + 50]}})})["project"]["runs"]["edges"]:
            cfg[e["node"]["name"]] = flat(json.loads(e["node"]["config"] or "{}"))
    fp = collections.defaultdict(list)
    for m in members:
        c = cfg[m["name"]]
        fp[hashlib.sha1(json.dumps({k: v for k, v in c.items() if not IGNORE.search(k)}, sort_keys=True, default=str).encode()).hexdigest()].append(m)
    for ms in fp.values():
        if len(ms) < 2:
            continue
        cs = [cfg[m["name"]] for m in ms]
        keys = set().union(*cs)
        vary = lambda k: len({str(c.get(k)) for c in cs}) > 1
        seeds = sorted(k for k in keys if re.search("seed", k, re.I) and not re.search("reseed|holdout", k, re.I) and vary(k))
        if not seeds:
            continue
        init_vary = sorted(k for k in keys if INIT.search(k) and vary(k))
        init_set = sorted({str(c.get(k)) for c in cs for k in keys if INIT.search(k) and c.get(k) not in (None, False, "None")})
        hidden = sorted(k for k in keys if IGNORE.search(k) and not IDENT.search(k) and not re.search("seed", k, re.I) and vary(k))
        trainer_seed = any(re.search(r"(^|\.)seed(\.value)?$", k) and "data" not in k for k in seeds)
        data_seed_vals = {str(c.get(k)) for c in cs for k in keys if re.fullmatch(r"(trainer\.value\.)?data_seed(\.value)?", k)}
        data_seed_varies = any(re.search(r"data_seed", k) for k in seeds)
        if init_set:
            kind = "branch or continued training (initialize_from set)"
        elif trainer_seed and (data_seed_varies or data_seed_vals <= {"None"}):
            kind = "full seed"
        elif data_seed_varies and not trainer_seed:
            kind = "data seed only"
        elif trainer_seed:
            kind = "trainer seed only (data seed fixed)"
        else:
            kind = "other seed: " + ",".join(seeds)
        summ = [json.loads(m["summaryMetrics"] or "{}") for m in ms]
        g = {"project": p, "user": user, "flops": fl * 1e9, "step": step, "n": len(ms), "runs": sorted(m["displayName"] for m in ms), "created": [min(m["createdAt"] for m in ms), max(m["createdAt"] for m in ms)],
             "wandb_group": sorted({str(m["group"]) for m in ms}), "kind": kind, "seed_keys_varying": seeds, "init_keys_varying": init_vary, "init_values": init_set[:3],
             "hidden_non_identity_keys_varying": hidden[:10], "git_commits": sorted({str(c.get("git_commit.value")) for c in cs}),
             "model": {k.split(".")[-1]: cs[0].get(k) for k in keys if re.search(r"model\.value\.(hidden_dim|num_layers|num_experts|max_seq_len)$", k)},
             "train_loss_median": float(np.median([s["train/loss"] for s in summ if isinstance(s.get("train/loss"), (int, float))])) if any(isinstance(s.get("train/loss"), (int, float)) for s in summ) else None,
             "eval_loss_median": float(np.median([s["eval/loss"] for s in summ if isinstance(s.get("eval/loss"), (int, float))])) if any(isinstance(s.get("eval/loss"), (int, float)) for s in summ) else None,
             "metrics": {}}
        for m, ks in METRICS.items():
            got = [pick(s, ks) for s in summ]
            if all(v is not None for v, _ in got) and len({k for _, k in got}) == 1:
                v = [x for x, _ in got]
                g["metrics"][m] = {"key": got[0][1], "values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
        groups.append(g)
    if i % 50 == 0:
        print(i, len(buckets), len(groups), file=sys.stderr)

summary = []
by = collections.defaultdict(list)
for g in groups:
    if "uncheatable_bpb" in g["metrics"]:
        by[(g["project"], g["user"], g["kind"], f"{g['flops']:.1e}")].append(g)
for (p, user, kind, fl), gs in sorted(by.items()):
    df = sum(g["n"] - 1 for g in gs)
    row = {"project": p, "user": user, "kind": kind, "flops": float(fl), "groups": len(gs), "runs": sum(g["n"] for g in gs), "df": df, "max_n": max(g["n"] for g in gs),
           "example": gs[0]["runs"][0]}
    for m in METRICS:
        hs = [g for g in gs if m in g["metrics"]]
        if hs:
            d = sum(g["n"] - 1 for g in hs)
            row[m] = {"pooled_sd": math.sqrt(sum((g["n"] - 1) * g["metrics"][m]["sd"] ** 2 for g in hs) / d), "df": d,
                      "median_group_sd": float(np.median([g["metrics"][m]["sd"] for g in hs])), "mean_range": [min(g["metrics"][m]["mean"] for g in hs), max(g["metrics"][m]["mean"] for g in hs)]}
    summary.append(row)
out = {"window_flops": [LO, HI], "projects": counts, "method": "finished runs with throughput/total_gflops in the window; grouped by user, FLOPs, final step and a config fingerprint without seed, identity and path keys; kept if a seed key differs",
       "limits": "runs without throughput/total_gflops are not seen; path and name keys are outside the fingerprint, so a group can hide a data-path change (listed per group)",
       "groups": groups, "summary": summary}
(HERE / "results" / "p25_seed_scan.json").write_text(json.dumps(out, indent=1) + "\n")
for r in summary:
    u = r.get("uncheatable_bpb", {})
    print(f"{r['project']:9s} {str(r['user'])[:12]:12s} {r['flops']:.1e} {r['kind'][:30]:30s} groups={r['groups']:3d} runs={r['runs']:4d} maxn={r['max_n']:3d} sdU={u.get('pooled_sd', float('nan')):.5f} df={u.get('df')} {r['example'][:60]}")
