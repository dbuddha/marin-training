import collections
import json
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ENTITY = "marin-community"
SERVER = "rl|RL|Rl|grpo|GRPO|rlvr|RLVR|ppo|PPO|dpo|DPO|snowball|Snowball|skyrl|SkyRL|sft|SFT|post_train|post-train|posttrain"
RL = re.compile(r"(^|[^a-z])(rl|ppo|dpo)([^a-z]|$)|grpo|rlvr|snowball|skyrl|math-rl|rl-math", re.I)
SFT = re.compile(r"sft|post[-_]?train", re.I)
REP = re.compile(r"control|ctrl|repro|seed|replicate|rerun|(^|[-_])rep\d*([-_]|$)|-r\d+$|-s\d+(-|$)", re.I)
STRIP = r"(-[0-9a-f]{6,12}$|\d{4}\.\d{2}\.\d{2}|-\d{8}-\d{6}|-\d{8}|seed[_-]?\d+|-s\d+(?=-|$)|-r\d+$|-rep\d*|-repro(-[a-z])?|-c\d+$|-\d+$)"
METRIC = re.compile(r"^train/loss$|eval|reward|acc|pass@|aime|math500|math_500|gsm8k|olympiad", re.I)
SKIP = re.compile(r"lmeval|evalchemy|mrcr|olmo-base-eval|^d?belay", re.I)
IGNORE = re.compile(r"seed|(^|\.)id$|path|name|wandb|git_|cache_dir|tmp|checkpoint|tracker|run_id|tags|group|output|uuid|timestamp|date", re.I)
HF = ["open-athena/Snowball-67B-A2B-Math-RL-E6-Step20-Repaired", "open-athena/Snowball-67B-A2B-Math-RL-E6-Repro-Step20"]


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


def get(url):
    return urllib.request.urlopen(url, timeout=120).read().decode()


projects = [e["node"]["name"] for e in gql(f'{{entity(name:"{ENTITY}"){{projects(first:200){{edges{{node{{name runCount}}}}}}}}}}')["entity"]["projects"]["edges"]]
out = {"projects_searched": projects, "skipped": "eval-only runs (lmeval, evalchemy, mrcr) and Data Belay pretraining arms", "groups": [], "keyword_singletons": {}, "snowball_controls": {}, "hf_e6_pair": {}}

for p in projects:
    rs = [r for r in runs(p, {"display_name": {"$regex": SERVER}}, "name displayName state createdAt user{username}") if (RL.search(r["displayName"]) or SFT.search(r["displayName"])) and not SKIP.search(r["displayName"])]
    groups = collections.defaultdict(list)
    for r in rs:
        groups[((r["user"] or {}).get("username"), re.sub(STRIP, "#", r["displayName"].lower()))].append(r)
    for (user, key), members in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if len(members) < 2:
            if REP.search(members[0]["displayName"]):
                out["keyword_singletons"].setdefault(p, []).append(members[0]["displayName"])
            continue
        kind = "rl" if any(RL.search(m["displayName"]) for m in members) else "sft"
        finished = [m for m in members if m["state"] == "finished"]
        g = {"project": p, "user": user, "key": key, "kind": kind, "runs": len(members), "distinct_names": len({m["displayName"] for m in members}),
             "states": dict(collections.Counter(m["state"] for m in members)), "created": [min(m["createdAt"] for m in members), max(m["createdAt"] for m in members)],
             "names": sorted({m["displayName"] for m in members})[:12]}
        if len(finished) >= 2:
            g["finished_read"] = min(len(finished), 60)
            full = runs(p, {"name": {"$in": [m["name"] for m in finished[:60]]}}, "name displayName config summaryMetrics")
            cfg = [flat(json.loads(r["config"] or "{}")) for r in full]
            summ = [json.loads(r["summaryMetrics"] or "{}") for r in full]
            keys = set().union(*cfg)
            g["config_diff"] = sorted(k for k in keys if not IGNORE.search(k) and len({str(c.get(k)) for c in cfg}) > 1)[:20]
            g["init_checkpoint_differs"] = sorted(k for k in keys if re.search("initiali[sz]e", k) and len({str(c.get(k)) for c in cfg}) > 1)
            g["seeds"] = sorted({str(v) for c in cfg for k, v in c.items() if k.endswith("seed.value") or k.endswith(".seed") or k == "seed"})
            g["final_steps"] = sorted({s.get("_step") for s in summ}, key=str)
            common = set.intersection(*[{k for k, v in s.items() if METRIC.search(k) and isinstance(v, (int, float))} for s in summ])
            g["metrics_logged"] = sorted(common)[:40]
            g["n_metrics_logged"] = len(common)
            g["spread"] = {k: {"n": len(summ), "values": [s[k] for s in summ], "mean": float(np.mean([s[k] for s in summ])), "sd": float(np.std([s[k] for s in summ], ddof=1))}
                           for k in sorted(common) if re.search(r"^eval|/eval|reward|acc|^train/loss$", k)}
            g["spread"] = dict(list(g["spread"].items())[:15])
            g["same_config_repeat"] = not g["config_diff"] and not g["init_checkpoint_differs"] and len(g["final_steps"]) == 1
        out["groups"].append(g)

sha = json.loads(subprocess.run(["gh", "pr", "view", "10740", "--repo", "marin-community/marin", "--json", "mergeCommit,state,title"], capture_output=True, text=True, check=True).stdout)
src = subprocess.run(["gh", "api", f"repos/marin-community/marin/contents/experiments/post_training/snowball_rl.py?ref={sha['mergeCommit']['oid']}", "-H", "Accept: application/vnd.github.raw"], capture_output=True, text=True, check=True).stdout
doc = subprocess.run(["gh", "api", f"repos/marin-community/marin/contents/docs/recipes/rl-experiments.md?ref={sha['mergeCommit']['oid']}", "-H", "Accept: application/vnd.github.raw"], capture_output=True, text=True, check=True).stdout
commit, revision = re.search(r'ControlPin\(name, "(\w+)", "([\d.]+)", count\)', src).groups()
pins = dict((a, int(b)) for a, b in re.findall(r'\("([\w-]+)", (\d+)\)', src.split("control_pins")[1]))
wb_project = re.search(r"Snowball project is `([\w-]+)`", doc).group(1)
expected = [f"{k}-{commit}-r{i}" for k, n in pins.items() for i in range(n)]
hits = {p: [r["displayName"] for r in runs(p, {"display_name": {"$regex": commit}}, "displayName")] for p in projects}
out["snowball_controls"] = {"pr": f"marin-community/marin#10740 ({sha['state']}, merge {sha['mergeCommit']['oid'][:10]})", "seed": int(re.search(r"^SEED = (\d+)", src, re.M).group(1)),
                            "replicates_share_one_seed": "copies of a gated preset with one seed" in doc, "control_commit": commit, "pin_revision": revision, "pins": pins,
                            "n_controls": sum(pins.values()), "expected_names": expected, "wandb_project": f"{ENTITY}/{wb_project}",
                            "wandb_project_public": wb_project in projects, "public_runs_with_commit_in_name": {p: h for p, h in hits.items() if h}}

for m in HF:
    card = get(f"https://huggingface.co/{m}/raw/main/README.md")
    field = lambda k: (re.search(rf"- {k}: `?([^`\n]+)`?", card) or [None, None])[1]
    out["hf_e6_pair"][m] = {"wandb_links": re.findall(r"https?://(?:www\.)?wandb\.ai/\S+", card), "arm": field("Arm"), "step": field("Step"),
                            "router_state": (re.search(r"Router state: \*\*([^*]+)\*\*", card) or [None, None])[1],
                            "aime24_math500_olympiadbench": [float(x) for x in field("Held-out AIME24 / MATH-500 / OlympiadBench").split(" / ")],
                            "source_artifact": field("Source artifact"), "issue": field("Experiment issue"), "evidence": field("Evidence archive")}
evals = get("https://huggingface.co/datasets/penfever/snowball-67b-a2b-math-rl-artifacts/raw/main/MATH_EVALS.md")
a, b = (out["hf_e6_pair"][m]["aime24_math500_olympiadbench"] for m in HF)
out["hf_e6_pair"]["comparison"] = {"repro_minus_original": [round(y - x, 2) for x, y in zip(a, b)],
                                   "evidence_rows": [l[:400] for l in evals.splitlines() if l.startswith("| E6")],
                                   "same_config_repeat": False,
                                   "why": "the cards give different router-bias handling (original: SFT router-bias repaired by transplant; repro: frozen router bias), so the pair confounds run-to-run noise with the router fix; n=1 per arm, no seed spread"}

(HERE / "results" / "rl_seed_repeats.json").write_text(json.dumps(out, indent=1))
for g in out["groups"]:
    if g["kind"] == "rl" or g.get("same_config_repeat"):
        print(f"{g['project']:10s} {str(g['user'])[:12]:12s} {g['kind']} runs={g['runs']:4d} names={g['distinct_names']:3d} {g['states']} {g['key'][:60]} same_cfg={g.get('same_config_repeat')} diff={g.get('config_diff', [])[:3]} metrics={g.get('n_metrics_logged')}")
print("singletons with repeat words:", json.dumps(out["keyword_singletons"])[:1500])
print(json.dumps(out["snowball_controls"], indent=1)[:1500])
print(json.dumps(out["hf_e6_pair"], indent=1)[:2500])
