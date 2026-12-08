"""Compact the 609 Part 9 eval outputs used in the analysis and publish them.

Each output keeps per-task metrics and, per question, doc id, label, instance
metrics and per-choice (sum logprob, tokens, chars, BPB); prompt and choice text
and local paths are dropped. Every file is checked against results/p9_units.json
before upload. Usage: p9_publish.py [--local KEY=PATH ...] [--upload]
"""
import argparse
import gzip
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from p9_extract import UNCOND, unit

HERE = Path(__file__).resolve().parent
SRC, DST = "dbuddha/marin-p9-work", "dbuddha/marin-seed-noise-evals"
OUT = Path(os.environ.get("P9_PUB_OUT", "/workspace/pub")) / "part9_ppl_vs_acc"
R = lambda v: None if v is None else float(f"{v:.8g}")


def compact(x):
    specs = [t["task"] for t in x["metrics"]["tasks"]]
    inst = {}
    for k, rows in x["instances"].items():
        inst[k if k in specs else next(s for s in specs if re.sub(r"_[0-9a-f]{6}$", "", k) == s.replace(":", "_"))] = rows
    tasks = []
    for t in x["metrics"]["tasks"]:
        c = t.get("config") or {}
        rows = [[r["doc_id"], r.get("native_id"), r.get("label") if len(r["model_output"]) > 1 else None, r.get("instance_metrics"),
                 [[R(o.get("sum_logits")), o.get("num_tokens"), o.get("num_chars"), R(o.get("bits_per_byte"))] for o in r["model_output"]]]
                for r in inst[t["task"]]]
        tasks.append({"task": t["task"], "primary_metric": t["primary_metric"], "metrics": t["metrics"], "num_instances": t.get("num_instances"),
                      "num_fewshot": c.get("num_fewshot"), "data_source": c.get("data_source"), "instances": rows})
    scorer = (x["metrics"].get("scorer") or {}).get("name") or ("official" if "experiment_id" in x["metrics"] else None)
    return {"scorer": scorer, "model_hash": (x["metrics"].get("config") or {}).get("model_hash"),
            "columns": ["doc_id", "native_id", "label", "instance_metrics", "choices: [sum_logprob, num_tokens, num_chars, bits_per_byte]"],
            "tasks": tasks}


def units_of(c):
    parts, bpb = {}, {}
    for t in c["tasks"]:
        rows, spec = t["instances"], t["task"]
        if ":bpb" in spec:
            bpb[spec] = float(np.mean([r[4][int(r[2])][3] if len(r[4]) > 1 else r[4][0][3] for r in rows]))
            continue
        name, sc = t["primary_metric"].split(":")
        v, n = t["metrics"][name][sc], len(rows)
        k = 2 if spec.split(":")[0] in UNCOND else 1
        chance = 0.0 if spec == "lambada" else float(np.mean([k / len(r[4]) for r in rows]))
        parts.setdefault(unit(spec), []).append((v, v * (1 - v) / n, chance, n))
    units = {u: [float(np.mean([p[0] for p in ps])), float(sum(p[1] for p in ps) / len(ps) ** 2),
                 float(np.mean([p[2] for p in ps])), int(sum(p[3] for p in ps))] for u, ps in parts.items()}
    return units, bpb


def one(job):
    key, src, local, ref = job
    if local:
        p = local
    else:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(SRC, src, repo_type="dataset", local_dir="/workspace/raw")
    c = compact(json.load(gzip.open(p, "rt")))
    if not local:
        os.remove(p)
    u, b = units_of(c)
    ok = c["scorer"] == ref["scorer"] and set(u) == set(ref["units"]) and all(
        np.allclose(u[k][:3], ref["units"][k][:3], rtol=1e-12, atol=0) and u[k][3] == ref["units"][k][3] for k in u)
    ok = ok and set(b) == set(ref["bpb"]) and all(abs(b[k] - ref["bpb"][k]) < 1e-6 for k in b)
    out = OUT / f"{key}.json.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as f:
        json.dump({"checkpoint": key, "source": src, **c}, f, separators=(",", ":"))
    return key, src, ok, sum(len(t["instances"]) for t in c["tasks"] if ":bpb" not in t["task"]), out.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="append", default=[])
    ap.add_argument("--only-local", action="store_true")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    U = json.loads((HERE / "results" / "p9_units.json").read_text())
    local = dict(s.split("=", 1) for s in a.local)
    jobs = [(k, v["source"], local.get(k), v) for k, v in U.items() if k in local or (not a.only_local and v["source"].startswith("outputs/"))]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, jobs))
    bad = [r for r in res if not r[2]]
    man = [{"checkpoint": k, "source": s, "verified": ok, "instances": n, "bytes": b} for k, s, ok, n, b in sorted(res)]
    (OUT / f"manifest{'_local' if a.only_local else ''}.json").write_text(json.dumps(man, indent=1))
    print(len(res), "files", len(bad), "failed", round(sum(r[4] for r in res) / 1e9, 2), "GB", flush=True)
    if a.upload and not bad:
        from huggingface_hub import HfApi
        for f in ["p9_units.json", "p9_swarm.json", "p9_swarm_single_se.json", "p9_family.json"]:
            (OUT / "summary").mkdir(exist_ok=True)
            (OUT / "summary" / f).write_text((HERE / "results" / f).read_text())
        HfApi().upload_folder(repo_id=DST, repo_type="dataset", folder_path=str(OUT), path_in_repo="part9_ppl_vs_acc",
                              commit_message="Add Part 9 compact per-question outputs (609 checkpoints)")
        print("uploaded", flush=True)


if __name__ == "__main__":
    main()
