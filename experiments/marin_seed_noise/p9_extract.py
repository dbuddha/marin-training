import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
UNCOND = {"arc_challenge", "csqa"}
GROUPS = {f"mmlu_{s}": g for g, subs in json.loads((HERE / "mmlu_groups.json").read_text()).items() for s in subs}


def unit(spec):
    base = spec.split(":")[0]
    if ":bpb" in spec:
        return None
    return "mmlu_" + GROUPS[base] if base in GROUPS else base


def extract(path):
    x = json.load(gzip.open(path, "rt"))
    parts = defaultdict(list)
    bpb = {}
    for t in x["metrics"]["tasks"]:
        spec = t["task"]
        rows = x["instances"][spec]
        if ":bpb" in spec:
            g = [r["model_output"][int(r["label"])] if len(r["model_output"]) > 1 else r["model_output"][0] for r in rows]
            bpb[spec] = float(np.mean([o["bits_per_byte"] for o in g]))
            continue
        name, scorer = t["primary_metric"].split(":")
        v = t["metrics"][name][scorer]
        n = len(rows)
        k = 2 if spec.split(":")[0] in UNCOND else 1
        chance = 0.0 if spec == "lambada" else float(np.mean([k / len(r["model_output"]) for r in rows]))
        parts[unit(spec)].append((v, v * (1 - v) / n, chance, n))
    units = {}
    for u, ps in parts.items():
        k = len(ps)
        units[u] = [float(np.mean([p[0] for p in ps])), float(sum(p[1] for p in ps) / k ** 2),
                    float(np.mean([p[2] for p in ps])), int(sum(p[3] for p in ps))]
    return {"units": units, "bpb": bpb, "scorer": x["metrics"].get("scorer")}


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    res = {}
    for f in sorted(src.rglob("*.json.gz")):
        if "/logs/" in str(f) or f.name.endswith(("_ref.json.gz", "_l100.json.gz", "_refB.json.gz")):
            continue
        res[f"{f.parent.name}/{f.name.removesuffix('.json.gz')}"] = extract(f)
    out.write_text(json.dumps(res))
    print(len(res), "checkpoints")
