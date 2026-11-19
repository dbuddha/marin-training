import io
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[1] / "marin_mixture_research/data"
SRC = DATA / "datadecide-instances"
OUT = DATA / "datadecide-extract"
SIZES = {"150M", "300M", "530M", "750M", "1B"}


def plan(path):
    steps = defaultdict(set)
    with tarfile.open(path, "r:gz") as t:
        for name in t.getnames():
            p = name.split("/")
            if len(p) == 4 and p[1] in SIZES and p[3].startswith("step-"):
                steps[(p[1], p[2])].add(int(p[3][5:-7]))
                top = p[0]
    shared, final = {}, {}
    for size in SIZES:
        seeds = [s for (z, s) in steps if z == size]
        shared[size] = max(set.intersection(*(steps[(size, s)] for s in seeds)))
        final[size] = max(steps[(size, "seed-2")])
    want = {f"{top}/{z}/{s}/step-{shared[z]}.tar.gz": (z, s) for (z, s) in steps}
    return want, shared, final, top


def rows(inner, recipe, size, seed, step):
    files = {m.name.split("/")[-1]: m for m in inner.getmembers() if m.isfile()}
    for name, m in files.items():
        if not name.endswith("-metrics.json"):
            continue
        sub = name[: -len("-metrics.json")]
        primary = json.load(inner.extractfile(m))["task_config"]["primary_metric"]
        task = "mmlu" if sub.startswith("mmlu_") else sub
        for line in inner.extractfile(files[f"{sub}-predictions.jsonl"]):
            d = json.loads(line)
            lpc = [o["logits_per_char"] for o in d["model_output"]]
            g = d["metrics"]["correct_choice"]
            yield (recipe, size, seed, step, task, f"{sub}:{d['doc_id']}", d["metrics"][primary],
                   lpc[g], lpc[g] - max(x for i, x in enumerate(lpc) if i != g))


COMMON = {"150M": 37500, "300M": 45000, "1B": 69369}


def main(recipe, common=False):
    path = SRC / f"{recipe}.tar.gz"
    want, shared, final, top = plan(path)
    out = OUT
    if common:
        shared = COMMON
        want = {f"{top}/{z}/{s}/step-{shared[z]}.tar.gz": (z, s) for (z, s) in set(want.values()) if z in shared}
        out = DATA / "datadecide-extract-common"
    cols = [[] for _ in range(9)]
    with tarfile.open(path, "r|gz") as t:
        for m in t:
            if m.name in want:
                size, seed = want[m.name]
                inner = tarfile.open(fileobj=io.BytesIO(t.extractfile(m).read()), mode="r:gz")
                for r in rows(inner, recipe, size, seed, shared[size]):
                    for c, v in zip(cols, r):
                        c.append(v)
    names = ["recipe", "size", "seed", "step", "task", "item", "correct", "gold_lpc", "margin_lpc"]
    out.mkdir(exist_ok=True)
    pq.write_table(pa.table(dict(zip(names, cols))), out / f"{recipe}.parquet")
    (out / f"{recipe}.steps.json").write_text(json.dumps({"shared": shared, "final": final}, indent=1))
    print(recipe, len(cols[0]), shared)


if __name__ == "__main__":
    main(sys.argv[1], "--common" in sys.argv)
