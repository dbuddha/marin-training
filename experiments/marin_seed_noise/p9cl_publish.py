"""Compact the 79 Part 9C-L outputs like Part 9 and publish them.

Uses p9_publish.compact (prompt and choice text and local paths dropped) and
checks every file against results/p9cl_units.json before upload.
Usage: p9cl_publish.py OUTPUTS_DIR OUT_DIR [--upload]
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from p9_publish import compact, units_of

HERE = Path(__file__).resolve().parent
DST, PREFIX = "dbuddha/marin-seed-noise-evals", "part9_llama_deletions"


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    U = json.loads((HERE / "results/p9cl_units.json").read_text())
    man, bad = [], []
    for f in sorted(src.glob("p9cl_*/*/*.json.gz")):
        key = f"{f.parent.name}/{f.name.removesuffix('.json.gz')}"
        c, ref, srcp = compact(json.load(gzip.open(f, "rt"))), U[key], f"outputs/{f.relative_to(src)}"
        u, b = units_of(c)
        ok = c["scorer"] == ref["scorer"] and set(u) == set(ref["units"]) and all(
            np.allclose(u[k][:3], ref["units"][k][:3], rtol=1e-12, atol=0) and u[k][3] == ref["units"][k][3] for k in u)
        ok = ok and set(b) == set(ref["bpb"]) and all(abs(b[k] - ref["bpb"][k]) < 1e-6 for k in b)
        dst = out / f"{key}.json.gz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(dst, "wt") as g:
            json.dump({"checkpoint": key, "source": srcp, **c}, g, separators=(",", ":"))
        n = sum(len(t["instances"]) for t in c["tasks"] if ":bpb" not in t["task"])
        man.append({"checkpoint": key, "source": srcp, "verified": ok, "instances": n, "bytes": dst.stat().st_size})
        bad += [] if ok else [key]
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(len(man), "files", len(bad), "failed", round(sum(m["bytes"] for m in man) / 1e6, 1), "MB", bad)
    if "--upload" in sys.argv and not bad and len(man) == len(U):
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
        api = HfApi()
        old = [p for p in api.list_repo_files(DST, repo_type="dataset") if p.startswith(PREFIX + "/")]
        ops = [CommitOperationDelete(p) for p in old]
        ops += [CommitOperationAdd(f"{PREFIX}/{p.relative_to(out)}", str(p)) for p in sorted(out.rglob("*")) if p.is_file()]
        print(api.create_commit(DST, ops, repo_type="dataset",
                                commit_message="Part 9C-L: compact outputs (no prompt or choice text), replacing the raw upload").oid)


if __name__ == "__main__":
    main()
