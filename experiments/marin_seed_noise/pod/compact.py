import glob
import gzip
import json
import sys


def lls(resps):
    out = []
    for r in resps:
        while isinstance(r, list) and r and isinstance(r[0], list):
            r = r[0]
        out.append(float(r[0]) if isinstance(r, list) else float(r))
    return out


def main(path, dest):
    res = {"samples": {}, "results": {}}
    for f in glob.glob(f"{path}/**/samples_*.jsonl", recursive=True):
        task = f.split("samples_")[-1].rsplit("_", 1)[0]
        rows = []
        for line in open(f):
            d = json.loads(line)
            doc = d["doc"]
            target = d.get("target")
            rows.append({"id": d["doc_id"], "ll": lls(d["filtered_resps"]), "gold": doc.get("answer"),
                         "subject": doc.get("subject"), "task_id": doc.get("task_id"),
                         "target_bytes": len(target.encode()) if isinstance(target, str) else None})
        res["samples"][task] = rows
    for f in glob.glob(f"{path}/**/results_*.json", recursive=True):
        r = json.load(open(f))
        res["results"].update(r.get("results", {}))
        res["config"] = {k: r.get(k) for k in ["model_name", "git_hash", "transformers_version", "lm_eval_version", "config"]}
    with gzip.open(dest, "wt") as g:
        json.dump(res, g)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
