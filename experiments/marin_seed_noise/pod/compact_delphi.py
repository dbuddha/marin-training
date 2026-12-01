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


def arg_cont_chars(args_obj):
    if isinstance(args_obj, dict):
        conts = []
        for k in sorted(args_obj, key=lambda x: int(x.split("_")[-1]) if x.split("_")[-1].isdigit() else 0):
            v = args_obj[k]
            if isinstance(v, list) and len(v) >= 2 and isinstance(v[1], str):
                conts.append(len(v[1]))
        return conts if conts else None
    if isinstance(args_obj, list):
        conts = [len(v[1]) for v in args_obj if isinstance(v, list) and len(v) >= 2 and isinstance(v[1], str)]
        return conts if conts else None
    return None


def choice_lengths(doc, task):
    if "endings" in doc and isinstance(doc["endings"], list):
        return [len(str(x)) for x in doc["endings"]]
    if "choices" in doc and isinstance(doc["choices"], dict) and "text" in doc["choices"]:
        return [len(str(x)) for x in doc["choices"]["text"]]
    if "choices" in doc and isinstance(doc["choices"], list):
        return [len(str(x)) for x in doc["choices"]]
    return None


def gold_index(doc, target):
    if isinstance(doc.get("answer"), int):
        return doc["answer"]
    if isinstance(target, int):
        return target
    if isinstance(doc.get("label"), str) and doc["label"].isdigit():
        return int(doc["label"])
    if "choices" in doc and isinstance(doc["choices"], dict) and "label" in doc["choices"]:
        ak = doc.get("answerKey")
        if ak in doc["choices"]["label"]:
            return doc["choices"]["label"].index(ak)
    return None


def main(path, dest):
    res = {"samples": {}, "results": {}}
    for f in sorted(glob.glob(f"{path}/**/samples_*.jsonl", recursive=True)):
        task = f.split("samples_")[-1].rsplit("_", 1)[0]
        rows = []
        for line in open(f):
            d = json.loads(line)
            doc = d["doc"]
            target = d.get("target")
            row = {
                "id": d["doc_id"],
                "ll": lls(d["filtered_resps"]),
                "gold": gold_index(doc, target),
                "subject": doc.get("subject"),
                "task_id": doc.get("task_id"),
                "target_bytes": len(target.encode()) if isinstance(target, str) else None,
            }
            ac = arg_cont_chars(d.get("arguments"))
            if ac is not None:
                row["arg_cont_chars"] = ac
            cl = choice_lengths(doc, task)
            if cl is not None:
                row["choice_chars"] = cl
            for mk in ("acc", "acc_norm", "choice_logprob", "bpb"):
                if mk in d and isinstance(d[mk], (int, float)):
                    row[mk] = float(d[mk])
            rows.append(row)
        res["samples"][task] = rows
    for f in sorted(glob.glob(f"{path}/**/results_*.json", recursive=True)):
        r = json.load(open(f))
        res["results"].update(r.get("results", {}))
        res["config"] = {k: r.get(k) for k in ["model_name", "git_hash", "transformers_version", "lm_eval_version", "config"]}
    with gzip.open(dest, "wt") as g:
        json.dump(res, g)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
