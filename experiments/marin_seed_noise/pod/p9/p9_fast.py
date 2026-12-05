import argparse
import asyncio
import gzip
import hashlib
import json
import os
import pickle
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import olmo_eval.evals.suites  # noqa: F401
import olmo_eval.evals.tasks  # noqa: F401
from olmo_eval.common.configs import expand_tasks
from olmo_eval.common.types.base import LMOutput, Response
from olmo_eval.evals.tasks.common import get_task
from olmo_eval.inference.tokenizer_utils import encode_context_and_continuation, get_bos_token_ids
from olmo_eval.runners.io.builders import build_predictions
from olmo_eval.runners.processing.utils import get_metric_metadata


def load_tasks(specs, limit):
    out = []
    for spec in expand_tasks(specs):
        task = get_task(spec)
        if limit:
            task.config = replace(task.config, limit=limit)
        insts = list(task.instances)
        if task.config.limit and len(insts) > task.config.limit:
            insts = random.Random(task.config.seed).sample(insts, task.config.limit)
        out.append((spec, task, insts, [task.format_request(i) for i in insts]))
    return out


def tokenize(tasks, tok, max_len):
    bos = get_bos_token_ids(tok) if getattr(tok, "add_bos_token", False) else []
    rows, ctxs, wholes = [], {}, []
    for ti, (_, _, _, reqs) in enumerate(tasks):
        for ii, req in enumerate(reqs):
            ml = req.max_length or max_len
            for j, cont in enumerate(req.continuations or ()):
                c = req.continuation_prompts[j] if req.continuation_prompts else req.prompt
                if c == "":
                    rows.append((ti, ii, j, ml, None, len(wholes)))
                    wholes.append(cont)
                    continue
                n = len(c) - len(c.rstrip())
                if n:
                    c, cont = c[:-n], c[-n:] + cont
                rows.append((ti, ii, j, ml, ctxs.setdefault(c, len(ctxs)), len(wholes)))
                wholes.append(c + cont)

    def enc(texts):
        out = []
        for i in range(0, len(texts), 4096):
            out += tok(texts[i:i + 4096], add_special_tokens=False)["input_ids"]
        return out

    cenc, wenc = enc(list(ctxs)), enc(wholes)
    seqs, meta = [], []
    for ti, ii, j, ml, ci, wi in rows:
        if ci is None:
            c, x = get_bos_token_ids(tok), wenc[wi]
        else:
            c = cenc[ci]
            c, x = bos + c, wenc[wi][len(c):]
        over = len(c) + len(x) - (ml - 1)
        seqs.append(np.array((c + x)[-(ml - 1):], dtype=np.int32))
        meta.append((ti, ii, j, max(0, len(c) - max(0, over))))
    return seqs, meta


@torch.no_grad()
def score(model, seqs, meta, budget, dev):
    n = len(seqs)
    lens = np.array([len(s) for s in seqs])
    order = np.argsort(lens, kind="stable")
    lps, greedy = [None] * n, [None] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and (j - i + 1) * lens[order[j]] <= budget:
            j += 1
        idx = order[i:j]
        L = lens[idx[-1]]
        if all(lens[k] - max(meta[k][3], 1) <= 0 for k in idx):
            for k in idx:
                lps[k], greedy[k] = [], True
            i = j
            continue
        inp = torch.zeros((len(idx), L), dtype=torch.long)
        rows, cols, own = [], [], []
        for b, k in enumerate(idx):
            inp[b, :lens[k]] = torch.from_numpy(seqs[k].astype(np.int64))
            s = max(meta[k][3], 1)
            p = np.arange(s - 1, lens[k] - 1)
            rows.append(np.full(len(p), b))
            cols.append(p)
            own.append(np.full(len(p), k))
        own = np.concatenate(own)
        rows, cols = torch.from_numpy(np.concatenate(rows)), torch.from_numpy(np.concatenate(cols))
        tgt = inp[rows, cols + 1].to(dev)
        h = model.model(input_ids=inp.to(dev), use_cache=False).last_hidden_state
        sel = h[rows.to(dev), cols.to(dev)]
        lp, am = [], []
        for c in range(0, len(sel), 4096):
            z = model.lm_head(sel[c:c + 4096]).float()
            t = tgt[c:c + 4096]
            zt = z.gather(1, t[:, None])[:, 0]
            lp.append(zt - z.logsumexp(-1))
            am.append(zt >= z.max(-1).values)
        lp, am = torch.cat(lp).cpu().numpy(), torch.cat(am).cpu().numpy()
        cuts = np.flatnonzero(np.diff(own)) + 1
        for seg_lp, seg_am, seg_own in zip(np.split(lp, cuts), np.split(am, cuts), np.split(own, cuts)):
            lps[seg_own[0]] = seg_lp.tolist()
            greedy[seg_own[0]] = bool(seg_am.all())
        for k in idx:
            if lps[k] is None:
                lps[k], greedy[k] = [], True
        i = j
    return lps, greedy


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not (isinstance(v, str) and len(v) > 200)}
    if isinstance(x, list):
        return [strip(v) for v in x if not (isinstance(v, str) and len(v) > 200)]
    return x


def metrics(tasks, seqs, meta, lps, greedy):
    outs = {}
    for k, (ti, ii, j, _) in enumerate(meta):
        s = float(sum(lps[k]))
        outs.setdefault((ti, ii), {})[j] = LMOutput(
            text=tasks[ti][3][ii].continuations[j], logprobs=[{"logprob": v} for v in lps[k]],
            metadata={"total_logprob": s, "sum_logits": s, "num_tokens": len(lps[k]),
                      "num_tokens_all": int(len(seqs[k])), "is_greedy": greedy[k]})
    res = {"tasks": [], "errors": []}
    inst = {}
    for ti, (spec, task, insts, reqs) in enumerate(tasks):
        rs = [Response(instance=insts[ii], request=reqs[ii],
                       outputs=[outs[(ti, ii)][j] for j in range(len(outs[(ti, ii)]))])
              for ii in range(len(insts)) if (ti, ii) in outs]
        scored = asyncio.run(task.score_responses(rs))
        res["tasks"].append({"task": spec, "metrics": task.compute_metrics(scored), "num_instances": len(scored),
                             "primary_metric": get_metric_metadata(task)})
        inst[spec] = [strip(p) for p in build_predictions(scored, metrics=task.config.metrics)]
    return res, inst


def run_model(model, tasks, out, budget=65536, cache="/root/p9cache", device="cuda"):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model)
    cfg = json.loads((Path(model) / "config.json").read_text())
    max_len = int(cfg.get("max_position_embeddings", 2048))
    th = hashlib.sha256(b"".join((Path(model) / f).read_bytes() for f in ["tokenizer.json", "tokenizer_config.json"]
                                 if (Path(model) / f).exists()) + b"v2").hexdigest()[:12]
    key = hashlib.sha256(json.dumps([[(t[0], len(t[2])) for t in tasks], max_len, th]).encode()).hexdigest()[:16]
    cp = Path(cache) / f"{key}.pkl"
    if cp.exists():
        seqs, meta = pickle.loads(cp.read_bytes())
    else:
        seqs, meta = tokenize(tasks, tok, max_len)
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps((seqs, meta), protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp, cp)
    t1 = time.time()
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).to(device).eval()
    lps, greedy = score(m, seqs, meta, budget, device)
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    t2 = time.time()
    res, inst = metrics(tasks, seqs, meta, lps, greedy)
    res["scorer"] = {"name": "p9_fast", "max_len": max_len, "n_seqs": len(seqs), "n_tokens": int(sum(len(s) for s in seqs)),
                     "prep_sec": round(t1 - t0, 1), "score_sec": round(t2 - t1, 1), "total_sec": round(time.time() - t0, 1)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as g:
        json.dump({"metrics": res, "instances": inst}, g)
    return res["scorer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--specs", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=int, default=65536)
    ap.add_argument("--cache", default="/root/p9cache")
    a = ap.parse_args()
    tasks = load_tasks(json.loads(a.specs), a.limit)
    print(json.dumps(run_model(a.model, tasks, a.out, a.budget, a.cache, a.device)))


if __name__ == "__main__":
    main()
