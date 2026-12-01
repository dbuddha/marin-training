import gzip
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/root/hf")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

import olmo_eval.evals.suites  # noqa: F401
import olmo_eval.evals.tasks  # noqa: F401
from olmo_eval.common.configs import expand_tasks
from olmo_eval.evals.tasks.common import get_task
from olmo_eval.inference.tokenizer_utils import encode_context_and_continuation

TASKS_51 = [
    "minerva_math:bpb:olmo3base",
    "olmobase:easy:code:bpb",
    "arc:bpb:olmo3base",
    "mmlu:bpb",
    "csqa:bpb:olmo3base",
    "hellaswag:bpb:olmo3base",
    "winogrande:bpb:olmo3base",
    "socialiqa:bpb:olmo3base",
    "piqa:bpb:olmo3base",
    "coqa:bpb:olmo3base",
    "drop:bpb:olmo3base",
    "jeopardy:bpb:olmo3base",
    "naturalqs:bpb:olmo3base",
    "squad:bpb:olmo3base",
    "sciq:bpb:olmo3base",
    "basic_skills:bpb:olmo3base",
    "lambada:bpb:olmo3base",
    "medmcqa:bpb:olmo3base",
]

SWARMS = [
    ("llama_160m_1p2b", "mariner-llama-160m"),
    ("llama_200m_6b", "mariner-llama-200m"),
    ("qwen3_360m_1p6b", "mariner-qwen3-360m"),
]


def _build_one_task(spec, tok_dir, max_length):
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    task = get_task(spec)
    rows = []
    for doc_id, inst in enumerate(task.instances):
        req = task.format_request(inst)
        conts = req.continuations or ()
        if not conts:
            continue
        if len(conts) > 1:
            gidx = inst.metadata.get("gold_idx")
            idx = gidx if (gidx is not None and 0 <= gidx < len(conts)) else 0
        else:
            idx = 0
        cont = conts[idx]
        num_bytes = len(cont.encode("utf-8")) if cont else 0
        if num_bytes == 0:
            continue
        c_prompts = req.continuation_prompts
        prompt = c_prompts[idx] if c_prompts else req.prompt
        ctx_ids, cont_ids = encode_context_and_continuation(tok, prompt, cont)
        if not cont_ids:
            continue
        full_ids = ctx_ids + cont_ids
        if len(full_ids) > max_length:
            shift = len(full_ids) - max_length
            full_ids = full_ids[-max_length:]
            ctx_len = max(0, len(ctx_ids) - shift)
        else:
            ctx_len = len(ctx_ids)
        start = max(1, ctx_len)
        if start >= len(full_ids):
            continue
        rows.append((len(full_ids), spec, doc_id, inst.metadata.get("id", f"doc_{doc_id}"), full_ids, start, num_bytes))
    return spec, rows


def build_tokenized_suite(tok_dir, max_length, cache_path=None):
    import pickle
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if cache_path and Path(cache_path).exists():
        print(f"Loaded cached tokenized suite from {cache_path}", flush=True)
        return pickle.loads(Path(cache_path).read_bytes())
    specs = expand_tasks(TASKS_51)
    print(f"Expanded {len(TASKS_51)} suite specs -> {len(specs)} leaf tasks (16 threads)", flush=True)
    items = []
    done = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_build_one_task, spec, tok_dir, max_length) for spec in specs]
        for fut in as_completed(futs):
            spec, rows = fut.result()
            items.extend(rows)
            done += 1
            if done % 20 == 0 or done == len(specs):
                print(f"  tokenized {done}/{len(specs)} tasks ({len(items)} items)", flush=True)
    items.sort(key=lambda x: x[0])
    print(f"Built {len(items)} tokenized gold-continuation items (max_len={items[-1][0] if items else 0})", flush=True)
    if cache_path:
        Path(cache_path).write_bytes(pickle.dumps(items, protocol=pickle.HIGHEST_PROTOCOL))
        print(f"Saved tokenized cache to {cache_path}", flush=True)
    return items


@torch.no_grad()
def score_model(ckpt_dir, items, pad_id, max_tokens_per_batch=32768, max_batch=256):
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), dtype=torch.bfloat16).to("cuda")
    model.eval()
    n = len(items)
    bpbs = [0.0] * n
    i = 0
    while i < n:
        # Pack length-sorted items up to token budget
        j = i + 1
        while j < n and (j - i) < max_batch and items[j][0] * (j - i + 1) <= max_tokens_per_batch:
            j += 1
        batch = items[i:j]
        bsz = len(batch)
        max_l = batch[-1][0]
        inp = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((bsz, max_l), dtype=torch.long)
        for bi, it in enumerate(batch):
            ids = it[4]
            L = len(ids)
            inp[bi, :L] = torch.tensor(ids, dtype=torch.long)
            mask[bi, :L] = 1
        inp = inp.cuda(non_blocking=True)
        mask = mask.cuda(non_blocking=True)
        logits = model(input_ids=inp, attention_mask=mask).logits  # (B, L, V)
        # Compute continuation NLL per item in FP32
        for bi, it in enumerate(batch):
            L = it[0]
            start = it[5]
            n_bytes = it[6]
            # Logits at [start-1 .. L-2] predict targets at [start .. L-1]
            sub_logits = logits[bi, start - 1 : L - 1, :].float()
            sub_tgt = inp[bi, start:L]
            nll = float(F.cross_entropy(sub_logits, sub_tgt, reduction="sum").item())
            bpbs[i + bi] = nll / (n_bytes * math.log(2.0))
        i = j

    del model
    torch.cuda.empty_cache()
    dt = time.time() - t0
    print(f"Scored {ckpt_dir.name}: {n} items in {dt:.1f}s ({n / dt:.0f} items/sec)", flush=True)

    instances = {}
    for it, bpb in zip(items, bpbs):
        _, spec, doc_id, native_id, _, _, _ = it
        instances.setdefault(spec, []).append({"id": doc_id, "native_id": native_id, "bpb": bpb})
    for spec in instances:
        instances[spec].sort(key=lambda r: r["id"])
    metrics = {spec: {"bpb": float(np.mean([r["bpb"] for r in rows])), "n": len(rows)} for spec, rows in instances.items()}
    return {"metrics": metrics, "instances": instances}


def run_swarm(swarm_tag, repo, sha, reps, keep_ckpt=False, suffix=""):
    local_root = Path(f"/root/m_calvin/{swarm_tag}")
    first_dir = local_root / reps[0]
    if not first_dir.exists():
        snapshot_download(repo_id=repo, revision=sha, allow_patterns=[f"{reps[0]}/*"], local_dir=str(local_root))
    tok = AutoTokenizer.from_pretrained(str(first_dir))
    cfg = json.loads((first_dir / "config.json").read_text())
    max_len = int(cfg.get("max_position_embeddings", 4096))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    import hashlib
    tok_json = first_dir / "tokenizer.json"
    tok_hash = hashlib.sha256(tok_json.read_bytes()).hexdigest()[:8] if tok_json.exists() else swarm_tag
    cache_path = f"/tmp/calvin_items_{tok_hash}_maxlen{max_len}.pkl"
    legacy_cache = f"/tmp/calvin_items_maxlen{max_len}.pkl"
    if not Path(cache_path).exists() and swarm_tag == "llama_160m_1p2b" and Path(legacy_cache).exists():
        shutil.copy2(legacy_cache, cache_path)
    items = build_tokenized_suite(first_dir, max_len, cache_path=cache_path)

    for rep in reps:
        out_gz = Path(f"/workspace/out_calvin/{swarm_tag}/{rep}{suffix}.json.gz")
        if out_gz.exists():
            print(f"SKIP {out_gz}", flush=True)
            continue
        ckpt_dir = local_root / rep
        if not ckpt_dir.exists():
            snapshot_download(repo_id=repo, revision=sha, allow_patterns=[f"{rep}/*"], local_dir=str(local_root))
        res = score_model(ckpt_dir, items, pad_id)
        if len(res["instances"]) < 100:
            raise RuntimeError(f"Expected >=100 tasks, got {len(res['instances'])}")
        out_gz.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out_gz, "wt") as g:
            json.dump(res, g)
        if not keep_ckpt:
            shutil.rmtree(ckpt_dir, ignore_errors=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    pins = json.loads(Path("/workspace/manifest_pins.json").read_text())
    if mode == "pilot":
        repo = pins["mariner-llama-160m"]["repo"]
        sha = pins["mariner-llama-160m"]["sha"]
        run_swarm("llama_160m_1p2b", repo, sha, ["proportional_repeat_00"], keep_ckpt=True, suffix="_p1")
        run_swarm("llama_160m_1p2b", repo, sha, ["proportional_repeat_00"], keep_ckpt=True, suffix="_p2")
    elif mode == "all":
        for swarm_tag, pin_key in SWARMS:
            repo = pins[pin_key]["repo"]
            sha = pins[pin_key]["sha"]
            reps = [f"proportional_repeat_{i:02d}" for i in range(10)]
            run_swarm(swarm_tag, repo, sha, reps, keep_ckpt=False)
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
