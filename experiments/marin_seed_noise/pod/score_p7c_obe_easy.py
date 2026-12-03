#!/usr/bin/env python3
"""Score Part 7C (Llama-160M/1.2B) HF checkpoints on Calvin's exact 51-task OBE Easy BPB (OLMo-Eval@b0cb464f).

Downloads each checkpoint's config.json + model.safetensors from dbuddha/marin-seed-noise-part7-ckpts,
loads into LlamaLM, evaluates all 88,592 gold continuations in exact length-sorted BF16 batches
(purely causal attention: right-padding cannot affect positions 0..L-1), and uploads compact per-item
.json.gz files to dbuddha/marin-seed-noise-evals/part7c_obe_easy/.
"""
import argparse
import gzip
import json
import math
import os
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn.functional as F
import datasets as _ds
from huggingface_hub import HfApi, hf_hub_download, list_repo_files
from safetensors.torch import load_file
from transformers import AutoTokenizer

_CANONICAL_DS = {
    "openai_humaneval": "openai/openai_humaneval",
    "gsm8k": "openai/gsm8k",
    "commonsense_qa": "tau/commonsense_qa",
    "piqa": "ybisk/piqa",
    "social_i_qa": "allenai/social_i_qa",
    "winogrande": "allenai/winogrande",
}
_orig_load_dataset = _ds.load_dataset
_orig_load_builder = _ds.load_dataset_builder


def _patched_load_dataset(path, *a, **kw):
    return _orig_load_dataset(_CANONICAL_DS.get(path, path), *a, **kw)


def _patched_load_builder(path, *a, **kw):
    return _orig_load_builder(_CANONICAL_DS.get(path, path), *a, **kw)


_ds.load_dataset = _patched_load_dataset
_ds.load_dataset_builder = _patched_load_builder

from score_calvin_fast import build_tokenized_suite
from train_part7 import FALLBACK_TOK, LlamaLM, build_rope_cache


@torch.no_grad()
def score_llama_lm(model: LlamaLM, items: list, pad_id: int, max_tokens_per_batch: int = 32768, max_batch: int = 256):
    t0 = time.time()
    model.eval()
    max_seq = max(it[0] for it in items)
    cos, sin = build_rope_cache(max_seq, model.head_dim, device="cuda")
    n = len(items)
    bpbs = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and (j - i) < max_batch and items[j][0] * (j - i + 1) <= max_tokens_per_batch:
            j += 1
        batch = items[i:j]
        bsz = len(batch)
        max_l = batch[-1][0]
        inp = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        for bi, it in enumerate(batch):
            L = it[0]
            inp[bi, :L] = torch.tensor(it[4], dtype=torch.long)
        inp = inp.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(inp, cos, sin)  # (B, L, D)
        for bi, it in enumerate(batch):
            L, start, n_bytes = it[0], it[5], it[6]
            sub_h = h[bi, start - 1 : L - 1, :]
            sub_logits = F.linear(sub_h, model.lm_head.weight).float()
            sub_tgt = inp[bi, start:L]
            nll = float(F.cross_entropy(sub_logits, sub_tgt, reduction="sum").item())
            bpbs[i + bi] = nll / (n_bytes * math.log(2.0))
        i = j

    dt = time.time() - t0
    instances = {}
    for it, bpb in zip(items, bpbs):
        _, spec, doc_id, native_id, _, _, _ = it
        instances.setdefault(spec, []).append({"id": doc_id, "native_id": native_id, "bpb": round(float(bpb), 6)})
    for spec in instances:
        instances[spec].sort(key=lambda r: r["id"])
    metrics = {spec: {"bpb": float(np.mean([r["bpb"] for r in rows])), "n": len(rows)} for spec, rows in instances.items()}
    return metrics, instances, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="p7c_160m_")
    ap.add_argument("--ckpt-repo", default="dbuddha/marin-seed-noise-part7-ckpts")
    ap.add_argument("--upload-repo", default="dbuddha/marin-seed-noise-evals")
    ap.add_argument("--out-dir", default="/workspace/part7c_obe_easy")
    ap.add_argument("--cache-path", default="/workspace/obe_easy_llama3_2048.pkl")
    args = ap.parse_args()

    tok_hf = os.environ.get("HF_TOKEN") or Path.home().joinpath(".cache/huggingface/token").read_text().strip()
    api = HfApi(token=tok_hf)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cache tokenizer locally for build_tokenized_suite
    tok_dir = Path("/workspace/llama3_tok_dir")
    if not tok_dir.exists():
        tok = AutoTokenizer.from_pretrained(FALLBACK_TOK, token=tok_hf)
        tok.save_pretrained(tok_dir)
    else:
        tok = AutoTokenizer.from_pretrained(str(tok_dir))
    pad_id = tok.eos_token_id

    items = build_tokenized_suite(tok_dir, max_length=2048, cache_path=args.cache_path)

    # List available checkpoints matching prefix on HF
    files = list_repo_files(args.ckpt_repo, repo_type="model", token=tok_hf)
    ckpts = sorted({f.split("/")[0] for f in files if f.startswith(args.prefix) and f.endswith("/model.safetensors")})
    print(f"Found {len(ckpts)} HF checkpoints matching '{args.prefix}'", flush=True)

    existing_hf = set(list_repo_files(args.upload_repo, repo_type="dataset", token=tok_hf))
    for name in ckpts:
        hf_dest = f"part7c_obe_easy/{name}.json.gz"
        out_path = out_dir / f"{name}.json.gz"
        if out_path.exists() or hf_dest in existing_hf:
            print(f"SKIP already scored {name}", flush=True)
            continue
        cfg_p = hf_hub_download(args.ckpt_repo, f"{name}/config.json", repo_type="model", token=tok_hf)
        sf_p = hf_hub_download(args.ckpt_repo, f"{name}/model.safetensors", repo_type="model", token=tok_hf)
        cfg = json.loads(Path(cfg_p).read_text())
        model = LlamaLM(
            vocab_size=cfg["vocab_size"], d_model=cfg["hidden_size"],
            n_layers=cfg["num_hidden_layers"], n_heads=cfg["num_attention_heads"],
            ffn_dim=cfg["intermediate_size"], split_qkv=cfg["split_qkv"], qk_norm=cfg["qk_norm"],
        )
        sd = load_file(sf_p)
        model.load_state_dict(sd, strict=False)
        model.lm_head.weight = model.embed.weight
        model = model.to(dtype=torch.bfloat16, device="cuda")

        metrics, instances, dt = score_llama_lm(model, items, pad_id=pad_id)
        del model
        torch.cuda.empty_cache()
        macro_bpb = float(np.mean([v["bpb"] for v in metrics.values()]))
        payload = {"run_name": name, "config": cfg, "elapsed_sec": round(dt, 1), "macro_leaf_bpb": macro_bpb, "metrics": metrics, "instances": instances}
        with gzip.open(out_path, "wt") as f:
            json.dump(payload, f)
        print(f"DONE {name}: leaf_macro_bpb={macro_bpb:.5f} ({len(metrics)} leaf tasks, {dt:.1f}s)", flush=True)
        api.upload_file(path_or_fileobj=str(out_path), path_in_repo=hf_dest, repo_id=args.upload_repo, repo_type="dataset")
        # Remove local downloaded safetensors blob to save disk
        try:
            Path(sf_p).resolve().unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()
