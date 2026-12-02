#!/usr/bin/env python3
"""Part 6B-GPU: 12-seed controlled SFT on Qwen2.5-1.5B + 4-way generative variance decomposition.

For each seed s in 0..11:
  1. Full BF16 SFT of Qwen/Qwen2.5-1.5B on GSM8K train (7,473) + MATH train (7,500)
     with independent data-order seed s (2 epochs, batch 32, cosine LR 2e-5).
  2. vLLM evaluation on GSM8K test (1,319) + MATH-500 (500):
     - Greedy T=0 Pass A (canonical order)
     - Greedy T=0 Pass B (shuffled order -> isolates vLLM batch-invariance serving noise #10740!)
     - K=16 stochastic rollouts (T=0.6, top_p=0.95) -> 4-way ANOVA (seed x serving x rollout x item)!
  3. Saves compact per-(item, rollout) binary outcomes + uploads to dbuddha/marin-seed-noise-evals.
"""
import argparse
import gzip
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

SYS_PROMPT = "Solve the following math problem step by step and put your final answer inside \\boxed{}."


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + 7
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return m[-1].strip()
    m = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    return m[-1].strip() if m else ""


def norm_ans(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace("\\%", "%").strip(".")
    if s.startswith("\\text{") and s.endswith("}"):
        s = s[6:-1].strip()
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return re.sub(r"\s+", "", s)


def load_train_examples():
    exs = []
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    for r in gsm:
        gold = r["answer"].split("####")[-1].strip()
        sol = r["answer"].replace("####", "Therefore, the final answer is \\boxed{") + "}"
        exs.append((r["question"], sol))
    try:
        math_ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="train")
        for r in math_ds:
            exs.append((r["problem"], r["solution"]))
    except Exception as e:
        print(f"Note: MATH train fallback ({e}), using EleutherAI/hendrycks_math", flush=True)
        for cfg in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"):
            ds = load_dataset("EleutherAI/hendrycks_math", cfg, split="train")
            for r in ds:
                exs.append((r["problem"], r["solution"]))
    return exs


def load_eval_benchmarks():
    items = []
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    for idx, r in enumerate(gsm):
        gold = norm_ans(r["answer"].split("####")[-1].strip())
        items.append({"bench": "gsm8k", "id": idx, "q": r["question"], "gold": gold})
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    for idx, r in enumerate(m500):
        gold = norm_ans(r["answer"])
        items.append({"bench": "math500", "id": idx, "q": r["problem"], "gold": gold})
    return items


def format_prompt(q: str) -> str:
    return f"System: {SYS_PROMPT}\nUser: {q}\nAssistant:\n"


def train_sft_seed(base_model: str, seed: int, ckpt_dir: Path, epochs: int = 2, batch_size: int = 32, micro_batch: int = 2, lr: float = 1e-5):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    exs = load_train_examples()
    # Pre-tokenize all examples with loss masked on prompt; require >= 4 valid shifted target tokens
    encoded = []
    max_len = 1024
    for q, a in exs:
        p_ids = tok.encode(format_prompt(q), add_special_tokens=True)
        a_ids = tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
        ids = (p_ids + a_ids)[:max_len]
        labels = ([-100] * len(p_ids) + a_ids)[:max_len]
        if sum(x != -100 for x in labels[1:]) >= 4:
            encoded.append((ids, labels))

    # Keep FP32 master weights on 80GB H100 (autocast BF16 for matmuls) to avoid BF16 AdamW NaN/underflow
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float32, device_map="cuda", attn_implementation="sdpa")
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.01, fused=True)
    grad_accum = batch_size // micro_batch
    n = len(encoded)
    steps_per_ep = n // batch_size
    total_steps = steps_per_ep * epochs
    warmup = max(10, int(0.05 * total_steps))
    rng = np.random.default_rng(1000 + seed)

    step = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s_i in range(steps_per_ep):
            step += 1
            if step <= warmup:
                cur_lr = lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                cur_lr = lr * 0.5 * (1.0 + np.cos(np.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = float(cur_lr)

            opt.zero_grad(set_to_none=True)
            loss_val = 0.0
            for acc in range(grad_accum):
                idxs = order[s_i * batch_size + acc * micro_batch : s_i * batch_size + (acc + 1) * micro_batch]
                batch_items = [encoded[i] for i in idxs]
                ml = max(len(x[0]) for x in batch_items)
                inp = torch.full((micro_batch, ml), tok.pad_token_id, dtype=torch.long, device="cuda")
                lbl = torch.full((micro_batch, ml), -100, dtype=torch.long, device="cuda")
                msk = torch.zeros((micro_batch, ml), dtype=torch.long, device="cuda")
                for b, (ids, labs) in enumerate(batch_items):
                    L = len(ids)
                    inp[b, :L] = torch.tensor(ids, dtype=torch.long)
                    lbl[b, :L] = torch.tensor(labs, dtype=torch.long)
                    msk[b, :L] = 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=inp, attention_mask=msk, labels=lbl, use_cache=False)
                    loss = out.loss / grad_accum
                loss.backward()
                lv = float(loss.item())
                if not np.isfinite(lv):
                    raise RuntimeError(f"Non-finite loss {lv} at step {step} acc {acc}")
                loss_val += lv
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step in (1, 10, 50) or step % 100 == 0 or step == total_steps:
                print(f"[SFT seed={seed}] step {step}/{total_steps} loss={loss_val:.4f} ({time.time()-t0:.0f}s)", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(ckpt_dir)
    tok.save_pretrained(ckpt_dir)
    del model, opt
    torch.cuda.empty_cache()
    return time.time() - t0


def eval_vllm(ckpt_dir: Path, items: list, k_rollouts: int = 16, seed_eval: int = 42):
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=str(ckpt_dir), dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.88)
    prompts = [format_prompt(it["q"]) for it in items]

    # Greedy Pass A (canonical order)
    sp_g = SamplingParams(temperature=0.0, max_tokens=768, stop=["\nUser:", "\nSystem:"])
    out_a = llm.generate(prompts, sp_g)
    greedy_a = [int(norm_ans(extract_boxed(o.outputs[0].text)) == it["gold"]) for o, it in zip(out_a, items)]

    # Greedy Pass B (reversed + interleaved shuffle to trigger different vLLM batching!)
    perm = list(np.random.default_rng(777).permutation(len(prompts)))
    out_b_shuf = llm.generate([prompts[i] for i in perm], sp_g)
    greedy_b = [0] * len(items)
    for pos, o in enumerate(out_b_shuf):
        orig_i = perm[pos]
        greedy_b[orig_i] = int(norm_ans(extract_boxed(o.outputs[0].text)) == items[orig_i]["gold"])

    # K stochastic rollouts (T=0.6, top_p=0.95)
    sp_k = SamplingParams(temperature=0.6, top_p=0.95, n=k_rollouts, max_tokens=768, seed=seed_eval, stop=["\nUser:", "\nSystem:"])
    out_k = llm.generate(prompts, sp_k)
    rollouts = []
    for o, it in zip(out_k, items):
        bits = [int(norm_ans(extract_boxed(cand.text)) == it["gold"]) for cand in o.outputs]
        rollouts.append(bits)

    del llm
    torch.cuda.empty_cache()
    return greedy_a, greedy_b, rollouts, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--k-rollouts", type=int, default=16)
    ap.add_argument("--out-dir", default="/workspace/part6b_sft")
    ap.add_argument("--upload-repo", default="dbuddha/marin-seed-noise-evals")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_eval_benchmarks()
    token = os.environ.get("HF_TOKEN") or Path.home().joinpath(".cache/huggingface/token").read_text().strip()
    api = HfApi(token=token) if args.upload_repo else None

    for s_str in args.seeds.split(","):
        s = int(s_str.strip())
        out_path = out_dir / f"qwen25_1p5b_sft_seed{s:02d}.json.gz"
        if out_path.exists():
            print(f"SKIP existing {out_path}", flush=True)
            continue
        ckpt_dir = out_dir / f"tmp_ckpt_s{s:02d}"
        t_train = train_sft_seed(args.base_model, s, ckpt_dir)
        ga, gb, roll, t_eval = eval_vllm(ckpt_dir, items, k_rollouts=args.k_rollouts)
        shutil.rmtree(ckpt_dir, ignore_errors=True)

        # Summarize per benchmark
        summary = {}
        for bname in ("gsm8k", "math500"):
            idxs = [i for i, it in enumerate(items) if it["bench"] == bname]
            a_m = float(np.mean([ga[i] for i in idxs]))
            b_m = float(np.mean([gb[i] for i in idxs]))
            flips = int(sum(ga[i] != gb[i] for i in idxs))
            r_m = float(np.mean([np.mean(roll[i]) for i in idxs]))
            summary[bname] = {"n": len(idxs), "greedy_a": a_m, "greedy_b": b_m, "greedy_aa_flips": flips, "avg_at_k": r_m}
        payload = {
            "base_model": args.base_model,
            "seed": s,
            "k_rollouts": args.k_rollouts,
            "train_sec": round(t_train, 1),
            "eval_sec": round(t_eval, 1),
            "summary": summary,
            "items": [
                {"bench": it["bench"], "id": it["id"], "ga": ga[i], "gb": gb[i], "roll": "".join(str(b) for b in roll[i])}
                for i, it in enumerate(items)
            ],
        }
        with gzip.open(out_path, "wt") as f:
            json.dump(payload, f)
        print(f"DONE SFT seed {s}: train={t_train:.0f}s eval={t_eval:.0f}s summary={summary}", flush=True)
        if api:
            api.upload_file(path_or_fileobj=str(out_path), path_in_repo=f"part6b_sft_gen/{out_path.name}", repo_id=args.upload_repo, repo_type="dataset")


if __name__ == "__main__":
    main()
