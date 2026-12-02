#!/usr/bin/env python3
"""Part 7: Controlled pretraining engine (Belay d512 & Calvin 160M) with:
  - Per-parameter-name isolated CPU weight initialization (init_seed)
  - Pre-shuffled local uint32 mmap pools (data_seed) + Slot-Replacement Coupling
  - Deterministic mathematical No-Op Null A/B (fused QKV vs split Q,K,V with bit-identical step-0 weights)
  - Exact deterministic mode vs standard non-deterministic BF16 hardware-noise arm
  - In-loop stratified 2M-token Paloma-16 state trajectories + 4096-dim JL weight sketch
  - Final full Paloma-16 evaluation (nats/token + BPB + per-1024-window + token-class split)
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi
from transformers import AutoTokenizer

try:
    from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
    HAS_LIGER = True
except Exception:
    HAS_LIGER = False

LLAMA3_TOK = "meta-llama/Llama-3.1-8B"
FALLBACK_TOK = "marin-community/marin-8b-base"


def param_seed(init_seed: int, name: str) -> int:
    h = hashlib.sha256(f"{init_seed}:{name}".encode()).digest()
    return int.from_bytes(h[:8], "little") % (2**63 - 1)


def init_normal_cpu(shape, std: float, init_seed: int, name: str):
    g = torch.Generator(device="cpu").manual_seed(param_seed(init_seed, name))
    return torch.empty(shape, dtype=torch.float32).normal_(0.0, std, generator=g)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        orig = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(orig)


def build_rope_cache(seq_len: int, head_dim: int, base: float = 500000.0, device="cuda"):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs)[None, None, :, :], torch.sin(freqs)[None, None, :, :]


def apply_rope(x, cos, sin):
    # x: (B, H, T, D)
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c = cos[:, :, : x.shape[2], :].to(x.dtype)
    s = sin[:, :, : x.shape[2], :].to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class LlamaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, split_qkv: bool = False, qk_norm: bool = False):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.split_qkv = split_qkv
        self.qk_norm = qk_norm

        self.attn_norm = RMSNorm(d_model)
        if split_qkv:
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
        else:
            self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.ffn_norm = RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.attn_norm(x)
        if self.split_qkv:
            q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        else:
            q, k, v = self.qkv_proj(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(a)

        h2 = self.ffn_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class LlamaLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, ffn_dim: int, split_qkv: bool = False, qk_norm: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.head_dim = d_model // n_heads
        self.split_qkv = split_qkv
        self.qk_norm = qk_norm

        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([LlamaBlock(d_model, n_heads, ffn_dim, split_qkv=split_qkv, qk_norm=qk_norm) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Tie input and output embeddings
        self.lm_head.weight = self.embed.weight

    def init_isolated(self, init_seed: int):
        # Per-parameter-name isolated CPU RNG -> adding QK-Norm or splitting QKV NEVER shifts any other weight!
        std = 0.02
        resid_std = 0.02 / math.sqrt(2.0 * self.n_layers)
        with torch.no_grad():
            self.embed.weight.copy_(init_normal_cpu(self.embed.weight.shape, std, init_seed, "embed.weight"))
            self.final_norm.weight.fill_(1.0)
            for l, blk in enumerate(self.layers):
                blk.attn_norm.weight.fill_(1.0)
                blk.ffn_norm.weight.fill_(1.0)
                qkv_w = init_normal_cpu((3 * self.d_model, self.d_model), std, init_seed, f"layers.{l}.qkv_proj")
                if blk.split_qkv:
                    q_w, k_w, v_w = qkv_w.chunk(3, dim=0)
                    blk.q_proj.weight.copy_(q_w)
                    blk.k_proj.weight.copy_(k_w)
                    blk.v_proj.weight.copy_(v_w)
                else:
                    blk.qkv_proj.weight.copy_(qkv_w)
                if blk.qk_norm:
                    blk.q_norm.weight.fill_(1.0)
                    blk.k_norm.weight.fill_(1.0)
                blk.o_proj.weight.copy_(init_normal_cpu(blk.o_proj.weight.shape, resid_std, init_seed, f"layers.{l}.o_proj"))
                blk.gate_proj.weight.copy_(init_normal_cpu(blk.gate_proj.weight.shape, std, init_seed, f"layers.{l}.gate_proj"))
                blk.up_proj.weight.copy_(init_normal_cpu(blk.up_proj.weight.shape, std, init_seed, f"layers.{l}.up_proj"))
                blk.down_proj.weight.copy_(init_normal_cpu(blk.down_proj.weight.shape, resid_std, init_seed, f"layers.{l}.down_proj"))

    def forward_hidden(self, input_ids, cos, sin):
        x = self.embed(input_ids)
        for blk in self.layers:
            x = blk(x, cos, sin)
        return self.final_norm(x)


def canonical_weight_hash(model: LlamaLM) -> str:
    # Hash canonical weight representation (concatenating split Q,K,V so fused and split_qkv have IDENTICAL step-0 hash!)
    h = hashlib.sha256()
    with torch.no_grad():
        h.update(model.embed.weight.detach().float().cpu().numpy().tobytes())
        for l, blk in enumerate(model.layers):
            if blk.split_qkv:
                qkv = torch.cat([blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight], dim=0)
            else:
                qkv = blk.qkv_proj.weight
            for t in (blk.attn_norm.weight, qkv, blk.o_proj.weight, blk.ffn_norm.weight, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight):
                h.update(t.detach().float().cpu().numpy().tobytes())
        h.update(model.final_norm.weight.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def jl_sketch_weights(model: LlamaLM, n_proj: int = 4096):
    # Deterministic sparse Rademacher JL sketch of all shared weights (16 KB) for exact ||theta_A - theta_B|| / ||theta_A||
    parts = [model.embed.weight.detach().float().reshape(-1)]
    for blk in model.layers:
        if blk.split_qkv:
            qkv = torch.cat([blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight], dim=0)
        else:
            qkv = blk.qkv_proj.weight
        for t in (blk.attn_norm.weight, qkv, blk.o_proj.weight, blk.ffn_norm.weight, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight):
            parts.append(t.detach().float().reshape(-1))
    parts.append(model.final_norm.weight.detach().float().reshape(-1))
    flat = torch.cat(parts)
    norm = float(torch.linalg.vector_norm(flat).item())
    # CountSketch: deterministic bucket + sign per coordinate via simple integer hash on GPU
    idx = torch.arange(flat.numel(), device=flat.device, dtype=torch.int64)
    bucket = ((idx * 2654435761) ^ (idx >> 16)) & (n_proj - 1)
    sign = ((((idx * 2246822519) ^ (idx >> 13)) & 1).float() * 2.0 - 1.0)
    sketch = torch.zeros(n_proj, device=flat.device, dtype=torch.float32)
    sketch.scatter_add_(0, bucket, flat * sign)
    return norm, sketch.cpu().numpy().astype(np.float32)


def chunked_ce_loss(hidden, lm_weight, targets, chunk_tokens: int = 4096):
    # Exact fused/chunked cross-entropy avoiding [B*T, 128k] logit blowup
    B, T, D = hidden.shape
    h_flat = hidden.reshape(B * T, D)
    t_flat = targets.reshape(B * T)
    if HAS_LIGER:
        loss_fn = LigerFusedLinearCrossEntropyLoss()
        return loss_fn(lm_weight, h_flat, t_flat)
    total_loss = 0.0
    n = h_flat.shape[0]
    for i in range(0, n, chunk_tokens):
        j = min(i + chunk_tokens, n)
        logits = F.linear(h_flat[i:j], lm_weight).float()
        total_loss = total_loss + F.cross_entropy(logits, t_flat[i:j], reduction="sum")
    return total_loss / n


@torch.no_grad()
def eval_paloma_packed(model: LlamaLM, paloma_npz: dict, cos, sin, seq_len: int = 2048, batch_size: int = 16, max_chunks_per_sub: int = 0):
    model.eval()
    sub_losses = {}
    for sub, arr in paloma_npz.items():
        # arr shape: (N_chunks, seq_len+1) uint32
        n_c = arr.shape[0] if max_chunks_per_sub <= 0 else min(arr.shape[0], max_chunks_per_sub)
        tot_nll = 0.0
        tot_tok = 0
        win_nlls = []
        for i in range(0, n_c, batch_size):
            batch = torch.from_numpy(arr[i : min(i + batch_size, n_c)].astype(np.int64)).cuda(non_blocking=True)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(inp, cos, sin)
            # Chunked token losses
            B, T, D = h.shape
            hf = h.reshape(B * T, D)
            tf = tgt.reshape(B * T)
            nll_b = torch.empty(B * T, dtype=torch.float32, device="cuda")
            for k in range(0, B * T, 4096):
                j = min(k + 4096, B * T)
                lg = F.linear(hf[k:j], model.lm_head.weight).float()
                nll_b[k:j] = F.cross_entropy(lg, tf[k:j], reduction="none")
            nll_2d = nll_b.view(B, T)
            tot_nll += float(nll_2d.sum().item())
            tot_tok += B * T
            if max_chunks_per_sub <= 0:
                # 1024-token windows (2 per 2048-token chunk)
                for b in range(B):
                    win_nlls.append(round(float(nll_2d[b, :1024].sum().item()), 4))
                    win_nlls.append(round(float(nll_2d[b, 1024:].sum().item()), 4))
        sub_losses[sub] = {"loss": tot_nll / tot_tok, "n_tokens": tot_tok, "windows_1024_nll": win_nlls}
    model.train()
    p16 = float(np.mean([v["loss"] for v in sub_losses.values()]))
    p14 = float(np.mean([v["loss"] for k, v in sub_losses.items() if k not in ("ptb", "wikitext_103")]))
    return p16, p14, sub_losses


def prepare_pools(data_dir: Path, tok_name: str, seq_len: int, fwe_chunks: int, dclm_chunks: int, paloma_dir: Path, token: str):
    """Build local uint32 mmap pools once on CPU/disk: FineWeb-Edu, DCLM, and packed Paloma-16."""
    from datasets import load_dataset
    data_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(tok_name, token=token)
    eos_id = tok.eos_token_id
    bos_id = tok.bos_token_id
    chunk_len = seq_len + 1

    def build_pool(out_bin: Path, ds_name: str, ds_cfg: str, n_chunks: int):
        if out_bin.exists() and out_bin.stat().st_size == n_chunks * chunk_len * 4:
            print(f"Pool ready: {out_bin} ({n_chunks} chunks)", flush=True)
            return
        print(f"Building {out_bin} ({n_chunks} x {chunk_len} tokens from {ds_name})...", flush=True)
        t0 = time.time()
        ds = load_dataset(ds_name, ds_cfg, split="train", streaming=True, token=token)
        buf = []
        written = 0
        tmp_bin = out_bin.with_suffix(".bin.tmp")
        mm = np.memmap(tmp_bin, dtype=np.uint32, mode="w+", shape=(n_chunks, chunk_len))
        text_batch = []

        def flush_texts():
            nonlocal buf, written
            if not text_batch or written >= n_chunks:
                return
            enc = tok(text_batch, add_special_tokens=False)["input_ids"]
            text_batch.clear()
            for ids in enc:
                if not ids:
                    continue
                if bos_id is not None and bos_id != eos_id:
                    buf.append(bos_id)
                buf.extend(ids)
                if eos_id is not None:
                    buf.append(eos_id)
            n_avail = min(len(buf) // chunk_len, n_chunks - written)
            if n_avail > 0:
                arr = np.asarray(buf[: n_avail * chunk_len], dtype=np.uint32).reshape(n_avail, chunk_len)
                mm[written : written + n_avail] = arr
                buf = buf[n_avail * chunk_len :]
                old_w = written
                written += n_avail
                if (written // 25000) > (old_w // 25000):
                    print(f"  {out_bin.name}: {written}/{n_chunks} chunks ({time.time()-t0:.1f}s)", flush=True)

        for row in ds:
            txt = row.get("text", "")
            if txt:
                text_batch.append(txt)
                if len(text_batch) >= 2048:
                    flush_texts()
                    if written >= n_chunks:
                        break
        flush_texts()
        mm.flush()
        del mm
        assert written == n_chunks, f"Short pool {out_bin.name}: {written} < {n_chunks}"
        os.replace(tmp_bin, out_bin)
        print(f"DONE {out_bin.name}: {written} chunks in {time.time()-t0:.1f}s", flush=True)

    build_pool(data_dir / "fwe_pool.bin", "HuggingFaceFW/fineweb-edu", "sample-10BT", fwe_chunks)
    build_pool(data_dir / "dclm_pool.bin", "mlfoundations/dclm-baseline-1.0", None, dclm_chunks)

    # Also build packed Paloma-16 npz (all 16 subsets in seq_len+1 chunks)
    paloma_npz_path = data_dir / "paloma16_packed_2048.npz"
    if not paloma_npz_path.exists():
        from score_paloma_docs import PALOMA_SUBSETS, download_paloma_raw, load_subset_docs
        download_paloma_raw(paloma_dir, token)
        packed = {}
        for s in PALOMA_SUBSETS:
            docs = load_subset_docs(paloma_dir, s)
            buf = []
            for i in range(0, len(docs), 2048):
                for ids in tok(docs[i : i + 2048], add_special_tokens=False)["input_ids"]:
                    if not ids:
                        continue
                    if bos_id is not None and bos_id != eos_id:
                        buf.append(bos_id)
                    buf.extend(ids)
                    if eos_id is not None:
                        buf.append(eos_id)
            n_c = len(buf) // chunk_len
            packed[s] = np.array(buf[: n_c * chunk_len], dtype=np.uint32).reshape(n_c, chunk_len)
            print(f"  paloma {s:32s}: {n_c} chunks ({n_c*seq_len:,} tok)", flush=True)
        np.savez(paloma_npz_path, **packed)
        print(f"DONE {paloma_npz_path}", flush=True)


def run_single(args):
    t0 = time.time()
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=False)
    else:
        torch.backends.cudnn.benchmark = False

    # Model config presets
    if args.preset == "d512":
        d_model, n_layers, n_heads, ffn_dim = 512, 8, 8, 1536
        lr_max = 1.0e-3
    elif args.preset == "160m":
        d_model, n_layers, n_heads, ffn_dim = 768, 12, 12, 2048
        lr_max = 6.0e-4
    else:
        raise ValueError(args.preset)

    seq_len = args.seq_len
    chunk_len = seq_len + 1
    data_dir = Path(args.data_dir)
    fwe_mm = np.memmap(data_dir / "fwe_pool.bin", dtype=np.uint32, mode="r").reshape(-1, chunk_len)
    dclm_mm = np.memmap(data_dir / "dclm_pool.bin", dtype=np.uint32, mode="r").reshape(-1, chunk_len)
    paloma_npz = dict(np.load(data_dir / "paloma16_packed_2048.npz"))

    vocab_size = 128256
    model = LlamaLM(
        vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, ffn_dim=ffn_dim,
        split_qkv=args.split_qkv, qk_norm=args.qk_norm,
    )
    model.init_isolated(args.init_seed)
    step0_hash = canonical_weight_hash(model)
    model = model.cuda()

    # Use deterministic SDPA backend when deterministic=True (flash attention backward can fail strict det)
    # Note: PyTorch 2.6+ supports FlashAttention deterministic backward OR math/efficient; we test in pilot!
    cos, sin = build_rope_cache(seq_len, d_model // n_heads, device="cuda")

    # Separate decay vs no-decay parameter groups
    decay, no_decay = [], []
    seen = set()
    for n, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and "norm" not in n:
            decay.append(p)
        else:
            no_decay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr_max, betas=(0.9, args.beta2), eps=1e-8, fused=not args.deterministic,
    )

    # Pre-build deterministic sequence permutation from isolated data_seed
    gbatch = args.global_batch
    mbatch = args.micro_batch
    assert gbatch % mbatch == 0
    grad_accum = gbatch // mbatch
    total_steps = args.steps
    total_seqs_needed = total_steps * gbatch

    rng_fwe = np.random.default_rng(100000 + args.data_seed)
    fwe_perm = rng_fwe.permutation(len(fwe_mm))
    if total_seqs_needed > len(fwe_perm):
        # Wrap cleanly with distinct epoch permutation if pool smaller
        reps = [fwe_perm]
        ep = 1
        while sum(len(r) for r in reps) < total_seqs_needed:
            reps.append(np.random.default_rng(100000 + args.data_seed + ep * 10000).permutation(len(fwe_mm)))
            ep += 1
        fwe_order = np.concatenate(reps)[:total_seqs_needed]
    else:
        fwe_order = fwe_perm[:total_seqs_needed]

    dclm_slots = int(round(gbatch * args.dclm_frac))
    rng_dclm = np.random.default_rng(500000 + args.data_seed)
    dclm_perm = rng_dclm.permutation(len(dclm_mm))
    if total_seqs_needed > len(dclm_perm):
        dreps = [dclm_perm]
        ep = 1
        while sum(len(r) for r in dreps) < total_seqs_needed:
            dreps.append(np.random.default_rng(500000 + args.data_seed + ep * 10000).permutation(len(dclm_mm)))
            ep += 1
        dclm_order = np.concatenate(dreps)[:total_seqs_needed]
    else:
        dclm_order = dclm_perm[:total_seqs_needed]
    if args.mix_mode == "naive_uncoupled" and dclm_slots > 0:
        # Independent shuffled stream (same init_seed, completely independent data_seed stream!)
        rng_u = np.random.default_rng(900000 + args.data_seed)
        fwe_order = rng_u.permutation(len(fwe_mm))[:total_seqs_needed]
        d_perm_u = rng_u.permutation(len(dclm_mm))
        if total_seqs_needed > len(d_perm_u):
            d_perm_u = np.tile(d_perm_u, (total_seqs_needed // len(d_perm_u)) + 1)
        dclm_order = d_perm_u[:total_seqs_needed]

    batch_hash = hashlib.sha256()
    warmup_steps = max(20, int(0.05 * total_steps))
    eval_fracs = [0.10, 0.25, 0.50, 0.75, 0.90]
    eval_steps = {max(1, int(round(f * total_steps))) for f in eval_fracs}
    traj = []
    sketches = {}

    model.train()
    sdpa_backends = (
        [torch.nn.attention.SDPBackend.MATH]
        if args.force_math_sdpa
        else [torch.nn.attention.SDPBackend.FLASH_ATTENTION, torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION, torch.nn.attention.SDPBackend.MATH]
    )

    for step in range(1, total_steps + 1):
        # Cosine LR schedule with linear warmup to 10% min LR
        if step <= warmup_steps:
            lr = lr_max * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = lr_max * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        # Fixed-stride Slot-Replacement Coupling: zero stream phase-slip across ANY dclm_frac pair (e.g. 50/50 vs 45/55)!
        # Slots 0..keep-1 come from fwe_order[step_start..step_start+keep], slots keep..gbatch-1 from dclm_order[step_start+keep..step_end].
        s0 = (step - 1) * gbatch
        s1 = step * gbatch
        base_idx = fwe_order[s0:s1]
        if dclm_slots == 0:
            batch_np = fwe_mm[base_idx]
        else:
            keep = gbatch - dclm_slots
            d_idx = dclm_order[s0 + keep : s1]
            batch_np = np.concatenate([fwe_mm[base_idx[:keep]], dclm_mm[d_idx]], axis=0)

        if step <= 5 or step == total_steps:
            batch_hash.update(batch_np[:, :16].tobytes())

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for acc in range(grad_accum):
            mb = torch.from_numpy(batch_np[acc * mbatch : (acc + 1) * mbatch].astype(np.int64)).cuda(non_blocking=True)
            inp, tgt = mb[:, :-1], mb[:, 1:]
            with torch.nn.attention.sdpa_kernel(sdpa_backends), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(inp, cos, sin)
                loss = chunked_ce_loss(h, model.lm_head.weight, tgt) / grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == 1 or step == total_steps:
            elapsed = time.time() - t0
            tok_s = (step * gbatch * seq_len) / max(elapsed, 1e-6)
            print(f"[{args.run_name}] step {step}/{total_steps} loss={step_loss:.4f} lr={lr:.2e} tok/s={tok_s:,.0f} ({elapsed:.0f}s)", flush=True)

        if step in eval_steps and not args.skip_traj:
            # Fast 2M-token stratified Paloma-16 slice (64 chunks/subset max -> ~10 sec) + JL sketch
            p16_s, p14_s, subs_s = eval_paloma_packed(model, paloma_npz, cos, sin, seq_len=seq_len, batch_size=mbatch, max_chunks_per_sub=64)
            wnorm, wsketch = jl_sketch_weights(model)
            traj.append({
                "step": step,
                "frac": round(step / total_steps, 3),
                "lr": lr,
                "train_loss": step_loss,
                "paloma16_slice": p16_s,
                "paloma14_slice": p14_s,
                "weight_norm": wnorm,
                "subsets_slice": {k: round(v["loss"], 5) for k, v in subs_s.items()},
            })
            sketches[f"step_{step}"] = wsketch

    final_hash = canonical_weight_hash(model)
    wnorm_f, wsketch_f = jl_sketch_weights(model)
    sketches["final"] = wsketch_f

    # Full Paloma-16 final evaluation (unless smoke test skips it)
    if args.skip_final_eval:
        p16_f = p14_f = None
        subs_f = {}
    else:
        p16_f, p14_f, subs_f = eval_paloma_packed(model, paloma_npz, cos, sin, seq_len=seq_len, batch_size=mbatch, max_chunks_per_sub=0)

    elapsed = time.time() - t0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{args.run_name}_sketches.npz", **sketches)
    payload = {
        "run_name": args.run_name,
        "preset": args.preset,
        "init_seed": args.init_seed,
        "data_seed": args.data_seed,
        "deterministic": args.deterministic,
        "force_math_sdpa": args.force_math_sdpa,
        "split_qkv": args.split_qkv,
        "qk_norm": args.qk_norm,
        "beta2": args.beta2,
        "dclm_frac": args.dclm_frac,
        "mix_mode": args.mix_mode,
        "steps": total_steps,
        "global_batch": gbatch,
        "seq_len": seq_len,
        "total_tokens": total_steps * gbatch * seq_len,
        "elapsed_sec": round(elapsed, 1),
        "tok_per_sec": round((total_steps * gbatch * seq_len) / max(elapsed, 1e-6), 1),
        "step0_weight_hash": step0_hash,
        "final_weight_hash": final_hash,
        "batch_token_hash": batch_hash.hexdigest(),
        "final_weight_norm": wnorm_f,
        "paloma16_final": p16_f,
        "paloma14_final": p14_f,
        "trajectories": traj,
        "paloma16_subsets_final": subs_f,
    }
    out_json = out_dir / f"{args.run_name}.json.gz"
    with gzip.open(out_json, "wt") as f:
        json.dump(payload, f)
    print(
        f"COMPLETE {args.run_name}: P16={p16_f} P14={p14_f} step0={step0_hash[:12]} "
        f"final={final_hash[:12]} elapsed={elapsed:.1f}s ({payload['tok_per_sec']:,.0f} tok/s)",
        flush=True,
    )
    tok_hf = os.environ.get("HF_TOKEN") or Path.home().joinpath(".cache/huggingface/token").read_text().strip()
    if args.upload_repo:
        api = HfApi(token=tok_hf)
        api.upload_file(path_or_fileobj=str(out_json), path_in_repo=f"part7_pretrain/{out_json.name}", repo_id=args.upload_repo, repo_type="dataset")
        api.upload_file(path_or_fileobj=str(out_dir / f"{args.run_name}_sketches.npz"), path_in_repo=f"part7_pretrain/{args.run_name}_sketches.npz", repo_id=args.upload_repo, repo_type="dataset")
    if args.save_ckpt and args.ckpt_repo and not args.skip_final_eval:
        from safetensors.torch import save_file
        ckpt_dir = out_dir / "ckpts" / args.run_name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sd_bf16 = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
        sf_path = ckpt_dir / "model.safetensors"
        save_file(sd_bf16, str(sf_path))
        cfg_meta = {
            "model_type": "marin_seed_noise_llama",
            "preset": args.preset,
            "vocab_size": vocab_size,
            "hidden_size": d_model,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "intermediate_size": ffn_dim,
            "tie_word_embeddings": True,
            "rope_theta": 500000.0,
            "rms_norm_eps": 1e-6,
            "tokenizer": FALLBACK_TOK,
            "split_qkv": args.split_qkv,
            "qk_norm": args.qk_norm,
            "init_seed": args.init_seed,
            "data_seed": args.data_seed,
            "deterministic": args.deterministic,
            "beta2": args.beta2,
            "dclm_frac": args.dclm_frac,
            "mix_mode": args.mix_mode,
            "steps": total_steps,
            "total_tokens": total_steps * gbatch * seq_len,
            "step0_weight_hash": step0_hash,
            "final_weight_hash": final_hash,
            "batch_token_hash": batch_hash.hexdigest(),
            "paloma16_final": p16_f,
            "paloma14_final": p14_f,
        }
        cfg_path = ckpt_dir / "config.json"
        cfg_path.write_text(json.dumps(cfg_meta, indent=2))
        api = HfApi(token=tok_hf)
        api.upload_file(path_or_fileobj=str(cfg_path), path_in_repo=f"{args.run_name}/config.json", repo_id=args.ckpt_repo, repo_type="model")
        api.upload_file(path_or_fileobj=str(sf_path), path_in_repo=f"{args.run_name}/model.safetensors", repo_id=args.ckpt_repo, repo_type="model")
        sf_path.unlink(missing_ok=True)
        print(f"UPLOADED CKPT {args.run_name} -> hf://{args.ckpt_repo}/{args.run_name}/model.safetensors", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--data-dir", default="/workspace/part7_data")
    p_prep.add_argument("--paloma-dir", default="/workspace/paloma_raw")
    p_prep.add_argument("--tok-name", default=FALLBACK_TOK)
    p_prep.add_argument("--seq-len", type=int, default=2048)
    p_prep.add_argument("--fwe-chunks", type=int, default=260000)  # 532M tokens
    p_prep.add_argument("--dclm-chunks", type=int, default=100000)  # 205M tokens

    p_run = sub.add_parser("train")
    p_run.add_argument("--run-name", required=True)
    p_run.add_argument("--preset", choices=["d512", "160m"], default="d512")
    p_run.add_argument("--data-dir", default="/workspace/part7_data")
    p_run.add_argument("--out-dir", default="/workspace/part7_out")
    p_run.add_argument("--init-seed", type=int, required=True)
    p_run.add_argument("--data-seed", type=int, required=True)
    p_run.add_argument("--steps", type=int, default=1526)  # 1526 * 262144 = 400M tokens
    p_run.add_argument("--global-batch", type=int, default=128)
    p_run.add_argument("--micro-batch", type=int, default=16)
    p_run.add_argument("--seq-len", type=int, default=2048)
    p_run.add_argument("--deterministic", action="store_true")
    p_run.add_argument("--force-math-sdpa", action="store_true")
    p_run.add_argument("--split-qkv", action="store_true")
    p_run.add_argument("--qk-norm", action="store_true")
    p_run.add_argument("--beta2", type=float, default=0.95)
    p_run.add_argument("--dclm-frac", type=float, default=0.0)
    p_run.add_argument("--mix-mode", choices=["slot_coupled", "naive_uncoupled"], default="slot_coupled")
    p_run.add_argument("--skip-traj", action="store_true")
    p_run.add_argument("--skip-final-eval", action="store_true")
    p_run.add_argument("--save-ckpt", action="store_true", default=True)
    p_run.add_argument("--no-save-ckpt", dest="save_ckpt", action="store_false")
    p_run.add_argument("--ckpt-repo", default="dbuddha/marin-seed-noise-part7-ckpts")
    p_run.add_argument("--upload-repo", default="dbuddha/marin-seed-noise-evals")

    args = ap.parse_args()
    if args.cmd == "prepare":
        token = os.environ.get("HF_TOKEN") or Path.home().joinpath(".cache/huggingface/token").read_text().strip()
        prepare_pools(Path(args.data_dir), args.tok_name, args.seq_len, args.fwe_chunks, args.dclm_chunks, Path(args.paloma_dir), token)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
