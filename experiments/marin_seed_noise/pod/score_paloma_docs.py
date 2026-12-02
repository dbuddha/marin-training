#!/usr/bin/env python3
"""Part 6A: Per-document & per-1024-window Paloma-16 scorer on raw allenai/paloma.

Downloads all 16 Marin Paloma val subsets from gated-auto allenai/paloma (101.4 MB),
tokenizes with each checkpoint's own tokenizer, matches Levanter's fixed-chunk packing
(with cross-document attention reset), and logs:
  - Per-subset token-weighted cross-entropy (nats/token) and BPB
  - Per-document (doc_id, n_tokens, n_bytes, sum_nll)
  - Per-1024-token non-overlapping window (win_id, n_tokens, n_bytes, sum_nll)
  - Token-class split: formatting/markup artifacts vs natural text (tests PTB/WT103 mechanism)
"""
import argparse
import gzip
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download, list_repo_files
from transformers import AutoModelForCausalLM, AutoTokenizer

PALOMA_SUBSETS = [
    "4chan_meta_sep",
    "c4_100_domains",
    "c4_en",
    "dolma-v1_5",
    "dolma_100_programing_languages",
    "dolma_100_subreddits",
    "falcon-refinedweb",
    "gab",
    "m2d2_s2orc_unsplit",
    "m2d2_wikipedia_unsplit",
    "manosphere_meta_sep",
    "mc4",
    "ptb",
    "redpajama",
    "twitterAAE_HELM_fixed",
    "wikitext_103",
]

ARTIFACT_RE = re.compile(r"(<unk>|@-@|@,@|@\.@|\bN\b|^[\s\W_]+$)")


def download_paloma_raw(cache_dir: Path, token: str):
    import tarfile
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / ".done"
    if marker.exists():
        return
    # Try direct raw allenai/paloma first; if gated 403, byte-losslessly detokenize mlfoundations/paloma_validation
    try:
        files = list_repo_files("allenai/paloma", repo_type="dataset", token=token)
        wanted = [f for f in files if any(f.startswith(f"{s}/val/") and f.endswith(".jsonl.gz") for s in PALOMA_SUBSETS)]
        print(f"Downloading {len(wanted)} allenai/paloma val shards...", flush=True)
        for f in wanted:
            local = cache_dir / f
            if not local.exists():
                hf_hub_download(repo_id="allenai/paloma", repo_type="dataset", filename=f, local_dir=str(cache_dir), token=token)
        marker.write_text(f"ok allenai/paloma {len(wanted)}\n")
        return
    except Exception as e:
        print(f"allenai/paloma unavailable ({type(e).__name__}); using byte-lossless NeoX detok from mlfoundations/paloma_validation...", flush=True)

    neox = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
    files = list_repo_files("mlfoundations/paloma_validation", repo_type="dataset", token=token)
    for sub in PALOMA_SUBSETS:
        tars = sorted(f for f in files if f.startswith(f"coarse_domains/{sub}/val/") and f.endswith(".tar"))
        docs = []
        cur = []
        for tf_name in tars:
            p = hf_hub_download("mlfoundations/paloma_validation", repo_type="dataset", filename=tf_name, token=token)
            with tarfile.open(p, "r") as tf:
                # Preserve exact tar archive order (DO NOT sort random MD5 filenames, which scrambles multi-chunk docs!)
                for m in tf.getmembers():
                    if not m.name.endswith(".json.gz"):
                        continue
                    arr = json.loads(gzip.decompress(tf.extractfile(m).read()))
                    for tid in arr:
                        if tid == 50256:
                            continue  # trailing open_lm padding
                        if tid == 0:
                            if cur:
                                docs.append(neox.decode(cur, clean_up_tokenization_spaces=False))
                                cur = []
                        else:
                            cur.append(tid)
        if cur:
            docs.append(neox.decode(cur, clean_up_tokenization_spaces=False))
        sub_dir = cache_dir / sub / "val"
        sub_dir.mkdir(parents=True, exist_ok=True)
        with gzip.open(sub_dir / "val-00000.jsonl.gz", "wt", encoding="utf-8") as gz:
            for d in docs:
                gz.write(json.dumps({"text": d}) + "\n")
        print(f"  detok {sub:32s}: tars={len(tars)} docs={len(docs)}", flush=True)
    marker.write_text("ok mlfoundations/paloma_validation neox-detok\n")


def load_subset_docs(cache_dir: Path, subset: str):
    docs = []
    for p in sorted((cache_dir / subset / "val").glob("*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                txt = obj.get("text", "")
                if txt:
                    docs.append(txt)
    return docs


def classify_vocab_artifacts(tok):
    # Precompute boolean mask over vocab IDs for formatting/markup artifact tokens
    vsize = max(tok.vocab_size, len(tok))
    mask = np.zeros(vsize + 1024, dtype=np.bool_)
    for tid in range(vsize):
        try:
            s = tok.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        if "<unk>" in s or "@-@" in s or "@,@" in s or "@.@" in s or s.strip() in ("N", "<unk>", "=", "==", "===", "@"):
            mask[tid] = True
        elif ARTIFACT_RE.match(s):
            mask[tid] = True
    return mask


@torch.no_grad()
def score_subset(model, tok, artifact_mask, docs, seq_len: int, batch_size: int, device: str, reset_doc_attn: bool = True):
    eos_id = tok.eos_token_id
    bos_id = tok.bos_token_id
    # Tokenize each document with BOS (if model uses BOS like Llama-3) or EOS separator
    # Match Levanter: concatenate documents with EOS between documents (and BOS if tokenizer adds it)
    add_bos = False  # Verified against Delphi W&B: bos=False matches ptb (+0.00046) and wikitext_103 (-0.0088)
    all_ids = []
    all_doc_ids = []
    doc_bytes = []
    # Fast batched Rust tokenization
    for i in range(0, len(docs), 2048):
        chunk_docs = docs[i : i + 2048]
        encs = tok(chunk_docs, add_special_tokens=False)["input_ids"]
        for offset, (txt, ids) in enumerate(zip(chunk_docs, encs)):
            d_idx = i + offset
            if not ids:
                doc_bytes.append(0)
                continue
            if add_bos:
                ids = [bos_id] + ids
            if eos_id is not None:
                ids = ids + [eos_id]
            all_ids.extend(ids)
            all_doc_ids.extend([d_idx] * len(ids))
            doc_bytes.append(len(txt.encode("utf-8")))

    # Pack into fixed seq_len chunks (dropping trailing partial chunk < 2 tokens, or keeping as last chunk)
    n_tot = len(all_ids)
    chunks_in = []
    chunks_doc = []
    for start in range(0, n_tot, seq_len):
        end = min(start + seq_len, n_tot)
        if end - start < 2:
            continue
        chunks_in.append(all_ids[start:end])
        chunks_doc.append(all_doc_ids[start:end])

    # Accumulate per-document, per-1024-window, and per-token-class NLL
    n_docs = len(docs)
    doc_nll = np.zeros(n_docs, dtype=np.float64)
    doc_tok = np.zeros(n_docs, dtype=np.int64)
    win_nll = []
    win_tok = []
    cur_win_nll = 0.0
    cur_win_tok = 0
    art_nll = 0.0
    art_tok = 0
    nat_nll = 0.0
    nat_tok = 0

    # Process full-length chunks in batches, tail chunk alone if shorter
    full_chunks = [(c, d) for c, d in zip(chunks_in, chunks_doc) if len(c) == seq_len]
    tail_chunks = [(c, d) for c, d in zip(chunks_in, chunks_doc) if len(c) < seq_len]

    def run_batch(batch_pairs):
        nonlocal cur_win_nll, cur_win_tok, art_nll, art_tok, nat_nll, nat_tok
        inp = torch.tensor([c for c, _ in batch_pairs], dtype=torch.long, device=device)
        B, T = inp.shape
        if reset_doc_attn:
            # Build block-diagonal causal attention mask per document (matches Levanter block_cross_document_attention=True)
            doc_t = torch.tensor([d for _, d in batch_pairs], dtype=torch.long, device=device)
            # For Flash/SDPA 4D mask when B is small, or pass 2D positions? Standard 4D additive mask works on BF16 SDPA
            same_doc = doc_t.unsqueeze(2) == doc_t.unsqueeze(1)  # (B, T, T)
            causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=device)).unsqueeze(0)
            allowed = same_doc & causal
            attn_mask = torch.zeros((B, 1, T, T), dtype=torch.bfloat16, device=device)
            attn_mask.masked_fill_(~allowed.unsqueeze(1), torch.finfo(torch.bfloat16).min)
            # Position IDs reset per document
            pos_ids = torch.zeros((B, T), dtype=torch.long, device=device)
            for b in range(B):
                ds = batch_pairs[b][1]
                p = 0
                prev = ds[0]
                for t_i, dv in enumerate(ds):
                    if dv != prev:
                        p = 0
                        prev = dv
                    pos_ids[b, t_i] = p
                    p += 1
            out = model(input_ids=inp, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False)
        else:
            out = model(input_ids=inp, use_cache=False)

        logits = out.logits[:, :-1, :].float()
        targets = inp[:, 1:]
        loss_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").reshape(B, T - 1)
        loss_np = loss_tok.cpu().numpy().astype(np.float64)
        tgt_np = targets.cpu().numpy()
        ds_arr = np.asarray([d for _, d in batch_pairs], dtype=np.int64)
        valid_mask = np.ones((B, T - 1), dtype=np.bool_)
        if reset_doc_attn:
            valid_mask = ds_arr[:, 1:] == ds_arr[:, :-1]
        d_flat = ds_arr[:, 1:][valid_mask]
        l_flat = loss_np[valid_mask]
        t_flat = tgt_np[valid_mask]

        np.add.at(doc_nll, d_flat, l_flat)
        np.add.at(doc_tok, d_flat, 1)

        is_art = (t_flat < len(artifact_mask)) & artifact_mask[np.minimum(t_flat, len(artifact_mask) - 1)]
        art_nll += float(l_flat[is_art].sum())
        art_tok += int(is_art.sum())
        nat_nll += float(l_flat[~is_art].sum())
        nat_tok += int((~is_art).sum())

        # Vectorized 1024-token windowing
        idx_pos = 0
        n_f = len(l_flat)
        while idx_pos < n_f:
            need = 1024 - cur_win_tok
            take = min(need, n_f - idx_pos)
            cur_win_nll += float(l_flat[idx_pos : idx_pos + take].sum())
            cur_win_tok += take
            idx_pos += take
            if cur_win_tok == 1024:
                win_nll.append(cur_win_nll)
                win_tok.append(1024)
                cur_win_nll = 0.0
                cur_win_tok = 0

    for i in range(0, len(full_chunks), batch_size):
        run_batch(full_chunks[i : i + batch_size])
    for pair in tail_chunks:
        run_batch([pair])
    if cur_win_tok >= 256:
        win_nll.append(cur_win_nll)
        win_tok.append(cur_win_tok)

    tot_nll = float(doc_nll.sum())
    tot_tok = int(doc_tok.sum())
    tot_bytes = int(sum(doc_bytes))
    valid_docs = [i for i in range(n_docs) if doc_tok[i] > 0]
    return {
        "loss": tot_nll / tot_tok if tot_tok else None,
        "bpb": tot_nll / (tot_bytes * math.log(2.0)) if tot_bytes else None,
        "total_tokens": tot_tok,
        "total_bytes": tot_bytes,
        "n_docs": len(valid_docs),
        "n_windows_1024": len(win_nll),
        "artifact_loss": art_nll / art_tok if art_tok else None,
        "artifact_tokens": art_tok,
        "natural_loss": nat_nll / nat_tok if nat_tok else None,
        "natural_tokens": nat_tok,
        "docs": [[int(i), int(doc_tok[i]), int(doc_bytes[i]), round(float(doc_nll[i]), 5)] for i in valid_docs],
        "windows_1024": [[int(w_t), round(float(w_l), 5)] for w_t, w_l in zip(win_tok, win_nll)],
    }


def score_checkpoint(repo_id: str, revision: str, out_path: Path, cache_dir: Path, token: str, batch_size: int, reset_doc_attn: bool = True, subsets=None, subfolder: str = ""):
    t0 = time.time()
    print(f"Loading {repo_id}@{revision} subfolder={subfolder or '-'}...", flush=True)
    kw = {"subfolder": subfolder} if subfolder else {}
    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision, token=token, **kw)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, revision=revision, dtype=torch.bfloat16, device_map="cuda", token=token,
        attn_implementation="sdpa", **kw,
    )
    model.eval()
    max_pos = getattr(model.config, "max_position_embeddings", 2048)
    seq_len = min(4096, int(max_pos))
    artifact_mask = classify_vocab_artifacts(tok)

    sub_list = subsets or PALOMA_SUBSETS
    sub_res = {}
    for s in sub_list:
        docs = load_subset_docs(cache_dir, s)
        bs = max(1, batch_size // (2 if seq_len >= 4096 else 1))
        sub_res[s] = score_subset(model, tok, artifact_mask, docs, seq_len=seq_len, batch_size=bs, device="cuda", reset_doc_attn=reset_doc_attn)
        print(
            f"  {s:32s} loss={sub_res[s]['loss']:.5f} bpb={sub_res[s]['bpb']:.5f} "
            f"docs={sub_res[s]['n_docs']} wins={sub_res[s]['n_windows_1024']} "
            f"art={sub_res[s]['artifact_loss'] or 0:.4f}({sub_res[s]['artifact_tokens']})",
            flush=True,
        )
    macro16 = float(np.mean([sub_res[s]["loss"] for s in sub_list]))
    macro14 = float(np.mean([sub_res[s]["loss"] for s in sub_list if s not in ("ptb", "wikitext_103")]))
    payload = {
        "repo_id": repo_id,
        "revision": revision,
        "seq_len": seq_len,
        "reset_doc_attn": reset_doc_attn,
        "elapsed_sec": round(time.time() - t0, 1),
        "paloma_16_macro_loss": macro16,
        "paloma_14_macro_loss": macro14,
        "subsets": sub_res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt") as f:
        json.dump(payload, f)
    print(f"DONE {repo_id} ({payload['elapsed_sec']}s): P16={macro16:.5f}, P14={macro14:.5f} -> {out_path}", flush=True)
    del model
    torch.cuda.empty_cache()
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "calvin", "delphi"], required=True)
    ap.add_argument("--cache-dir", default="/workspace/paloma_raw")
    ap.add_argument("--out-dir", default="/workspace/part6a_paloma16")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--upload-repo", default="dbuddha/marin-seed-noise-evals")
    ap.add_argument("--no-reset-doc-attn", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or Path.home().joinpath(".cache/huggingface/token").read_text().strip()
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    download_paloma_raw(cache_dir, token)

    shard_idx, shard_tot = [int(x) for x in args.shard.split("/")]
    api = HfApi(token=token) if args.upload_repo else None

    if args.mode == "pilot":
        jobs = [
            ("delphi-3e18-default", "marin-community/delphi-3e18-447Mparams-1.2Btokens", "main", ""),
            ("delphi-1e22-default", "marin-community/delphi-1e22-9.7Bparams-160Btokens", "main", ""),
            ("delphi-1e22-seed42", "marin-community/delphi-1e22-9.7Bparams-160Btokens-seed42", "main", ""),
            ("delphi-1e22-seed62746", "marin-community/delphi-1e22-9.7Bparams-160Btokens-seed62746", "main", ""),
        ]
    elif args.mode == "calvin":
        jobs = []
        for sw, repo in [
            ("llama_160m_1p2b", "Calvin-Xu/mariner-swarm-llama-160m-1p2b"),
            ("llama_200m_6b", "Calvin-Xu/mariner-swarm-llama-200m-6b"),
            ("qwen3_360m_1p6b", "Calvin-Xu/mariner-swarm-qwen3-360m-1p6b"),
        ]:
            for i in range(10):
                sub = f"proportional_repeat_{i:02d}"
                jobs.append((f"calvin-{sw}-rep{i:02d}", repo, "main", sub))
    else:
        # Clean Delphi rungs: 3e18, 5e19, 6e20, 1e21, 1e22 (all 3 seeds = 15 ckpts, exact manifest_pins.json names)
        jobs = [
            ("delphi-3e18-default", "marin-community/delphi-3e18-447Mparams-1.2Btokens", "main", ""),
            ("delphi-3e18-seed42", "rohithck/delphi-3e18-447Mparams-1.2Btokens-seed42", "main", ""),
            ("delphi-3e18-seed62746", "rohithck/delphi-3e18-447Mparams-1.2Btokens-seed62746", "main", ""),
            ("delphi-5e19-default", "rohithck/delphi-5e19-1.2Bparams-7.4Btokens", "main", ""),
            ("delphi-5e19-seed42", "rohithck/delphi-5e19-1.2Bparams-7.4Btokens-seed42", "main", ""),
            ("delphi-5e19-seed62746", "rohithck/delphi-5e19-1.2Bparams-7.4Btokens-seed62746", "main", ""),
            ("delphi-6e20-default", "rohithck/delphi-6e20-2.9Bparams-29.9Btokens", "main", ""),
            ("delphi-6e20-seed42", "rohithck/delphi-6e20-2.9Bparams-29.9Btokens-seed42", "main", ""),
            ("delphi-6e20-seed62746", "rohithck/delphi-6e20-2.9Bparams-29.9Btokens-seed62746", "main", ""),
            ("delphi-1e21-default", "marin-community/delphi-1e21-3.4Bparams-46.3Btokens", "main", ""),
            ("delphi-1e21-seed42", "marin-community/delphi-1e21-3.4Bparams-46.3Btokens-seed42", "main", ""),
            ("delphi-1e21-seed62746", "marin-community/delphi-1e21-3.4Bparams-46.3Btokens-seed62746", "main", ""),
            ("delphi-1e22-default", "marin-community/delphi-1e22-9.7Bparams-160Btokens", "main", ""),
            ("delphi-1e22-seed42", "marin-community/delphi-1e22-9.7Bparams-160Btokens-seed42", "main", ""),
            ("delphi-1e22-seed62746", "marin-community/delphi-1e22-9.7Bparams-160Btokens-seed62746", "main", ""),
        ]

    my_jobs = [j for idx, j in enumerate(jobs) if idx % shard_tot == shard_idx]
    for name, repo, rev, sub in my_jobs:
        out_path = out_dir / f"{name}.json.gz"
        if out_path.exists():
            print(f"SKIP existing {out_path}", flush=True)
            continue
        score_checkpoint(repo, rev, out_path, cache_dir, token, batch_size=args.batch_size, reset_doc_attn=not args.no_reset_doc_attn, subfolder=sub)
        if api:
            api.upload_file(
                path_or_fileobj=str(out_path),
                path_in_repo=f"part6a_paloma16/{out_path.name}",
                repo_id=args.upload_repo,
                repo_type="dataset",
            )


if __name__ == "__main__":
    main()
