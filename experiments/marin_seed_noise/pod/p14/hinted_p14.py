import gzip
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

SWARMS = {"160m": ("Calvin-Xu/mariner-swarm-llama-160m-1p2b", "718721b6f896c8e32e4e3aaaf93445e7471f4d0b"),
          "200m": ("Calvin-Xu/mariner-swarm-llama-200m-6b", "e211cb4b1d477c277c885f44e70a1bc83d5f395a")}
SWARM = SWARMS[os.environ["P14_SIZE"]]
TEACHER = ("allenai/Llama-3.1-Tulu-3-8B", "666943798adbde0b1aff34626007e26986a3c107")
RAW = "https://raw.githubusercontent.com/tatsu-lab/hinted-scaling-laws/c0490e5/data/benchmarks/"
LEVELS = [0.7]
K, NPROB, MAXNEW, TOPK, TEMP = 16, int(os.environ.get("P10_BATCH_PROBLEMS", "16")), 512, 16, 0.4
OUT = Path("/workspace/serve")
DONE = re.compile(r"####\s*-?[$0-9.,]+[^$0-9.,]|Question:")
STRICT = re.compile(r"####\s*(-?[$0-9.,]+)")

mix_order = np.random.default_rng(221).permutation(np.arange(2, 240))[:20]
MIXES = [f"run_{i:05d}" for i in mix_order]
REPS = [f"proportional_repeat_{i:02d}" for i in range(10)]
RUNS = [x for i in range(10) for x in (REPS[i], MIXES[2 * i], MIXES[2 * i + 1])]
if os.environ.get("P14_RUNS"):
    RUNS = os.environ["P14_RUNS"].split(",")


def correct(text, gold):
    m = STRICT.search(text.split("Question:")[0])
    if m is None:
        return 0
    x = m.group(1).replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        return int(float(x) == float(gold.replace(",", "").replace("$", "")))
    except ValueError:
        return 0


def mix(a, b, h):
    av, ai = a.topk(TOPK, -1)
    bv, bi = b.topk(TOPK, -1)
    same = bi[:, :, None] == ai[:, None, :]
    a_of_b = torch.where(same.any(-1), (same * av[:, None, :]).sum(-1), av[:, -1:])
    b_of_a = torch.where(same.any(1), (same * bv[:, :, None]).sum(1), bv[:, -1:])
    cand = torch.cat([ai, bi], 1)
    score = torch.cat([av + h * b_of_a, (a_of_b + h * bv).masked_fill(same.any(-1), -torch.inf)], 1)
    return cand, score


def trim(x):
    x = x[:, :128002].clone()
    x[:, 128000] = -torch.inf
    return x


def selftest():
    torch.manual_seed(0)
    a, b = torch.randn(64, 60) * 3, torch.randn(64, 60) * 3
    cand, score = mix(a, b, 1.3)
    for r in range(64):
        x = {int(i): float(v) for v, i in zip(*a[r].topk(TOPK))}
        y = {int(i): float(v) for v, i in zip(*b[r].topk(TOPK))}
        want = {t: x.get(t, min(x.values())) + 1.3 * y.get(t, min(y.values())) for t in set(x) | set(y)}
        got = {int(t): float(s) for t, s in zip(cand[r], score[r]) if torch.isfinite(s)}
        assert got.keys() == want.keys() and all(abs(got[t] - want[t]) < 1e-4 for t in want), r
    print("SELFTEST_OK", flush=True)


def load(path, **kw):
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa", **kw).cuda().eval()


def prefill(model, tok, prompts):
    tok.padding_side = "left"
    x = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=not prompts[0].startswith("<|begin_of_text|>")).to("cuda")
    mask = x.attention_mask
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=x.input_ids, attention_mask=mask, position_ids=pos, use_cache=True)
    cache = out.past_key_values
    cache.batch_repeat_interleave(K)
    logits = out.logits[:, -1].float().repeat_interleave(K, 0)
    return logits, cache, mask.repeat_interleave(K, 0), (pos[:, -1] + 1).repeat_interleave(K)


@torch.inference_mode()
def padding_check(model, tok, prompts):
    batched = prefill(model, tok, prompts)[0][::K]
    for p, x in zip(prompts, batched):
        y = model(**tok(p, return_tensors="pt").to("cuda")).logits[0, -1].float()
        r = float(torch.corrcoef(torch.stack([x, y]))[0, 1])
        assert r > 0.999, ("padding check", r)
    print("PADDING_OK", flush=True)


@torch.inference_mode()
def generate(student, teacher, stok, ttok, sprompts, tprompts, h, seed):
    gen = torch.Generator("cuda").manual_seed(seed)
    s = prefill(student, stok, sprompts)
    t = prefill(teacher, ttok, tprompts)
    n = len(sprompts) * K
    out = [[] for _ in range(n)]
    ids = torch.arange(n, device="cuda")
    state = [list(s), list(t)]
    for step in range(MAXNEW):
        cand, score = mix(trim(state[0][0]), trim(state[1][0]), h)
        pick = torch.multinomial(torch.softmax(score / TEMP, -1), 1, generator=gen)
        tok = cand.gather(1, pick)[:, 0]
        done = (tok == 128001)
        for i, x, d in zip(ids.tolist(), tok.tolist(), done.tolist()):
            if not d:
                out[i].append(x)
        if step % 8 == 7:
            texts = stok.batch_decode([out[i] for i in ids.tolist()])
            done |= torch.tensor([DONE.search(x) is not None for x in texts], device="cuda")
        keep = (~done).nonzero()[:, 0]
        if len(keep) == 0 or step == MAXNEW - 1:
            break
        if len(keep) < len(ids):
            ids, tok = ids[keep], tok[keep]
            for st in state:
                st[1].batch_select_indices(keep)
                st[2], st[3] = st[2][keep], st[3][keep]
        for model, st in zip((student, teacher), state):
            st[2] = torch.cat([st[2], torch.ones_like(st[2][:, :1])], 1)
            r = model(input_ids=tok[:, None], attention_mask=st[2], position_ids=st[3][:, None], past_key_values=st[1], use_cache=True)
            st[0], st[1], st[3] = r.logits[:, -1].float(), r.past_key_values, st[3] + 1
    return stok.batch_decode(out), [len(x) for x in out]


def cell(student, stok, teacher, ttok, probs, h, name, k_problems=256):
    t0 = time.time()
    hits, texts, lens = [], [], []
    for i in range(0, k_problems, NPROB):
        batch = probs[i:i + NPROB]
        x, n = generate(student, teacher, stok, ttok, [p["s"] for p in batch], [p["t"] for p in batch], h, 1000 * int(h * 100) + i)
        for j, p in enumerate(batch):
            hits.append(sum(correct(y, p["answer"]) for y in x[j * K:(j + 1) * K]))
        texts += x
        lens += n
        torch.cuda.empty_cache()
    r = {"run": name, "h": h, "k": K, "hits": hits, "acc": sum(hits) / (K * len(hits)), "mean_len": float(np.mean(lens)),
         "capped": float(np.mean([n >= MAXNEW - 1 for n in lens])), "sec": time.time() - t0}
    print("CELL", name, h, round(r["acc"], 4), "len", round(r["mean_len"]), "capped", round(r["capped"], 3), "sec", round(r["sec"]), flush=True)
    return r, texts


def main():
    selftest()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in urllib.request.urlopen(RAW + "gsm8k_delphi.jsonl").read().decode().splitlines() if x.strip()]
    hints = {}
    for x in urllib.request.urlopen(RAW + "gsm8k_solution_hints.jsonl").read().decode().splitlines():
        x = json.loads(x)
        assert x["problem_id"] not in hints
        hints[x["problem_id"]] = x["full_hint"]
    assert len(rows) == 256 and all(r["problem_id"] in hints for r in rows)
    ttok = AutoTokenizer.from_pretrained(TEACHER[0], revision=TEACHER[1])
    probs = []
    for r in rows:
        chat = [{"role": "user", "content": f"{r['question']}\n\nEnd your answer with: #### <number>"},
                {"role": "assistant", "content": f"Answer: {hints[r['problem_id']]}\n#### {r['metadata']['answer_line']}"},
                {"role": "user", "content": "Great. Can you solve it another way?"}]
        t = "<|begin_of_text|>" + ttok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True).removeprefix("<|begin_of_text|>") + "Answer:"
        probs.append({"s": f"{r['metadata']['exemplar_prefix']}Question: {r['question']}\nAnswer:", "t": t, "answer": str(r["answer"])})
    print("TEACHER_PROMPT", repr(probs[0]["t"]), flush=True)
    if ttok.pad_token is None:
        ttok.pad_token = ttok.eos_token
    teacher = load(TEACHER[0], revision=TEACHER[1])

    def student_of(path, tok_path=None, **kw):
        tok = AutoTokenizer.from_pretrained(tok_path or path)
        tok.pad_token = tok.eos_token
        print("BOS", tok("a").input_ids[:2], flush=True)
        return load(path, **kw), tok

    def save(r, texts):
        stem = f"{r['run']}__h{r['h']}"
        with gzip.open(OUT / f"{stem}.txt.gz", "wt") as f:
            json.dump(texts, f)
        (OUT / f"{stem}.json").write_text(json.dumps(r))

    def missing(run, h):
        return not (OUT / f"{run}__h{h}.json").exists()

    for run in RUNS[::-1] if os.environ.get("P10_REVERSE") else RUNS:
        levels = [h for h in LEVELS if missing(run, h)]
        if not levels:
            continue
        for k in range(8):
            try:
                d = snapshot_download(SWARM[0], revision=SWARM[1], allow_patterns=[f"{run}/*"], local_dir="/workspace/models/swarm")
                if os.path.exists(f"{d}/{run}/config.json"):
                    break
            except Exception as e:
                print("RETRY", run, k, type(e).__name__, flush=True)
            time.sleep(60 * (k + 1))
        m, tok = student_of(f"{d}/{run}")
        assert max(len(tok(p["s"]).input_ids) for p in probs) + MAXNEW <= m.config.max_position_embeddings
        padding_check(m, tok, [probs[0]["s"], probs[1]["s"]])
        for h in levels:
            if missing(run, h):
                save(*cell(m, tok, teacher, ttok, probs, h, run))
        del m
        torch.cuda.empty_cache()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
