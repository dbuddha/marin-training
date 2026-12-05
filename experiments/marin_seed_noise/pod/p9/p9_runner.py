import gzip
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

WORK = "dbuddha/marin-p9-work"
OLMO = "/opt/olmo-eval"
OUT = Path("/workspace/p9out")
LOGS = Path("/workspace/p9logs")
PINS = {
    "llama_160m_1p2b": ("Calvin-Xu/mariner-swarm-llama-160m-1p2b", "718721b6f896c8e32e4e3aaaf93445e7471f4d0b"),
    "llama_200m_6b": ("Calvin-Xu/mariner-swarm-llama-200m-6b", "e211cb4b1d477c277c885f44e70a1bc83d5f395a"),
    "qwen3_360m_1p6b": ("Calvin-Xu/mariner-swarm-qwen3-360m-1p6b", "978e52e5046d548d9905dec7c7030c68b594254d"),
}
RC = [
    "arc:rc:olmo3base", "mmlu:rc:olmo3base", "csqa:rc:olmo3base", "hellaswag:rc:olmo3base",
    "winogrande:rc:olmo3base", "socialiqa:rc:olmo3base", "piqa:rc:olmo3base", "coqa:rc:olmo3base",
    "drop:rc:olmo3base", "jeopardy:rc:olmo3base", "naturalqs:rc:olmo3base", "squad:rc:olmo3base",
    "sciq:rc:olmo3base", "medmcqa:rc:olmo3base", "basic_skills:rc:olmo3base", "lambada",
]
BPB = ["arc_easy:bpb:olmo3base", "hellaswag:bpb:olmo3base", "sciq:bpb:olmo3base"]
BPB51 = [
    "minerva_math:bpb:olmo3base", "olmobase:easy:code:bpb", "arc:bpb:olmo3base", "mmlu:bpb", "csqa:bpb:olmo3base",
    "hellaswag:bpb:olmo3base", "winogrande:bpb:olmo3base", "socialiqa:bpb:olmo3base", "piqa:bpb:olmo3base",
    "coqa:bpb:olmo3base", "drop:bpb:olmo3base", "jeopardy:bpb:olmo3base", "naturalqs:bpb:olmo3base",
    "squad:bpb:olmo3base", "sciq:bpb:olmo3base", "basic_skills:bpb:olmo3base", "lambada:bpb:olmo3base",
    "medmcqa:bpb:olmo3base",
]
P7 = ("dbuddha/marin-seed-noise-part7-ckpts", "e4a2a411a016f412b7341d79910b708d43ebd1f1")
DELPHI = json.loads((Path(__file__).parent / "manifest_pins.json").read_text())
T0 = time.time()
DEADLINE = T0 + float(os.environ.get("P9_DEADLINE_SEC", "3000"))
NWORK = int(os.environ.get("P9_WORKERS", "3"))
GPUS = int(os.environ.get("P9_GPUS", "1"))
MEM = os.environ.get("P9_MEM", "0.25")
api = HfApi()
lock = threading.Lock()
state = {"done": [], "failed": [], "durations": [], "started": T0}


def log(msg):
    line = f"[{time.time() - T0:8.0f}s] {msg}"
    print(line, flush=True)
    with open(LOGS / "runner.log", "a") as f:
        f.write(line + "\n")


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not (isinstance(v, str) and len(v) > 200)}
    if isinstance(x, list):
        return [strip(v) for v in x if not (isinstance(v, str) and len(v) > 200)]
    return x


def check_specs():
    r = subprocess.run([f"{OLMO}/.venv/bin/python", str(Path(__file__).parent / "spec_check.py"), json.dumps(RC + BPB)],
                       capture_output=True, text=True, cwd=OLMO, timeout=3600)
    if r.returncode != 0:
        return {"_error": r.stderr[-3000:]}
    return json.loads(r.stdout.strip().splitlines()[-1])


def compact(raw, dest):
    mfile = next(iter(raw.rglob("metrics.json")), None)
    if mfile is None:
        raise RuntimeError(f"no metrics.json in {raw}")
    out = {"metrics": json.loads(mfile.read_text()), "instances": {}}
    for pf in raw.rglob("*-predictions.jsonl"):
        rows = [strip(json.loads(l)) for l in open(pf) if l.strip()]
        out["instances"][pf.name.removesuffix("-predictions.jsonl")] = rows
    if len(out["instances"]) < 20:
        raise RuntimeError(f"only {len(out['instances'])} prediction files in {raw}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt") as g:
        json.dump(out, g)
    return len(out["instances"])


def convert_p7(src, dst):
    import torch
    from safetensors.torch import load_file, save_file
    cfg = json.loads((src / "config.json").read_text())
    sd = load_file(str(src / "model.safetensors"))
    d, nh, L = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_hidden_layers"]
    out = {"model.embed_tokens.weight": sd["embed.weight"], "model.norm.weight": sd["final_norm.weight"]}
    for l in range(L):
        a, b = f"layers.{l}.", f"model.layers.{l}."
        if a + "qkv_proj.weight" in sd:
            q, k, v = sd[a + "qkv_proj.weight"].chunk(3, dim=0)
        else:
            q, k, v = sd[a + "q_proj.weight"], sd[a + "k_proj.weight"], sd[a + "v_proj.weight"]
        out.update({b + "self_attn.q_proj.weight": q.contiguous(), b + "self_attn.k_proj.weight": k.contiguous(),
                    b + "self_attn.v_proj.weight": v.contiguous(), b + "self_attn.o_proj.weight": sd[a + "o_proj.weight"],
                    b + "input_layernorm.weight": sd[a + "attn_norm.weight"], b + "post_attention_layernorm.weight": sd[a + "ffn_norm.weight"],
                    b + "mlp.gate_proj.weight": sd[a + "gate_proj.weight"], b + "mlp.up_proj.weight": sd[a + "up_proj.weight"],
                    b + "mlp.down_proj.weight": sd[a + "down_proj.weight"]})
        if cfg.get("qk_norm"):
            out[b + "self_attn.q_norm.weight"] = sd[a + "q_norm.weight"]
            out[b + "self_attn.k_norm.weight"] = sd[a + "k_norm.weight"]
    qk = bool(cfg.get("qk_norm"))
    hf = {"architectures": ["Qwen3ForCausalLM" if qk else "LlamaForCausalLM"], "model_type": "qwen3" if qk else "llama",
          "vocab_size": cfg["vocab_size"], "hidden_size": d, "intermediate_size": cfg["intermediate_size"],
          "num_hidden_layers": L, "num_attention_heads": nh, "num_key_value_heads": nh, "head_dim": d // nh,
          "rms_norm_eps": cfg["rms_norm_eps"], "rope_theta": cfg["rope_theta"], "max_position_embeddings": 2048,
          "tie_word_embeddings": True, "hidden_act": "silu", "attention_bias": False, "mlp_bias": False,
          "torch_dtype": "bfloat16", "bos_token_id": 128000, "eos_token_id": 128001, "use_sliding_window": False}
    dst.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in out.items()}, str(dst / "model.safetensors"), metadata={"format": "pt"})
    (dst / "config.json").write_text(json.dumps(hf))
    tok = snapshot_download("marin-community/marin-8b-base", allow_patterns=["tokenizer*", "special_tokens_map.json"])
    for f in Path(tok).iterdir():
        shutil.copy(f, dst / f.name)


def eval_one(item, gpu):
    swarm, label, tag = item["swarm"], item["label"], item.get("tag", "")
    tasks = RC + (BPB51 if "BPB51" in item["tasks"] else BPB if "BPB" in item["tasks"] else [])
    dest = OUT / swarm / f"{label}{tag}.json.gz"
    if dest.exists():
        return
    root = Path(f"/root/ckpt/{swarm}")
    t0 = time.time()
    if swarm == "delphi":
        pin = DELPHI[label]
        snapshot_download(repo_id=pin["repo"], revision=pin["sha"], local_dir=str(root / label))
    elif swarm == "part7":
        snapshot_download(repo_id=P7[0], revision=P7[1], allow_patterns=[f"{label}/*"], local_dir=str(root / "raw"))
        convert_p7(root / "raw" / label, root / label)
        shutil.rmtree(root / "raw" / label, ignore_errors=True)
    else:
        repo, sha = PINS[swarm]
        snapshot_download(repo_id=repo, revision=sha, allow_patterns=[f"{label}/*"], local_dir=str(root))
    raw = Path(f"/root/raw/{swarm}_{label}{tag}")
    shutil.rmtree(raw, ignore_errors=True)
    cmd = [f"{OLMO}/.venv/bin/olmo-eval", "run", "--harness", "default",
           "-o", "provider.kind=vllm", "-o", "provider.dtype=bfloat16",
           "-o", f"provider.kwargs.gpu_memory_utilization={MEM}", "-o", "batching.chunk_size=2048",
           "-m", str(root / label), "-O", str(raw), "--no-save-requests"]
    for t in tasks:
        cmd += ["-t", t]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false")
    lp = LOGS / f"{swarm}_{label}{tag}.log"
    with open(lp, "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=OLMO).returncode
    if rc != 0:
        (OUT / "logs").mkdir(exist_ok=True)
        shutil.copy(lp, OUT / "logs" / lp.name)
        raise RuntimeError(f"olmo-eval rc={rc}: {lp.read_text()[-1500:]}")
    n = compact(raw, dest)
    shutil.rmtree(raw, ignore_errors=True)
    (OUT / "logs").mkdir(exist_ok=True)
    with open(lp, "rb") as a, gzip.open(OUT / "logs" / f"{swarm}_{label}{tag}.log.gz", "wb") as b:
        b.write(a.read()[-400000:])
    errs = json.loads(gzip.open(dest, "rt").read())["metrics"].get("errors", [])
    if errs:
        log(f"PARTIAL {swarm}/{label}{tag}: {len(errs)} task errors, first {str(errs[0])[:300]}")
        with lock:
            state["failed"].append(f"{swarm}/{label}{tag}:partial")
    dt = time.time() - t0
    with lock:
        state["done"].append(f"{swarm}/{label}{tag}")
        state["durations"].append(dt)
    log(f"DONE {swarm}/{label}{tag} files={n} sec={dt:.0f}")


def worker(q, wid):
    gpu = wid % GPUS
    while True:
        with lock:
            if not q or time.time() > DEADLINE - 900:
                return
            item = q.pop(0)
        try:
            eval_one(item, gpu)
        except Exception as e:
            with lock:
                state["failed"].append(f"{item['swarm']}/{item['label']}{item.get('tag', '')}")
            log(f"FAIL {item['swarm']}/{item['label']}: {str(e)[-800:]}")
        finally:
            shutil.rmtree(Path(f"/root/ckpt/{item['swarm']}/{item['label']}"), ignore_errors=True)


def upload(final=False):
    smi = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    with lock:
        hb = {"elapsed_sec": time.time() - T0, "deadline_sec": DEADLINE - T0, "n_done": len(state["done"]),
              "n_failed": len(state["failed"]), "failed": state["failed"], "durations": state["durations"],
              "gpu": smi, "final": final, "pod": os.environ.get("RUNPOD_POD_ID")}
    (OUT / "heartbeat.json").write_text(json.dumps(hb))
    shutil.copy(LOGS / "runner.log", OUT / "runner.log")
    try:
        api.upload_folder(repo_id=WORK, repo_type="dataset", folder_path=str(OUT),
                          path_in_repo=f"outputs/{os.environ.get('P9_MODE')}", commit_message=f"p9 {hb['n_done']}")
    except Exception as e:
        log(f"UPLOAD FAIL {e}")


def uploader(stop):
    while not stop.wait(300):
        upload()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    q = json.loads(Path(sys.argv[1]).read_text())
    mode = os.environ.get("P9_MODE")
    log(f"mode={mode} queue={len(q)} workers={NWORK} gpus={GPUS} mem={MEM}")
    try:
        prior = {f.split(f"outputs/{mode}/", 1)[1] for f in api.list_repo_files(WORK, repo_type="dataset")
                 if f.startswith(f"outputs/{mode}/") and f.endswith(".json.gz")}
    except Exception:
        prior = set()
    q = [x for x in q if f"{x['swarm']}/{x['label']}{x.get('tag', '')}.json.gz" not in prior]
    log(f"after resume skip: {len(q)}")
    if mode == "pilot":
        rep = check_specs()
        (OUT / "spec_check.json").write_text(json.dumps(rep, indent=1))
        bad = [k for k, v in rep.items() if not isinstance(v, dict) or not v.get("ok")
               or any("loglikelihood" not in x.lower() for x in v.get("kinds", []))]
        log(f"spec check: {len(rep)} leaf tasks; bad: {bad}")
    stop = threading.Event()
    threading.Thread(target=uploader, args=(stop,), daemon=True).start()
    ts = [threading.Thread(target=worker, args=(q, i)) for i in range(NWORK)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    stop.set()
    log(f"ALL DONE remaining_queue={len(q)}")
    upload(final=True)


if __name__ == "__main__":
    main()
