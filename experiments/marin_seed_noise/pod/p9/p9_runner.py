import fcntl
import gzip
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download

sys.path.insert(0, str(Path(__file__).parent))
import p9_fast  # noqa: E402

WORK = "dbuddha/marin-p9-work"
OLMO = "/opt/olmo-eval"
SHARD, NSHARD = int(os.environ.get("P9_SHARD", "0")), int(os.environ.get("P9_NSHARD", "1"))
MODE = os.environ.get("P9_MODE")
BASE = Path(os.environ.get("P9_BASE", "/workspace"))
ROOT = Path(os.environ.get("P9_ROOT", "/root"))
DEV = os.environ.get("P9_DEVICE", "cuda")
OUT = BASE / f"p9out/shard{SHARD}"
LOGS = BASE / "p9logs"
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
REF_GAP = float(os.environ.get("P9_REF_GAP", "310"))
CLAIM = os.environ.get("P9_CLAIM", "")
NO_HUB = bool(os.environ.get("P9_NO_HUB"))
api = HfApi()
lock = threading.Lock()
state = {"done": [], "failed": [], "durations": [], "started": T0}
TASKS = {}


def log(msg):
    line = f"[{time.time() - T0:8.0f}s] {msg}"
    print(line, flush=True)
    with open(LOGS / f"runner_{SHARD}.log", "a") as f:
        f.write(line + "\n")


def specs(item):
    return RC + (BPB51 if "BPB51" in item["tasks"] else BPB if "BPB" in item["tasks"] else [])


def hub_slot():
    with open(ROOT / ".p9_ref_lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        stamp = ROOT / ".p9_ref_start"
        wait = stamp.stat().st_mtime + REF_GAP - time.time() if stamp.exists() else 0
        if wait > 0:
            time.sleep(wait)
        stamp.write_text(str(time.time()))


def tasks_for(item):
    miss = [sp for sp in specs(item) if (sp, item.get("limit", 0)) not in TASKS]
    if miss:
        hub_slot()
    for sp in miss:
        for k in range(6):
            try:
                TASKS[(sp, item.get("limit", 0))] = p9_fast.load_tasks([sp], item.get("limit", 0))
                break
            except Exception as e:
                log(f"  task load retry {k + 1} {sp}: {repr(e)[:200]}")
                if k == 5:
                    raise
                time.sleep(120 * (k + 1))
    return [t for sp in specs(item) for t in TASKS[(sp, item.get("limit", 0))]]


def convert_p7(src, dst):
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


def fetch(item):
    swarm, label = item["swarm"], item["label"]
    root = ROOT / "ckpt" / swarm
    if (root / label / ".p9done").exists():
        return root / label
    keep = ["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model", "*.jinja"]
    if swarm == "delphi":
        pin = DELPHI[label]
        snapshot_download(repo_id=pin["repo"], revision=pin["sha"], local_dir=str(root / label), allow_patterns=keep)
    elif swarm == "part7":
        snapshot_download(repo_id=P7[0], revision=P7[1], allow_patterns=[f"{label}/*"], local_dir=str(root / "raw"))
        tmp = root / f".{label}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        convert_p7(root / "raw" / label, tmp)
        shutil.rmtree(root / label, ignore_errors=True)
        tmp.rename(root / label)
        shutil.rmtree(root / "raw" / label, ignore_errors=True)
    else:
        repo, sha = PINS[swarm]
        snapshot_download(repo_id=repo, revision=sha, allow_patterns=[f"{label}/*"], local_dir=str(root))
    (root / label).mkdir(parents=True, exist_ok=True)
    (root / label / ".p9done").write_text("ok")
    return root / label


def run_ref(item, mdir, dest):
    raw = ROOT / "raw" / f"{item['swarm']}_{item['label']}"
    shutil.rmtree(raw, ignore_errors=True)
    cmd = [f"{OLMO}/.venv/bin/olmo-eval", "run", "--harness", "default", "-o", "provider.kind=vllm",
           "-o", "provider.dtype=bfloat16", "-o", f"provider.kwargs.gpu_memory_utilization={os.environ.get('P9_REF_MEM') or item.get('ref_mem', 0.85)}",
           "-o", f"batching.chunk_size={item.get('ref_chunk', 2048)}", "-m", str(mdir), "-O", str(raw), "--no-save-requests",
           "-o", f"provider.num_instances={os.environ.get('P9_REF_PAR', '1')}"]
    if item.get("ref_max_len"):
        cmd[cmd.index("-m"):cmd.index("-m")] = ["-o", f"provider.kwargs.max_model_len={item['ref_max_len']}"]
    for t in p9_fast.expand_tasks(specs(item)):
        cmd += ["-t", t] + (["-o", f"limit={item['ref_limit']}"] if item.get("ref_limit") else [])
    lp = LOGS / f"{item['swarm']}_{item['label']}{item.get('tag', '_ref')}.log"
    cached = ROOT / ".p9_tasks_cached"
    for k in range(5):
        off = NO_HUB and cached.exists()
        if not off:
            hub_slot()
        shutil.rmtree(raw, ignore_errors=True)
        env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
        if off:
            env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        with open(lp, "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=OLMO, env=env).returncode
        if rc == 0:
            if NO_HUB:
                cached.touch()
            break
        if off:
            log(f"  offline run failed in {lp.name}, retrying online")
            cached.unlink(missing_ok=True)
            continue
        if "429" not in lp.read_text(errors="ignore"):
            break
        log(f"  HF 429 in {lp.name}, retry {k + 1}")
        time.sleep(120 * (k + 1))
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    with open(lp, "rb") as a, gzip.open(OUT / "logs" / f"{lp.stem}.log.gz", "wb") as b:
        b.write(a.read()[-400000:])
    if rc != 0:
        raise RuntimeError(f"olmo-eval rc={rc}")
    out = {"metrics": json.loads(next(raw.rglob("metrics.json")).read_text()), "instances": {}}
    for pf in raw.rglob("*-predictions.jsonl"):
        out["instances"][pf.name.removesuffix("-predictions.jsonl")] = [p9_fast.strip(json.loads(l)) for l in open(pf) if l.strip()]
    with gzip.open(dest, "wt") as g:
        json.dump(out, g)
    shutil.rmtree(raw, ignore_errors=True)


def eval_one(item, mdir):
    t0 = time.time()
    tag = item.get("tag", "")
    dest = OUT / item["swarm"] / f"{item['label']}{tag}.json.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if item.get("ref_limit") or item.get("ref"):
        run_ref(item, mdir, dest)
    else:
        tasks = tasks_for(item)
        cfg = json.loads((mdir / "config.json").read_text())
        big = sum(int(x) for x in [cfg.get("hidden_size", 0)]) >= 2048
        info = p9_fast.run_model(str(mdir), tasks, str(dest), budget=32768 if big else 131072, cache=str(ROOT / "p9cache"), device=DEV)
        log(f"  {item['swarm']}/{item['label']}{tag} {json.dumps(info)}")
    dt = time.time() - t0
    with lock:
        state["done"].append(f"{item['swarm']}/{item['label']}{tag}")
        state["durations"].append(dt)
    log(f"DONE {item['swarm']}/{item['label']}{tag} sec={dt:.0f}")


def claim(item):
    if not CLAIM:
        return True
    key = f"claims/{CLAIM}/{item['swarm']}__{item['label']}{item.get('tag', '')}"
    for k in range(5):
        try:
            if api.file_exists(WORK, key, repo_type="dataset"):
                return False
            api.upload_file(path_or_fileobj=f"{MODE} {time.time()}".encode(), path_in_repo=key, repo_id=WORK,
                            repo_type="dataset", commit_message=f"claim {key}")
            return True
        except Exception as e:
            log(f"  claim retry {k + 1} {key}: {repr(e)[:200]}")
            time.sleep(30 * (k + 1))
    return False


def prefetcher(items, qq, stop):
    for item in items:
        if stop.is_set():
            break
        if not claim(item):
            continue
        for k in range(6):
            try:
                d = fetch(item)
                if not (d / "config.json").exists():
                    shutil.rmtree(d, ignore_errors=True)
                    raise FileNotFoundError(f"no config.json in {d}")
                qq.put((item, d, None))
                break
            except Exception as e:
                log(f"  fetch retry {k + 1} {item['swarm']}/{item['label']}: {repr(e)[:200]}")
                if k == 5:
                    qq.put((item, None, e))
                else:
                    time.sleep(60 * (k + 1))
    qq.put(None)


def upload(final=False):
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except Exception:
        smi = ""
    with lock:
        hb = {"elapsed_sec": time.time() - T0, "deadline_sec": DEADLINE - T0, "n_done": len(state["done"]),
              "n_failed": len(state["failed"]), "failed": state["failed"], "durations": state["durations"],
              "gpu": smi, "final": final, "pod": os.environ.get("RUNPOD_POD_ID"), "shard": SHARD}
    (OUT / f"heartbeat_{SHARD}.json").write_text(json.dumps(hb))
    shutil.copy(LOGS / f"runner_{SHARD}.log", OUT / f"runner_{SHARD}.log")
    if NO_HUB:
        return
    for k in range(8 if final else 1):
        try:
            api.upload_folder(repo_id=WORK, repo_type="dataset", folder_path=str(OUT), path_in_repo=f"outputs/{MODE}",
                              commit_message=f"p9 {MODE} shard {SHARD} {hb['n_done']}")
            return
        except Exception as e:
            log(f"UPLOAD FAIL {str(e)[:300]}")
            time.sleep(30 * (k + 1) + 7 * SHARD)


def uploader(stop):
    while not stop.wait(540 + 20 * SHARD):
        upload()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    q = [x for x in json.loads(Path(sys.argv[1]).read_text())
         if x.get("shard", zlib.crc32(f"{x['swarm']}/{x['label']}".encode())) % NSHARD == SHARD % NSHARD]
    log(f"mode={MODE} shard={SHARD}/{NSHARD} queue={len(q)}")
    for k in range(0 if NO_HUB else 6):
        try:
            prior = {f.split(f"outputs/{MODE}/", 1)[1] for f in api.list_repo_files(WORK, repo_type="dataset")
                     if f.startswith(f"outputs/{MODE}/") and f.endswith(".json.gz")}
            break
        except Exception as e:
            log(f"resume list retry {k + 1}: {repr(e)[:200]}")
            prior = set()
            time.sleep(60 + 13 * SHARD)
    prior = {p.relative_to(OUT).as_posix() for p in OUT.rglob("*.json.gz")} if NO_HUB else prior
    q = [x for x in q if f"{x['swarm']}/{x['label']}{x.get('tag', '')}.json.gz" not in prior]
    log(f"after resume skip: {len(q)}")
    stop = threading.Event()
    upload()
    threading.Thread(target=uploader, args=(stop,), daemon=True).start()
    qq = queue.Queue(maxsize=1)
    threading.Thread(target=prefetcher, args=(q, qq, stop), daemon=True).start()
    while True:
        got = qq.get()
        if got is None:
            break
        item, mdir, err = got
        name = f"{item['swarm']}/{item['label']}{item.get('tag', '')}"
        try:
            if err:
                raise err
            if time.time() + item.get("est_sec", 300) * 1.3 + 300 > DEADLINE:
                log(f"SKIP {name}: would pass deadline (est {item.get('est_sec', 300)} s)")
                continue
            eval_one(item, mdir)
        except Exception as e:
            with lock:
                state["failed"].append(name)
            log(f"FAIL {name}: {repr(e)[-800:]}")
        finally:
            if mdir is not None and not item.get("keep"):
                shutil.rmtree(mdir, ignore_errors=True)
    stop.set()
    log("ALL DONE")
    upload(final=True)


if __name__ == "__main__":
    main()
