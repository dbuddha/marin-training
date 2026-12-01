import glob
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/root/hf")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from huggingface_hub import snapshot_download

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


def compact_run(raw_dir, dest_gz):
    out = {"metrics": {}, "instances": {}}
    # Collect task summary json files and prediction jsonl files
    for mf in sorted(glob.glob(f"{raw_dir}/**/metrics.json", recursive=True)):
        d = json.load(open(mf))
        task = d.get("task_name") or Path(mf).parent.name
        out["metrics"][task] = d
    for pf in sorted(glob.glob(f"{raw_dir}/**/predictions.jsonl", recursive=True)):
        task = Path(pf).parent.name
        rows = []
        for line in open(pf):
            if not line.strip():
                continue
            d = json.loads(line)
            m = d.get("metrics") or {}
            # Preserve per-instance id and bpb / logprob metrics cleanly
            bpb = m.get("bpb")
            if bpb is None:
                for k, v in m.items():
                    if "bpb" in k and isinstance(v, (int, float)):
                        bpb = v
                        break
            rows.append({
                "id": d.get("doc_id", d.get("instance_id", d.get("id"))),
                "bpb": bpb,
                "metrics": {k: v for k, v in m.items() if isinstance(v, (int, float))},
            })
        out["instances"][task] = rows
    Path(dest_gz).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest_gz, "wt") as g:
        json.dump(out, g)
    return out


def eval_one(swarm_tag, repo, sha, rep_name, provider="vllm", suffix=""):
    out_gz = Path(f"/workspace/out_calvin/{swarm_tag}/{rep_name}{suffix}.json.gz")
    if out_gz.exists():
        print(f"SKIP {out_gz}", flush=True)
        return
    local_root = Path(f"/root/m_calvin/{swarm_tag}")
    ckpt_dir = local_root / rep_name
    if not ckpt_dir.exists():
        snapshot_download(
            repo_id=repo,
            revision=sha,
            allow_patterns=[f"{rep_name}/*"],
            local_dir=str(local_root),
        )
    raw_dir = Path(f"/root/raw_calvin/{swarm_tag}_{rep_name}{suffix}")
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    cmd = [
        "/opt/olmo-eval/.venv/bin/olmo-eval",
        "run",
        "--harness", "default",
        "-o", f"provider.kind={provider}",
        "-o", "provider.dtype=bfloat16",
        "-m", str(ckpt_dir),
        "-O", str(raw_dir),
        "--no-save-requests",
    ]
    for t in TASKS_51:
        cmd.extend(["-t", t])
    t0 = time.time()
    print(f"RUN {swarm_tag}/{rep_name}{suffix} provider={provider}", flush=True)
    env = os.environ.copy()
    env["HF_HOME"] = "/root/hf"
    env["TOKENIZERS_PARALLELISM"] = "false"
    log_path = Path(f"/workspace/logs/calvin_{swarm_tag}_{rep_name}{suffix}.log")
    with open(log_path, "w") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd="/opt/olmo-eval")
    dt = time.time() - t0
    print(f"DONE {swarm_tag}/{rep_name}{suffix} rc={p.returncode} sec={dt:.1f}", flush=True)
    if p.returncode != 0:
        print(log_path.read_text()[-2500:], flush=True)
        sys.exit(p.returncode)
    comp = compact_run(str(raw_dir), str(out_gz))
    print(f"COMPACT {out_gz} n_metrics={len(comp['metrics'])} n_instance_tasks={len(comp['instances'])}", flush=True)
    shutil.rmtree(raw_dir, ignore_errors=True)
    if not suffix:
        shutil.rmtree(ckpt_dir, ignore_errors=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    provider = sys.argv[2] if len(sys.argv) > 2 else "vllm"
    pins = json.loads(Path("/workspace/manifest_pins.json").read_text())
    if mode == "pilot":
        repo = pins["mariner-llama-160m"]["repo"]
        sha = pins["mariner-llama-160m"]["sha"]
        eval_one("llama_160m_1p2b", repo, sha, "proportional_repeat_00", provider=provider, suffix="_p1")
        eval_one("llama_160m_1p2b", repo, sha, "proportional_repeat_00", provider=provider, suffix="_p2")
    elif mode == "all":
        for swarm_tag, pin_key in SWARMS:
            repo = pins[pin_key]["repo"]
            sha = pins[pin_key]["sha"]
            for i in range(10):
                eval_one(swarm_tag, repo, sha, f"proportional_repeat_{i:02d}", provider=provider)
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
