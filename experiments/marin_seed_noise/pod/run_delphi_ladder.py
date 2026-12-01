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

VENV_PY = "/opt/venv_delphi/bin/python"
LM_EVAL = "/opt/venv_delphi/bin/lm_eval"
TASKS_DIR = "/workspace/tasks"
OUT_DIR = Path("/workspace/out_delphi")
LOG_DIR = Path("/workspace/logs")


def ensure_model(repo, sha):
    slug = repo.replace("/", "__")
    mdir = Path(f"/root/m_delphi/{slug}")
    if not mdir.exists():
        snapshot_download(repo_id=repo, revision=sha, local_dir=str(mdir))
    return mdir


def run_eval(name, mdir, tasks, extra_args):
    out_gz = OUT_DIR / f"{name}.json.gz"
    if out_gz.exists():
        print(f"SKIP {out_gz}", flush=True)
        return
    raw_dir = Path(f"/root/raw_delphi/{name}")
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    cmd = [
        LM_EVAL,
        "--model", "hf",
        "--model_args", f"pretrained={mdir},dtype=bfloat16",
        "--tasks", tasks,
        "--include_path", TASKS_DIR,
        "--fewshot_random_seed", "0",
        "--batch_size", "auto",
        "--log_samples",
        "--output_path", str(raw_dir),
        *extra_args,
    ]
    env = os.environ.copy()
    env["HF_HOME"] = "/root/hf"
    env["HF_DATASETS_TRUST_REMOTE_CODE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    log_path = LOG_DIR / f"delphi_{name}.log"
    t0 = time.time()
    print(f"RUN {name} tasks={tasks} extra={extra_args}", flush=True)
    with open(log_path, "w") as lf:
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    dt = time.time() - t0
    print(f"DONE {name} rc={p.returncode} sec={dt:.1f}", flush=True)
    if p.returncode != 0:
        print(log_path.read_text()[-2500:], flush=True)
        sys.exit(p.returncode)
    subprocess.run([VENV_PY, "/workspace/compact_delphi.py", str(raw_dir), str(out_gz)], check=True)
    shutil.rmtree(raw_dir, ignore_errors=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    pins = json.loads(Path("/workspace/manifest_pins.json").read_text())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if mode == "pilot":
        # 1. HumanEval diagnosis on 1e21-default (target 0.519498)
        p1 = pins["1e21-default"]
        m1 = ensure_model(p1["repo"], p1["sha"])
        subprocess.run([VENV_PY, "/workspace/pilot_humaneval_fix.py", str(m1), "1e21"], check=True)
        shutil.rmtree(m1, ignore_errors=True)

        # 2. Full pilot + A/A repeat on 3e18-default
        p3 = pins["3e18-default"]
        m3 = ensure_model(p3["repo"], p3["sha"])
        subprocess.run([VENV_PY, "/workspace/pilot_humaneval_fix.py", str(m3), "3e18"], check=True)
        tasks_p1 = "mmlu_sl_verb,logprob_gsm8k_5shot,logprob_humaneval_10shot,hellaswag,arc_easy"
        run_eval("p1-3e18-default", m3, tasks_p1, [])
        run_eval("p1-3e18-default-repeat", m3, tasks_p1, [])
        run_eval("p2-3e18-default", m3, "mmlu_sl_verb", ["--num_fewshot", "5"])
        shutil.rmtree(m3, ignore_errors=True)

    elif mode == "small_all":
        lines = [l.strip().split() for l in Path("/workspace/models_delphi_small.txt").read_text().splitlines() if l.strip()]
        tasks_p1 = "mmlu_sl_verb,logprob_gsm8k_5shot,logprob_humaneval_10shot,hellaswag,arc_easy"
        for tag, repo, sha in lines:
            need_p1 = not (OUT_DIR / f"p1-{tag}.json.gz").exists()
            need_p2 = not (OUT_DIR / f"p2-{tag}.json.gz").exists()
            if not (need_p1 or need_p2):
                print(f"SKIP_ALL {tag}", flush=True)
                continue
            mdir = ensure_model(repo, sha)
            if need_p1:
                run_eval(f"p1-{tag}", mdir, tasks_p1, [])
            if need_p2:
                run_eval(f"p2-{tag}", mdir, "mmlu_sl_verb", ["--num_fewshot", "5"])
            shutil.rmtree(mdir, ignore_errors=True)

    elif mode == "blind_heldout":
        # ONLY call this after forecasts/delphi_blind.json is committed!
        for tag in ("1e21-default", "1e21-seed42", "1e21-seed62746", "1e22-default", "1e22-seed42", "1e22-seed62746"):
            p = pins[tag]
            if (OUT_DIR / f"blind-{tag}.json.gz").exists():
                print(f"SKIP blind-{tag}", flush=True)
                continue
            mdir = ensure_model(p["repo"], p["sha"])
            run_eval(f"blind-{tag}", mdir, "hellaswag,arc_easy", [])
            shutil.rmtree(mdir, ignore_errors=True)
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
