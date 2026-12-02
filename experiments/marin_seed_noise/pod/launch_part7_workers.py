#!/usr/bin/env python3
"""Multi-GPU job queue runner for Part 7 (7A, 7B, 7C) with:
  - Per-GPU independent workers (zero DDP AllReduce overhead!)
  - Atomic task claiming via mkdir lock (safe across restarts & multi-GPU)
  - Hard UTC stop-time guard (never runs past deadline!)
  - Automatic HF upload + local manifest completion tracking
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


def build_manifest(phase: str, d512_steps: int, m160_steps: int, d512_mb: int, m160_mb: int, force_math: bool):
    jobs = []

    def add(name, preset, init_s, data_s, det=True, split_qkv=False, qk_norm=False, beta2=0.95, dclm_frac=0.0, mix_mode="slot_coupled"):
        steps = d512_steps if preset == "d512" else m160_steps
        mb = d512_mb if preset == "d512" else m160_mb
        cmd = [
            sys.executable, "-u", "/workspace/pod/train_part7.py", "train",
            "--run-name", name, "--preset", preset,
            "--init-seed", str(init_s), "--data-seed", str(data_s),
            "--steps", str(steps), "--global-batch", "128", "--micro-batch", str(mb),
            "--beta2", str(beta2), "--dclm-frac", str(dclm_frac), "--mix-mode", mix_mode,
        ]
        if det:
            cmd.append("--deterministic")
            if force_math:
                cmd.append("--force-math-sdpa")
        if split_qkv:
            cmd.append("--split-qkv")
        if qk_norm:
            cmd.append("--qk-norm")
        jobs.append({"name": name, "cmd": cmd})

    if phase in ("7a", "7a_7b", "all"):
        # 7A-1: Crossed 6x6 (init 0..5 x data 0..5) deterministic grid = 36 runs
        for i in range(6):
            for j in range(6):
                add(f"p7a_grid_i{i}_d{j}", "d512", i, j, det=True)
        # 7A-2: Fresh 12-pair Deterministic No-Op Null A/B (seeds 50..61) = 24 runs
        for s in range(50, 62):
            add(f"p7a_null_base_s{s}", "d512", s, s, det=True, split_qkv=False)
            add(f"p7a_null_noop_s{s}", "d512", s, s, det=True, split_qkv=True)
        # 7A-3: 12 standard non-deterministic BF16 hardware repeats (2 per diagonal cell 0..5)
        for i in range(6):
            for r in range(2):
                add(f"p7a_hw_i{i}_d{i}_r{r}", "d512", i, i, det=False)

    if phase == "7b_5050":
        # Amended Part 7B (before run 1 started): realistic 50/50 FWE+DCLM baseline vs subtle 45/55 mix + QK-Norm + beta2
        for s in range(100, 120):
            add(f"p7b50_base_s{s}", "d512", s, s, det=True, dclm_frac=0.50)
            add(f"p7b50_qknorm_s{s}", "d512", s, s, det=True, qk_norm=True, dclm_frac=0.50)
            add(f"p7b50_beta2_99_s{s}", "d512", s, s, det=True, beta2=0.99, dclm_frac=0.50)
            add(f"p7b50_slot4555_s{s}", "d512", s, s, det=True, dclm_frac=0.55, mix_mode="slot_coupled")
        for s in range(100, 110):
            add(f"p7b50_naive4555_s{s}", "d512", s, s, det=True, dclm_frac=0.55, mix_mode="naive_uncoupled")

    if phase in ("7b", "7a_7b", "all"):
        # 7B: Fresh disjoint seeds 100..119 (n=20 pairs x 4 arms = 80 runs + 10 naive uncoupled = 90 runs)
        for s in range(100, 120):
            add(f"p7b_base_s{s}", "d512", s, s, det=True)
            add(f"p7b_qknorm_s{s}", "d512", s, s, det=True, qk_norm=True)
            add(f"p7b_beta2_99_s{s}", "d512", s, s, det=True, beta2=0.99)
            add(f"p7b_slot9010_s{s}", "d512", s, s, det=True, dclm_frac=0.10, mix_mode="slot_coupled")
        for s in range(100, 110):
            add(f"p7b_naive9010_s{s}", "d512", s, s, det=True, dclm_frac=0.10, mix_mode="naive_uncoupled")

    if phase in ("7c", "all"):
        # 7C: Scale bridge at Calvin Llama-160M/1.2B shape (seeds 200..209, 10 pairs x 4 arms = 40 runs)
        for s in range(200, 210):
            add(f"p7c_160m_base_s{s}", "160m", s, s, det=True)
            add(f"p7c_160m_noop_s{s}", "160m", s, s, det=True, split_qkv=True)
            add(f"p7c_160m_qknorm_s{s}", "160m", s, s, det=True, qk_norm=True)
            add(f"p7c_160m_slot9010_s{s}", "160m", s, s, det=True, dclm_frac=0.10, mix_mode="slot_coupled")

    return jobs


def worker(gpu_id: int, jobs: list, data_dir: str, out_dir: Path, lock_dir: Path, upload_repo: str, stop_epoch: float):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONPATH"] = "/workspace/pod"
    env["HF_HOME"] = "/workspace/hf"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for job in jobs:
        if time.time() >= stop_epoch:
            print(f"[GPU {gpu_id}] Reached hard UTC stop deadline; exiting cleanly.", flush=True)
            return
        name = job["name"]
        done_file = out_dir / f"{name}.json.gz"
        if done_file.exists():
            continue
        lock_path = lock_dir / f"{name}.lock"
        try:
            lock_path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        log_path = out_dir / "logs" / f"{name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = job["cmd"] + ["--data-dir", data_dir, "--out-dir", str(out_dir), "--upload-repo", upload_repo]
        print(f"[GPU {gpu_id}] START {name}", flush=True)
        t0 = time.time()
        with open(log_path, "w") as lf:
            p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        if p.returncode == 0 and done_file.exists():
            print(f"[GPU {gpu_id}] DONE  {name} ({dt:.0f}s)", flush=True)
        else:
            print(f"[GPU {gpu_id}] FAIL  {name} rc={p.returncode} ({dt:.0f}s) see {log_path}", flush=True)
            try:
                lock_path.rmdir()
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["7a", "7b", "7b_5050", "7a_7b", "7c", "all"], required=True)
    ap.add_argument("--n-gpus", type=int, required=True)
    ap.add_argument("--data-dir", default="/workspace/part7_data")
    ap.add_argument("--out-dir", default="/workspace/part7_out")
    ap.add_argument("--d512-steps", type=int, default=1526)
    ap.add_argument("--m160-steps", type=int, default=3052)  # 800M or 4578=1.2B
    ap.add_argument("--d512-mb", type=int, default=32)
    ap.add_argument("--m160-mb", type=int, default=16)
    ap.add_argument("--force-math-sdpa", action="store_true")
    ap.add_argument("--upload-repo", default="dbuddha/marin-seed-noise-evals")
    ap.add_argument("--stop-utc", default="2026-12-03T18:00:00Z")
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()

    stop_epoch = datetime.fromisoformat(args.stop_utc.replace("Z", "+00:00")).timestamp()
    all_jobs = build_manifest(args.phase, args.d512_steps, args.m160_steps, args.d512_mb, args.m160_mb, args.force_math_sdpa)
    s_idx, s_tot = [int(x) for x in args.shard.split("/")]
    jobs = [j for idx, j in enumerate(all_jobs) if idx % s_tot == s_idx]
    out_dir = Path(args.out_dir)
    lock_dir = out_dir / "locks"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)
    print(f"Phase={args.phase} shard={args.shard}: {len(jobs)}/{len(all_jobs)} jobs across {args.n_gpus} GPUs (stop_utc={args.stop_utc})", flush=True)
    with ThreadPoolExecutor(max_workers=args.n_gpus) as ex:
        futs = [ex.submit(worker, g, jobs, args.data_dir, out_dir, lock_dir, args.upload_repo, stop_epoch) for g in range(args.n_gpus)]
        for f in futs:
            f.result()
    print("ALL WORKERS FINISHED", flush=True)


if __name__ == "__main__":
    main()
