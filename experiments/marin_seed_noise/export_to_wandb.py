#!/usr/bin/env python3
"""Export all Marin seed-noise runs, trajectories, checkpoints, and ledgers to Weights & Biases.

Reads only committed files in experiments/marin_seed_noise/ledger/.
Run after authenticating once:
  uvx --with wandb wandb login
  uvx --with wandb python3 experiments/marin_seed_noise/export_to_wandb.py --project marin-seed-noise

Validate locally without wandb or credentials:
  python3 experiments/marin_seed_noise/export_to_wandb.py --dry-run
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "ledger"

PALOMA_SUBSETS = (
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
)


def stable_run_id(namespace: str, name: str) -> str:
    return hashlib.sha1(f"marin-seed-noise:{namespace}:{name}".encode()).hexdigest()[:16]


def read_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fopt(val: str):
    if val == "" or val is None:
        return None
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Non-finite numeric value: {val!r}")
    return x


def bval(val: str) -> bool:
    return str(val).strip().lower() == "true"


def build_part7_payloads():
    runs = read_csv(LEDGER / "runs_part7.csv")
    trajs = read_csv(LEDGER / "runs_part7_trajectories.csv")
    traj_by_run = defaultdict(list)
    for row in trajs:
        traj_by_run[row["run_name"]].append(row)

    payloads = []
    for r in runs:
        rname = r["run_name"]
        steps = sorted(traj_by_run[rname], key=lambda x: int(x["step"]))
        assert len(steps) == 6, f"Expected 6 trajectory steps for {rname}, got {len(steps)}"

        history = []
        for s in steps:
            rec = {
                "step": int(s["step"]),
                "train/frac": fopt(s["frac"]),
                "train/lr": fopt(s["lr"]),
                "train/weight_norm": fopt(s["weight_norm"]),
                "eval/paloma16": fopt(s["paloma16"]),
                "eval/paloma14": fopt(s["paloma14"]),
            }
            tloss = fopt(s["train_loss"])
            if tloss is not None:
                rec["train/loss"] = tloss
            for sub in PALOMA_SUBSETS:
                v = fopt(s[f"paloma_{sub}"])
                if v is not None:
                    rec[f"paloma/{sub}"] = v
            history.append(rec)

        obe51 = fopt(r["obe_easy_51_bpb"])
        obe104 = fopt(r["obe_easy_104_leaf_bpb"])
        has_ckpt = bval(r["has_hf_ckpt"])

        summary = {
            "final/paloma16": fopt(r["paloma16_final"]),
            "final/paloma14": fopt(r["paloma14_final"]),
            "final/indomain3": fopt(r["indomain3_final"]),
            "final/weight_norm": fopt(r["final_weight_norm"]),
            "perf/elapsed_sec": fopt(r["elapsed_sec"]),
            "perf/tok_per_sec": fopt(r["tok_per_sec"]),
            "hf/has_checkpoint": has_ckpt,
            "hf/checkpoint_url": r["hf_ckpt_url"],
            "hf/eval_path": r["hf_eval_path"],
        }
        if obe51 is not None:
            summary["final/obe_easy_51_bpb"] = obe51
        if obe104 is not None:
            summary["final/obe_easy_104_leaf_bpb"] = obe104

        config = {
            "study_part": r["phase"],
            "arm": r["arm"],
            "preset": r["preset"],
            "d_model": int(r["d_model"]),
            "n_layers": int(r["n_layers"]),
            "n_heads": int(r["n_heads"]),
            "ffn_dim": int(r["ffn_dim"]),
            "lr_max": fopt(r["lr_max"]),
            "init_seed": int(r["init_seed"]),
            "data_seed": int(r["data_seed"]),
            "deterministic": bval(r["deterministic"]),
            "force_math_sdpa": bval(r["force_math_sdpa"]),
            "split_qkv": bval(r["split_qkv"]),
            "qk_norm": bval(r["qk_norm"]),
            "beta2": fopt(r["beta2"]),
            "dclm_frac": fopt(r["dclm_frac"]),
            "mix_mode": r["mix_mode"],
            "steps": int(r["steps"]),
            "global_batch": int(r["global_batch"]),
            "seq_len": int(r["seq_len"]),
            "total_tokens": int(r["total_tokens"]),
            "step0_weight_hash": r["step0_weight_hash"],
            "final_weight_hash": r["final_weight_hash"],
            "batch_token_hash": r["batch_token_hash"],
            "hf_ckpt_url": r["hf_ckpt_url"],
            "hf_eval_path": r["hf_eval_path"],
        }
        tags = [
            f"part{r['phase']}",
            r["arm"],
            r["preset"],
            "has_ckpt" if has_ckpt else "no_ckpt",
            "obe51" if obe51 is not None else "no_obe51",
        ]
        payloads.append(
            {
                "id": stable_run_id("part7", rname),
                "name": rname,
                "group": f"part7_{r['phase']}_{r['arm']}",
                "job_type": "pretrain",
                "tags": tags,
                "config": config,
                "history": history,
                "summary": summary,
            }
        )
    return payloads


def build_part6b_payloads():
    rows = read_csv(LEDGER / "runs_part6b_sft.csv")
    payloads = []
    for r in rows:
        rname = r["run_name"]
        config = {
            "study_part": "6B",
            "base_model": r["base_model"],
            "seed": int(r["seed"]),
            "k_rollouts": int(r["k_rollouts"]),
            "precision": "fp32_master_bf16_autocast",
            "dropout": 0.0,
            "vllm_seed": 42,
            "hf_eval_path": r["hf_eval_path"],
        }
        metrics = {
            "gsm8k/greedy_a": fopt(r["gsm8k_greedy_a"]),
            "gsm8k/greedy_b": fopt(r["gsm8k_greedy_b"]),
            "gsm8k/greedy_aa_flips": int(r["gsm8k_greedy_aa_flips"]),
            "gsm8k/avg_at_16": fopt(r["gsm8k_avg_at_16"]),
            "math500/greedy_a": fopt(r["math500_greedy_a"]),
            "math500/greedy_b": fopt(r["math500_greedy_b"]),
            "math500/greedy_aa_flips": int(r["math500_greedy_aa_flips"]),
            "math500/avg_at_16": fopt(r["math500_avg_at_16"]),
            "perf/train_sec": fopt(r["train_sec"]),
            "perf/eval_sec": fopt(r["eval_sec"]),
        }
        payloads.append(
            {
                "id": stable_run_id("part6b", rname),
                "name": rname,
                "group": "part6b_sft_qwen25_1p5b",
                "job_type": "sft",
                "tags": ["part6B", "qwen25_1p5b", "sft"],
                "config": config,
                "history": [{"step": 1, **metrics}],
                "summary": metrics,
            }
        )
    return payloads


def build_summary_payloads():
    eval_rows = read_csv(LEDGER / "runs_evals.csv")
    ckpt_rows = read_csv(LEDGER / "checkpoints_manifest.csv")
    marin_wb_rows = read_csv(LEDGER / "wandb_marin_sources.csv")
    compute = json.loads((LEDGER / "compute_ledger.json").read_text())

    return [
        {
            "id": stable_run_id("summary", "eval_catalog"),
            "name": "summary_eval_catalog",
            "group": "summary_tables",
            "job_type": "archive_table",
            "tags": ["summary", "evals"],
            "config": {"n_eval_files": len(eval_rows)},
            "tables": {"eval_catalog": eval_rows},
            "summary": {"n_eval_files": len(eval_rows)},
        },
        {
            "id": stable_run_id("summary", "checkpoints_manifest"),
            "name": "summary_checkpoints_manifest",
            "group": "summary_tables",
            "job_type": "archive_table",
            "tags": ["summary", "checkpoints"],
            "config": {"n_checkpoints": len(ckpt_rows), "repo": "dbuddha/marin-seed-noise-part7-ckpts"},
            "tables": {"checkpoints_manifest": ckpt_rows},
            "summary": {"n_checkpoints": len(ckpt_rows)},
        },
        {
            "id": stable_run_id("summary", "marin_delphi_wandb_sources"),
            "name": "summary_marin_delphi_wandb_sources",
            "group": "summary_tables",
            "job_type": "archive_table",
            "tags": ["summary", "marin_upstream"],
            "config": {"n_upstream_runs": len(marin_wb_rows)},
            "tables": {"marin_delphi_wandb_sources": marin_wb_rows},
            "summary": {"n_upstream_runs": len(marin_wb_rows)},
        },
        {
            "id": stable_run_id("summary", "compute_ledger"),
            "name": "summary_compute_ledger",
            "group": "summary_tables",
            "job_type": "archive_table",
            "tags": ["summary", "compute"],
            "config": compute["totals"],
            "tables": {"runpod_pods": compute["pods"]},
            "summary": {**compute["totals"], **compute["artifact_counts"]},
        },
    ]


def validate_payloads(payloads):
    seen_ids = set()
    total_steps = 0
    total_table_rows = 0
    for p in payloads:
        assert p["id"] not in seen_ids, f"Duplicate W&B run id: {p['id']}"
        seen_ids.add(p["id"])
        for h in p.get("history", []):
            total_steps += 1
            for k, v in h.items():
                if isinstance(v, float):
                    assert math.isfinite(v), f"Non-finite {k} in {p['name']}"
        for k, v in p.get("summary", {}).items():
            if isinstance(v, float):
                assert math.isfinite(v), f"Non-finite summary {k} in {p['name']}"
        for rows in p.get("tables", {}).values():
            total_table_rows += len(rows)
    return len(payloads), total_steps, total_table_rows


def export_wandb(payloads, project, entity, mode):
    import wandb

    for idx, p in enumerate(payloads, 1):
        run = wandb.init(
            project=project,
            entity=entity,
            id=p["id"],
            name=p["name"],
            group=p["group"],
            job_type=p["job_type"],
            tags=p["tags"],
            config=p["config"],
            mode=mode,
            resume="allow",
        )
        try:
            for h in p.get("history", []):
                step = h["step"]
                log_dict = {k: v for k, v in h.items() if k != "step"}
                run.log(log_dict, step=step)
            for tname, rows in p.get("tables", {}).items():
                if rows:
                    cols = list(rows[0].keys())
                    tbl = wandb.Table(columns=cols, data=[[r.get(c, "") for c in cols] for r in rows])
                    run.log({tname: tbl})
            for k, v in p.get("summary", {}).items():
                run.summary[k] = v
        finally:
            run.finish(quiet=True)
        if idx % 25 == 0 or idx == len(payloads):
            print(f"[{idx}/{len(payloads)}] exported {p['name']} ({p['group']})", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Export committed Marin seed-noise ledger to Weights & Biases.")
    ap.add_argument("--project", default="marin-seed-noise", help="W&B project name")
    ap.add_argument("--entity", default=None, help="W&B entity (defaults to logged-in user)")
    ap.add_argument("--mode", choices=("online", "offline"), default="online", help="W&B sync mode")
    ap.add_argument("--filter", choices=("all", "part7", "part6b", "summary"), default="all")
    ap.add_argument("--dry-run", action="store_true", help="Validate all payloads locally without wandb")
    args = ap.parse_args()

    payloads = []
    if args.filter in ("all", "part7"):
        payloads.extend(build_part7_payloads())
    if args.filter in ("all", "part6b"):
        payloads.extend(build_part6b_payloads())
    if args.filter in ("all", "summary"):
        payloads.extend(build_summary_payloads())

    n_runs, n_steps, n_trows = validate_payloads(payloads)
    print(f"Validated {n_runs} W&B runs ({n_steps} history rows, {n_trows} table rows), 0 non-finite values.")
    if args.dry_run:
        return
    export_wandb(payloads, args.project, args.entity, args.mode)


if __name__ == "__main__":
    main()
