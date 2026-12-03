import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

from huggingface_hub import HfApi

from analyze_part7 import INDOMAIN_SUBS, true_51task_obe_bpb

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "marin_mixture_research" / "data" / "marin-seed-noise-evals"
RESULTS = HERE / "results"
LEDGER = HERE / "ledger"

EVAL_REPO = "dbuddha/marin-seed-noise-evals"
CKPT_REPO = "dbuddha/marin-seed-noise-part7-ckpts"
MARINER_DATA_REPO = "dbuddha/mariner-data"
MARINER_REPEATS_REPO = "dbuddha/mariner-swarm-repeats"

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

PRESET_META = {
    "d512": {"d_model": 512, "n_layers": 8, "n_heads": 8, "ffn_dim": 1536, "lr_max": 1.0e-3},
    "160m": {"d_model": 768, "n_layers": 12, "n_heads": 12, "ffn_dim": 2048, "lr_max": 6.0e-4},
}

# Verified RunPod billing from live RunPod MCP list-pod-billing reads on 2026-12-03 UTC.
RUNPOD_PODS = [
    {
        "pod_id": "wg3dwhqd6fv2d4",
        "phase": "Part 1 (failed initial pod)",
        "gpu_shape": "1x H100 SXM",
        "dates_utc": "2026-11-19",
        "status": "TERMINATED (404)",
        "time_billed_ms": 137820,
        "wall_hours": 0.0383,
        "gpu_hours": 0.0383,
        "gpu_usd": 0.1030,
        "disk_usd": 0.0031,
        "total_usd": 0.1061,
    },
    {
        "pod_id": "wp0tx1trbm5bjv",
        "phase": "Part 1 Delphi 1e21/1e22 suite (13 runs)",
        "gpu_shape": "1x H100 SXM",
        "dates_utc": "2026-11-19 to 2026-11-20",
        "status": "TERMINATED (404)",
        "time_billed_ms": 15696999,
        "wall_hours": 4.3603,
        "gpu_hours": 4.3603,
        "gpu_usd": 19.1416,
        "disk_usd": 0.4113,
        "total_usd": 19.5530,
    },
    {
        "pod_id": "yfl81kvo1oakj2",
        "phase": "Part 1 archive migration pod (120 GB disk)",
        "gpu_shape": "1x H100 SXM",
        "dates_utc": "2026-11-20 to 2026-12-03",
        "status": "EXITED (disk ~$0.33/day)",
        "time_billed_ms": 201511,
        "wall_hours": 0.0560,
        "gpu_hours": 0.0560,
        "gpu_usd": 0.2457,
        "disk_usd": 4.2068,
        "total_usd": 4.4526,
    },
    {
        "pod_id": "yxygdjz1y8mm7a",
        "phase": "Part 4 Calvin 10-seed 30-ckpt OBE Easy",
        "gpu_shape": "1x H100 SXM",
        "dates_utc": "2026-12-01",
        "status": "TERMINATED (404)",
        "time_billed_ms": 9155039,
        "wall_hours": 2.5431,
        "gpu_hours": 2.5431,
        "gpu_usd": 11.1641,
        "disk_usd": 0.0844,
        "total_usd": 11.2484,
    },
    {
        "pod_id": "b9u6v1r0twjxsa",
        "phase": "Part 5 Delphi 11-rung 33-ckpt + blind evals",
        "gpu_shape": "1x H100 SXM",
        "dates_utc": "2026-12-01 to 2026-12-02",
        "status": "TERMINATED (404)",
        "time_billed_ms": 78117907,
        "wall_hours": 21.6994,
        "gpu_hours": 21.6994,
        "gpu_usd": 95.2604,
        "disk_usd": 0.6966,
        "total_usd": 95.9571,
    },
    {
        "pod_id": "2dfdxd09b8cyxt",
        "phase": "Part 6A Paloma-16 (45) + Part 6B SFT (12) + Part 7 OBE Easy (162)",
        "gpu_shape": "1x H100 SXM",
        "dates_utc": "2026-12-02 to 2026-12-03",
        "status": "TERMINATED (404)",
        "time_billed_ms": 78570626,
        "wall_hours": 21.8252,
        "gpu_hours": 21.8252,
        "gpu_usd": 95.8125,
        "disk_usd": 0.7581,
        "total_usd": 96.5706,
    },
    {
        "pod_id": "riim48txueekhz",
        "phase": "Part 7A (72 d512 runs) + Part 7B50 (90 d512 runs)",
        "gpu_shape": "4x H100 SXM",
        "dates_utc": "2026-12-02 to 2026-12-03",
        "status": "TERMINATED (404)",
        "time_billed_ms": 73989502,
        "wall_hours": 20.5526,
        "gpu_hours": 82.2106,
        "gpu_usd": 360.9043,
        "disk_usd": 0.7147,
        "total_usd": 361.6190,
    },
    {
        "pod_id": "va1rwfhzfw8rxz",
        "phase": "Part 7C Llama-160M/1.2B (40 runs)",
        "gpu_shape": "4x H100 SXM",
        "dates_utc": "2026-12-02 to 2026-12-03",
        "status": "TERMINATED (404)",
        "time_billed_ms": 83851012,
        "wall_hours": 23.2919,
        "gpu_hours": 93.1678,
        "gpu_usd": 409.0066,
        "disk_usd": 0.8102,
        "total_usd": 409.8168,
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_part7_arm(run_name: str):
    parts = run_name.split("_")
    if parts[0] == "p7a":
        if parts[1] == "grid":
            return "7A", "grid_6x6"
        if parts[1] == "hw":
            return "7A", "hw_nondet"
        if parts[1] == "null":
            return "7A", f"null_{parts[2]}"
    if parts[0] == "p7b50":
        return "7B50", parts[1]
    if parts[0] == "p7c":
        return "7C", parts[2]
    raise ValueError(f"Unknown Part 7 run_name: {run_name}")


def write_csv(path: Path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    LEDGER.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    repo_pins = {}
    for repo_id, rtype in (
        (EVAL_REPO, "dataset"),
        (CKPT_REPO, "model"),
        (MARINER_DATA_REPO, "dataset"),
        (MARINER_REPEATS_REPO, "model"),
    ):
        info = api.repo_info(repo_id, repo_type=rtype, files_metadata=True)
        total_bytes = sum(s.size or 0 for s in info.siblings)
        repo_pins[repo_id] = {
            "repo_type": rtype,
            "sha": info.sha,
            "private": info.private,
            "n_files": len(info.siblings),
            "total_bytes": total_bytes,
            "url": f"https://huggingface.co/{'datasets/' if rtype == 'dataset' else ''}{repo_id}",
        }
        if repo_id == CKPT_REPO:
            ckpt_siblings = info.siblings

    # Build checkpoint lookup from HF repo metadata
    ckpt_by_run = {}
    for s in ckpt_siblings:
        if "/" not in s.rfilename:
            continue
        run_name, fname = s.rfilename.split("/", 1)
        entry = ckpt_by_run.setdefault(run_name, {})
        blob_sha = getattr(s, "blob_id", None) or (s.lfs.get("sha256") if isinstance(s.lfs, dict) else getattr(s.lfs, "sha256", None) if s.lfs else None)
        entry[fname] = {"size": s.size or 0, "blob_sha": blob_sha or ""}
    ckpt_sha = repo_pins[CKPT_REPO]["sha"]
    eval_sha = repo_pins[EVAL_REPO]["sha"]

    # Load all Part 7 OBE Easy evals first so we can join them onto Part 7 runs
    obe_by_run = {}
    obe_files = sorted((DATA / "part7c_obe_easy").glob("*.json.gz"))
    for p in obe_files:
        with gzip.open(p, "rt") as f:
            d = json.load(f)
        rname = d["run_name"]
        obe_by_run[rname] = {
            "obe_51_bpb": true_51task_obe_bpb(d),
            "obe_104_leaf_bpb": float(d["macro_leaf_bpb"]),
            "elapsed_sec": float(d.get("elapsed_sec", 0.0)),
            "path": p,
        }

    # 1. Part 7 runs + trajectories + checkpoints manifest
    p7_files = sorted((DATA / "part7_pretrain").glob("*.json.gz"))
    p7_rows = []
    traj_rows = []
    ckpt_rows = []

    for p in p7_files:
        with gzip.open(p, "rt") as f:
            d = json.load(f)
        rname = d["run_name"]
        phase, arm = parse_part7_arm(rname)
        pmeta = PRESET_META[d["preset"]]
        subs = d["paloma16_subsets_final"]
        p16 = float(d["paloma16_final"])
        p14 = float(d["paloma14_final"])
        indom = sum(float(subs[s]["loss"]) for s in INDOMAIN_SUBS) / len(INDOMAIN_SUBS)
        assert math.isfinite(p16) and math.isfinite(p14) and math.isfinite(indom), f"Non-finite loss in {rname}"

        has_ckpt = rname in ckpt_by_run and "model.safetensors" in ckpt_by_run[rname]
        ckpt_url = f"https://huggingface.co/{CKPT_REPO}/tree/{ckpt_sha[:12]}/{rname}" if has_ckpt else ""
        obe = obe_by_run.get(rname)

        row = {
            "run_name": rname,
            "phase": phase,
            "arm": arm,
            "preset": d["preset"],
            "d_model": pmeta["d_model"],
            "n_layers": pmeta["n_layers"],
            "n_heads": pmeta["n_heads"],
            "ffn_dim": pmeta["ffn_dim"],
            "lr_max": pmeta["lr_max"],
            "init_seed": d["init_seed"],
            "data_seed": d["data_seed"],
            "deterministic": d["deterministic"],
            "force_math_sdpa": d["force_math_sdpa"],
            "split_qkv": d["split_qkv"],
            "qk_norm": d["qk_norm"],
            "beta2": d["beta2"],
            "dclm_frac": d["dclm_frac"],
            "mix_mode": d["mix_mode"],
            "steps": d["steps"],
            "global_batch": d["global_batch"],
            "seq_len": d["seq_len"],
            "total_tokens": d["total_tokens"],
            "elapsed_sec": round(float(d["elapsed_sec"]), 2),
            "tok_per_sec": round(float(d["tok_per_sec"]), 1),
            "step0_weight_hash": d["step0_weight_hash"],
            "final_weight_hash": d["final_weight_hash"],
            "batch_token_hash": d["batch_token_hash"],
            "final_weight_norm": round(float(d["final_weight_norm"]), 6),
            "paloma16_final": round(p16, 6),
            "paloma14_final": round(p14, 6),
            "indomain3_final": round(indom, 6),
            "obe_easy_51_bpb": round(obe["obe_51_bpb"], 6) if obe else "",
            "obe_easy_104_leaf_bpb": round(obe["obe_104_leaf_bpb"], 6) if obe else "",
            "has_hf_ckpt": has_ckpt,
            "hf_ckpt_url": ckpt_url,
            "hf_eval_path": f"part7_pretrain/{p.name}",
        }
        for s in PALOMA_SUBSETS:
            row[f"paloma_{s}"] = round(float(subs[s]["loss"]), 6)
        p7_rows.append(row)

        for t in d["trajectories"]:
            tsubs = t.get("subsets_slice", {})
            trow = {
                "run_name": rname,
                "phase": phase,
                "arm": arm,
                "step": int(t["step"]),
                "frac": float(t["frac"]),
                "is_final": False,
                "lr": float(t["lr"]),
                "train_loss": round(float(t["train_loss"]), 6),
                "paloma16": round(float(t["paloma16_slice"]), 6),
                "paloma14": round(float(t["paloma14_slice"]), 6),
                "weight_norm": round(float(t["weight_norm"]), 6),
            }
            for s in PALOMA_SUBSETS:
                trow[f"paloma_{s}"] = round(float(tsubs[s]), 6) if s in tsubs else ""
            traj_rows.append(trow)

        final_trow = {
            "run_name": rname,
            "phase": phase,
            "arm": arm,
            "step": int(d["steps"]),
            "frac": 1.0,
            "is_final": True,
            "lr": 0.0,
            "train_loss": "",
            "paloma16": round(p16, 6),
            "paloma14": round(p14, 6),
            "weight_norm": round(float(d["final_weight_norm"]), 6),
        }
        for s in PALOMA_SUBSETS:
            final_trow[f"paloma_{s}"] = round(float(subs[s]["loss"]), 6)
        traj_rows.append(final_trow)

        if has_ckpt:
            cinfo = ckpt_by_run[rname]
            ckpt_rows.append(
                {
                    "run_name": rname,
                    "phase": phase,
                    "arm": arm,
                    "preset": d["preset"],
                    "init_seed": d["init_seed"],
                    "data_seed": d["data_seed"],
                    "final_weight_hash": d["final_weight_hash"],
                    "safetensors_bytes": cinfo["model.safetensors"]["size"],
                    "safetensors_blob_sha": cinfo["model.safetensors"]["blob_sha"],
                    "config_bytes": cinfo.get("config.json", {}).get("size", 0),
                    "config_blob_sha": cinfo.get("config.json", {}).get("blob_sha", ""),
                    "obe_easy_scored": obe is not None,
                    "hf_ckpt_url": ckpt_url,
                }
            )

    assert len(p7_rows) == 202, f"Expected 202 Part 7 runs, got {len(p7_rows)}"
    assert len(traj_rows) == 1212, f"Expected 1212 trajectory rows, got {len(traj_rows)}"
    assert len(ckpt_rows) == 167, f"Expected 167 HF checkpoints, got {len(ckpt_rows)}"

    write_csv(LEDGER / "runs_part7.csv", list(p7_rows[0].keys()), p7_rows)
    write_csv(LEDGER / "runs_part7_trajectories.csv", list(traj_rows[0].keys()), traj_rows)
    write_csv(LEDGER / "checkpoints_manifest.csv", list(ckpt_rows[0].keys()), ckpt_rows)

    # 2. Part 6B SFT runs (12 seeds)
    p6b_files = sorted((DATA / "part6b_sft_gen").glob("*.json.gz"))
    p6b_rows = []
    for p in p6b_files:
        with gzip.open(p, "rt") as f:
            d = json.load(f)
        g = d["summary"]["gsm8k"]
        m = d["summary"]["math500"]
        p6b_rows.append(
            {
                "run_name": p.name.replace(".json.gz", ""),
                "base_model": d["base_model"],
                "seed": int(d["seed"]),
                "k_rollouts": int(d["k_rollouts"]),
                "train_sec": round(float(d["train_sec"]), 2),
                "eval_sec": round(float(d["eval_sec"]), 2),
                "gsm8k_n": int(g["n"]),
                "gsm8k_greedy_a": round(float(g["greedy_a"]), 6),
                "gsm8k_greedy_b": round(float(g["greedy_b"]), 6),
                "gsm8k_greedy_aa_flips": int(g["greedy_aa_flips"]),
                "gsm8k_avg_at_16": round(float(g["avg_at_k"]), 6),
                "math500_n": int(m["n"]),
                "math500_greedy_a": round(float(m["greedy_a"]), 6),
                "math500_greedy_b": round(float(m["greedy_b"]), 6),
                "math500_greedy_aa_flips": int(m["greedy_aa_flips"]),
                "math500_avg_at_16": round(float(m["avg_at_k"]), 6),
                "hf_eval_path": f"part6b_sft_gen/{p.name}",
            }
        )
    assert len(p6b_rows) == 12, f"Expected 12 Part 6B runs, got {len(p6b_rows)}"
    write_csv(LEDGER / "runs_part6b_sft.csv", list(p6b_rows[0].keys()), p6b_rows)

    # 3. Unified evaluation catalog (Parts 4, 5, 6A, 7C OBE Easy)
    eval_rows = []
    for p in sorted((DATA / "part4_calvin_10seed").glob("*/*.json.gz")):
        with gzip.open(p, "rt") as f:
            d = json.load(f)
        rel = str(p.relative_to(DATA))
        obe51 = true_51task_obe_bpb(d)
        eval_rows.append(
            {
                "part": "Part4_Calvin_10seed",
                "target": f"{p.parent.name}/{p.name.replace('.json.gz', '')}",
                "metric_name": "obe_easy_51_bpb",
                "metric_value": round(obe51, 6),
                "secondary_metric": f"n_leaf_tasks={len(d['metrics'])}",
                "elapsed_sec": "",
                "file_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "hf_path": rel,
            }
        )

    for p in sorted((DATA / "part5_delphi_11rung").glob("*.json.gz")):
        with gzip.open(p, "rt") as f:
            d = json.load(f)
        rel = str(p.relative_to(DATA))
        res = d["results"]
        gsm = res.get("logprob_gsm8k_5shot", {}).get("bpb,none", "")
        hs = res.get("hellaswag", {}).get("choice_logprob,none", "")
        ae = res.get("arc_easy", {}).get("choice_logprob,none", "")
        eval_rows.append(
            {
                "part": "Part5_Delphi_11rung",
                "target": p.name.replace(".json.gz", ""),
                "metric_name": "gsm8k_5shot_bpb",
                "metric_value": round(float(gsm), 6) if gsm != "" else "",
                "secondary_metric": f"hellaswag_lpc={round(float(hs), 6)};arc_easy_lpc={round(float(ae), 6)}",
                "elapsed_sec": "",
                "file_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "hf_path": rel,
            }
        )

    for p in sorted((DATA / "part6a_paloma16").glob("*.json.gz")):
        with gzip.open(p, "rt") as f:
            d = json.load(f)
        rel = str(p.relative_to(DATA))
        eval_rows.append(
            {
                "part": "Part6A_Paloma16",
                "target": p.name.replace(".json.gz", ""),
                "metric_name": "paloma16_macro_loss",
                "metric_value": round(float(d["paloma_16_macro_loss"]), 6),
                "secondary_metric": f"paloma14={round(float(d['paloma_14_macro_loss']), 6)};reset_doc_attn={d.get('reset_doc_attn')}",
                "elapsed_sec": round(float(d.get("elapsed_sec", 0.0)), 1),
                "file_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "hf_path": rel,
            }
        )

    for rname, info in sorted(obe_by_run.items()):
        p = info["path"]
        rel = str(p.relative_to(DATA))
        eval_rows.append(
            {
                "part": "Part7_OBE_Easy_51",
                "target": rname,
                "metric_name": "obe_easy_51_bpb",
                "metric_value": round(info["obe_51_bpb"], 6),
                "secondary_metric": f"leaf104_bpb={round(info['obe_104_leaf_bpb'], 6)}",
                "elapsed_sec": round(info["elapsed_sec"], 1),
                "file_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "hf_path": rel,
            }
        )

    assert len(eval_rows) == 32 + 33 + 45 + 162, f"Unexpected eval count: {len(eval_rows)}"
    write_csv(LEDGER / "runs_evals.csv", list(eval_rows[0].keys()), eval_rows)

    # 4. Marin public W&B sources (all 35 Delphi W&B runs in marin-community/marin)
    dw = json.loads((RESULTS / "delphi_wandb.json").read_text())
    wb_rows = []
    seed_idx_map = {"0": 0, "42": 1, "62746": 2}
    for rung, cfgs in dw["raw_configs"].items():
        rmeta = dw["rungs"][rung]
        for skey, c in cfgs.items():
            idx = seed_idx_map.get(skey)
            p16_v = rmeta["paloma_16"]["values"][idx] if idx is not None and idx < len(rmeta["paloma_16"]["values"]) else ""
            p14_v = rmeta["paloma_14"]["values"][idx] if idx is not None and idx < len(rmeta["paloma_14"]["values"]) else ""
            unc_v = rmeta["uncheatable"]["values"][idx] if idx is not None and idx < len(rmeta["uncheatable"]["values"]) else ""
            wb_rows.append(
                {
                    "source": "marin-community/marin",
                    "rung": rung,
                    "flops": rmeta["flops"],
                    "mixed_codebase": rmeta["mixed_codebase"],
                    "seed_label": skey,
                    "wandb_run_name": c["name"],
                    "wandb_graphql_id": c["id"],
                    "wandb_url": f"https://wandb.ai/marin-community/marin/runs/{c['name']}",
                    "trainer_seed": c.get("seed"),
                    "data_seed": c.get("data_seed"),
                    "state": c.get("state"),
                    "paloma_16": round(float(p16_v), 6) if p16_v != "" else "",
                    "paloma_14": round(float(p14_v), 6) if p14_v != "" else "",
                    "uncheatable": round(float(unc_v), 6) if unc_v != "" else "",
                }
            )
    for rung, ctrl in dw.get("same_seed_control_drift", {}).items():
        rname = f"delphi-seed-repeats-{rung}-seed0-2026.09.22"
        wb_rows.append(
            {
                "source": "marin-community/marin",
                "rung": rung,
                "flops": dw["rungs"][rung]["flops"],
                "mixed_codebase": False,
                "seed_label": "0_rerun_2026_09",
                "wandb_run_name": rname,
                "wandb_graphql_id": "",
                "wandb_url": f"https://wandb.ai/marin-community/marin/runs/{rname}",
                "trainer_seed": 0,
                "data_seed": "",
                "state": "finished",
                "paloma_16": round(float(ctrl["paloma_16"]["rerun_seed0"]), 6),
                "paloma_14": "",
                "uncheatable": round(float(ctrl["uncheatable"]["rerun_seed0"]), 6),
            }
        )
    assert len(wb_rows) == 35, f"Expected 35 Marin Delphi W&B runs, got {len(wb_rows)}"
    write_csv(LEDGER / "wandb_marin_sources.csv", list(wb_rows[0].keys()), wb_rows)

    # 5. Compute ledger + artifact pins JSON
    tot_gpu_usd = round(sum(p["gpu_usd"] for p in RUNPOD_PODS), 2)
    tot_disk_usd = round(sum(p["disk_usd"] for p in RUNPOD_PODS), 2)
    tot_usd = round(sum(p["total_usd"] for p in RUNPOD_PODS), 2)
    tot_gpu_hr = round(sum(p["gpu_hours"] for p in RUNPOD_PODS), 2)
    tot_wall_hr = round(sum(p["wall_hours"] for p in RUNPOD_PODS), 2)

    # Cross-check key summary numbers against committed Part 7 and Part 6 results JSONs
    p7_res = json.loads((RESULTS / "part7_controlled_pretrain.json").read_text())
    p6_res = json.loads((RESULTS / "part6_paloma_and_sft.json").read_text())
    assert (
        p7_res["part7a_d512_5component"]["n_runs"]
        + p7_res["part7b50_d512_crn"]["n_runs"]
        + p7_res["part7c_160m_scale_bridge"]["n_runs"]
    ) == len(p7_rows)
    assert p6_res["part6b_12seed_sft_gen"]["n_seeds"] == len(p6b_rows)
    base_b50 = [r["paloma16_final"] for r in p7_rows if r["phase"] == "7B50" and r["arm"] == "base"]
    assert abs((sum(base_b50) / len(base_b50)) - p7_res["part7b50_d512_crn"]["paloma16_crn"]["p7b50_slot4555"]["base_mean"]) < 1e-5
    base_b50_obe = [r["obe_easy_51_bpb"] for r in p7_rows if r["phase"] == "7B50" and r["arm"] == "base"]
    assert abs((sum(base_b50_obe) / len(base_b50_obe)) - p7_res["part7b50_d512_crn"]["obe51_crn"]["p7b50_slot4555"]["base_mean"]) < 1e-5

    ledger_json = {
        "generated_utc": "2026-12-03",
        "budget_ceiling_usd": 1000.00,
        "runpod_billing_source": "RunPod MCP list-pod-billing live read 2026-12-03 UTC",
        "totals": {
            "pods_total": len(RUNPOD_PODS),
            "pods_running": 0,
            "pods_exited": 1,
            "pods_terminated": 7,
            "wall_hours": tot_wall_hr,
            "h100_gpu_hours": tot_gpu_hr,
            "gpu_usd": tot_gpu_usd,
            "disk_usd": tot_disk_usd,
            "total_usd": tot_usd,
            "headroom_under_1k_usd": round(1000.00 - tot_usd, 2),
        },
        "pods": RUNPOD_PODS,
        "artifact_counts": {
            "part7_pretrain_runs": len(p7_rows),
            "part7_trajectory_rows": len(traj_rows),
            "part7_hf_bf16_checkpoints": len(ckpt_rows),
            "part7_obe_easy_51_evals": len(obe_by_run),
            "part6b_sft_runs": len(p6b_rows),
            "part6a_paloma16_evals": 45,
            "part5_delphi_11rung_evals": 33,
            "part4_calvin_10seed_evals": 32,
            "part1_delphi_suite_runs": 13,
            "marin_delphi_wandb_runs": len(wb_rows),
            "hf_eval_repo_files": repo_pins[EVAL_REPO]["n_files"] - 1,
        },
        "huggingface_repos": repo_pins,
        "upstream_pins_file": "experiments/marin_seed_noise/pod/manifest_pins.json",
        "wandb_export": {
            "script": "experiments/marin_seed_noise/export_to_wandb.py",
            "status": "ready_for_user_login",
            "command": "uvx --with wandb wandb login && uvx --with wandb python3 experiments/marin_seed_noise/export_to_wandb.py --project marin-seed-noise",
            "runs_to_export": len(p7_rows) + len(p6b_rows) + 4,
        },
    }
    (LEDGER / "compute_ledger.json").write_text(json.dumps(ledger_json, indent=2) + "\n")

    # 6. Ready-to-upload Hugging Face Dataset & Model Cards (kept local until approved)
    cards_dir = LEDGER / "hf_cards"
    cards_dir.mkdir(exist_ok=True)
    evals_card = f"""---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - marin
  - seed-noise
  - evaluation
  - paloma
  - olmo-eval
---

# Marin Seed-Noise Evaluation & Trajectory Archive (`dbuddha/marin-seed-noise-evals`)

Author: Deepak Buddha (Stanford CS221 / Marin training-seed noise study, Dec 2026).

This public dataset archives all **688** compact evaluation outputs, per-question log-likelihoods, generative rollouts, and training trajectories from Parts 4 to 7 of the Marin training-seed noise study.

## Directory Layout

| Directory | Files | Contents |
|---|---:|---|
| `part4_calvin_10seed/` | 32 | Per-question OLMo-Eval BPB on all 30 `Calvin-Xu/mariner-swarm-*` proportional repeats (+ 2 A/A checks) |
| `part5_delphi_11rung/` | 33 | Per-question `lm-eval` scores across all 11 Delphi compute rungs (`3e18` to `1e22`, 3 seeds each) + blind held-out forecasts |
| `part6a_paloma16/` | 45 | Raw `allenai/paloma` 16-subset per-window and token-class NLLs on 30 Calvin + 15 Delphi checkpoints |
| `part6b_sft_gen/` | 12 | 12-seed `Qwen2.5-1.5B` SFT per-item greedy (Pass A/B) and `K=16` rollout outcomes on GSM8K (1,319) and MATH-500 (500) |
| `part7_pretrain/` | 404 | 202 controlled Llama pretraining runs (`72` 7A + `90` 7B50 + `40` 7C): full configs, step trajectories (`10/25/50/75/90/100%`), final Paloma-16 subsets, cryptographic weight/batch hashes, and sketches |
| `part7c_obe_easy/` | 162 | Exact 51-task OBE Easy BPB (`OLMo-Eval@b0cb464f`) scored on 162 Part 7 BF16 checkpoints |

## Linked Checkpoints

All 167 BF16 Part 7 model checkpoints (`model.safetensors` + `config.json`, 36.84 GB) are hosted at [`dbuddha/marin-seed-noise-part7-ckpts`](https://huggingface.co/{CKPT_REPO}) (pinned commit `{ckpt_sha[:12]}`).

## Upstream Attribution

Upstream checkpoints and datasets retain their original authorship and licenses:
- Marin Delphi ladder (`marin-community/delphi-*`, `rohithck/delphi-*`, Apache-2.0)
- MARINER swarms (`Calvin-Xu/mariner-data`, `Calvin-Xu/mariner-swarm-*`, Apache-2.0)
- AllenAI Paloma (`allenai/paloma`), FineWeb-Edu (`HuggingFaceFW/fineweb-edu`), DCLM (`mlfoundations/dclm-baseline-1.0`), Qwen2.5-1.5B (`Qwen/Qwen2.5-1.5B`).
"""
    (cards_dir / "marin-seed-noise-evals-README.md").write_text(evals_card)

    ckpts_card = f"""---
license: apache-2.0
tags:
  - marin
  - llama
  - seed-noise
  - pretraining
---

# Marin Seed-Noise Part 7 Controlled Pretraining Checkpoints (`dbuddha/marin-seed-noise-part7-ckpts`)

Author: Deepak Buddha (Stanford CS221 / Marin training-seed noise study, Dec 2026).

This repository holds **167** BF16 PyTorch Llama checkpoints (`model.safetensors` + `config.json`, 36.84 GB total) trained under isolated `init_seed` and `data_seed` control across Parts 7A, 7B50, and 7C.

## Included Checkpoints (167 / 202 runs)

| Phase / Arm | Preset | Checkpoints | Notes |
|---|---|---:|---|
| `p7a_grid_*` | `d512` (400M tok, `lr=1e-3`) | 9 / 36 | Last 9 cells of 6x6 `init x data` grid (checkpoint upload added mid-7A) |
| `p7a_null_*` | `d512` | 24 / 24 | Deterministic fused vs split-QKV No-Op Null A/B (`n=12` pairs) |
| `p7a_hw_*` | `d512` | 12 / 12 | Non-deterministic BF16 hardware-noise repeats |
| `p7b50_*` | `d512` (`50/50` vs `45/55` FWE+DCLM) | 90 / 90 | `base` (20), `slot4555` (20), `beta2` (20), `qknorm` (20), `naive4555` (10) |
| `p7c_160m_*` | `160m` (1.2B tok, `lr=6e-4`) | 32 / 40 | Seeds `202..209` across `base`, `noop`, `qknorm`, `slot9010` (`s200..201` ran before upload flag) |

## Linked Metrics & Trajectories

All 202 run metrics, training trajectories, cryptographic `step0_weight_hash` / `final_weight_hash` / `batch_token_hash` values, and 162 exact 51-task OBE Easy BPB evaluations are archived at [`dbuddha/marin-seed-noise-evals`](https://huggingface.co/datasets/{EVAL_REPO}) (pinned commit `{eval_sha[:12]}`).
"""
    (cards_dir / "marin-seed-noise-part7-ckpts-README.md").write_text(ckpts_card)

    print(
        f"Built ledger in {LEDGER}: "
        f"part7={len(p7_rows)}, traj={len(traj_rows)}, ckpts={len(ckpt_rows)}, "
        f"part6b={len(p6b_rows)}, evals={len(eval_rows)}, marin_wb={len(wb_rows)}, "
        f"runpod_total=${tot_usd:.2f} (gpu=${tot_gpu_usd:.2f}, disk=${tot_disk_usd:.2f}, {tot_gpu_hr} H100-hr)"
    )


if __name__ == "__main__":
    main()
