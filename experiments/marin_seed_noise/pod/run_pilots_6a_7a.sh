#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/workspace/pod
export HF_HOME=/workspace/hf

echo "=== [1] Pilot Gate 6A: allenai/paloma fidelity on delphi-3e18-default ==="
python3 -u -c '
import json
from pathlib import Path
import score_paloma_docs as sp

tok_str = Path("/root/.cache/huggingface/token").read_text().strip()
cache = Path("/workspace/paloma_raw")
sp.download_paloma_raw(cache, tok_str)
ref = json.load(open("/workspace/pod/paloma_wandb_ref.json"))["3e18"]["0"]
subs = ["ptb", "wikitext_103", "c4_en", "4chan_meta_sep"]
for reset in (True, False):
    p = sp.score_checkpoint(
        "marin-community/delphi-3e18-447Mparams-1.2Btokens", "main",
        Path(f"/workspace/pilot_p6a_reset_{reset}.json.gz"), cache, tok_str,
        batch_size=4, reset_doc_attn=reset, subsets=subs
    )
    print(f"=== COMPARE reset_doc_attn={reset} vs W&B 3e18-default ===", flush=True)
    for s in subs:
        got = p["subsets"][s]["loss"]
        wb = ref.get(s, ref.get("4chan" if s=="4chan_meta_sep" else s))
        print(f"  {s:20s}: got={got:.5f}  wb={wb:.5f}  diff={got-wb:+.5f}", flush=True)
'

echo "=== [2] Prepare Pilot Part 7 data pool (30k FWE + 5k DCLM chunks + Paloma-16 npz) ==="
python3 -u /workspace/pod/train_part7.py prepare \
    --data-dir /workspace/part7_pilot_data \
    --paloma-dir /workspace/paloma_raw \
    --fwe-chunks 30000 --dclm-chunks 5000

echo "=== [3] Pilot Gate 7A: Deterministic SHA-256 check + No-Op QKV + QK-Norm + 160M tok/s ==="
DET_FLAG=""
if ! python3 -u /workspace/pod/train_part7.py train \
    --run-name pilot_d512_detA --preset d512 --data-dir /workspace/part7_pilot_data \
    --out-dir /workspace/part7_pilot_out --init-seed 0 --data-seed 0 --steps 100 \
    --global-batch 128 --micro-batch 16 --deterministic --skip-traj --skip-final-eval --upload-repo ""; then
  echo "Standard SDPA rejected deterministic=True, testing --force-math-sdpa..."
  DET_FLAG="--force-math-sdpa"
  python3 -u /workspace/pod/train_part7.py train \
    --run-name pilot_d512_detA --preset d512 --data-dir /workspace/part7_pilot_data \
    --out-dir /workspace/part7_pilot_out --init-seed 0 --data-seed 0 --steps 100 \
    --global-batch 128 --micro-batch 16 --deterministic $DET_FLAG --skip-traj --skip-final-eval --upload-repo ""
fi

python3 -u /workspace/pod/train_part7.py train \
    --run-name pilot_d512_detB --preset d512 --data-dir /workspace/part7_pilot_data \
    --out-dir /workspace/part7_pilot_out --init-seed 0 --data-seed 0 --steps 100 \
    --global-batch 128 --micro-batch 16 --deterministic $DET_FLAG --skip-traj --skip-final-eval --upload-repo ""

python3 -u /workspace/pod/train_part7.py train \
    --run-name pilot_d512_noop --preset d512 --data-dir /workspace/part7_pilot_data \
    --out-dir /workspace/part7_pilot_out --init-seed 0 --data-seed 0 --steps 100 \
    --global-batch 128 --micro-batch 16 --deterministic $DET_FLAG --split-qkv --skip-traj --skip-final-eval --upload-repo ""

python3 -u /workspace/pod/train_part7.py train \
    --run-name pilot_d512_qknorm --preset d512 --data-dir /workspace/part7_pilot_data \
    --out-dir /workspace/part7_pilot_out --init-seed 0 --data-seed 0 --steps 100 \
    --global-batch 128 --micro-batch 16 --deterministic $DET_FLAG --qk-norm --skip-traj --skip-final-eval --upload-repo ""

python3 -u /workspace/pod/train_part7.py train \
    --run-name pilot_d512_nondet --preset d512 --data-dir /workspace/part7_pilot_data \
    --out-dir /workspace/part7_pilot_out --init-seed 0 --data-seed 0 --steps 100 \
    --global-batch 128 --micro-batch 16 --skip-traj --skip-final-eval --upload-repo ""

python3 -u /workspace/pod/train_part7.py train \
    --run-name pilot_160m_det --preset 160m --data-dir /workspace/part7_pilot_data \
    --out-dir /workspace/part7_pilot_out --init-seed 0 --data-seed 0 --steps 100 \
    --global-batch 128 --micro-batch 8 --deterministic $DET_FLAG --skip-traj --skip-final-eval --upload-repo ""

echo "=== PILOT 6A + 7A ALL DONE ==="
