#!/bin/bash
# Part 30 speed pilot: 300 steps of the 160m preset in four kernel settings.
set -x
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=true
cd /workspace/pod
pip install -q --break-system-packages "transformers==4.57.6" "datasets==3.6.0" liger-kernel hf_transfer huggingface_hub zstandard 2>&1 | tail -2
python -c "import torch, transformers, liger_kernel; print(torch.__version__, transformers.__version__)"
mkdir -p /workspace/part7_data
python -c "import numpy as np; np.savez('/workspace/part7_data/paloma16_packed_2048.npz', dummy=np.zeros((1, 2049), dtype=np.uint32))"
python -u train_part7.py prepare --fwe-chunks 22000 --dclm-chunks 22000
run() { python -u train_part7.py train --run-name "$1" --preset 160m --init-seed 0 --data-seed 0 --steps 300 \
  --global-batch 128 --micro-batch "$2" --dclm-frac 0.5 --skip-traj --skip-final-eval --no-save-ckpt --upload-repo "" "${@:3}"; }
run pilot_det_mb16 16 --deterministic
run pilot_nondet_mb16 16
run pilot_nondet_mb32 32
run pilot_compile_mb32 32 --compile
echo PILOT_DONE
