#!/bin/bash
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /workspace/serve
cd /workspace/serve && nohup python -m http.server 8000 >/dev/null 2>&1 &
finish() { touch /workspace/serve/FINISHED; sleep 1200; runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"; }
trap finish EXIT
(sleep "${P14_HARD_SEC:-18000}"; echo HARD_DEADLINE >> /workspace/serve/run.log; runpodctl remove pod "$RUNPOD_POD_ID") &
{
  nvidia-smi
  pip install -q transformers==4.57.5 'huggingface_hub<1' hf_transfer accelerate || pip install -q --break-system-packages transformers==4.57.5 'huggingface_hub<1' hf_transfer accelerate
  python /workspace/hinted_p14.py
  echo EXIT $?
} > /workspace/serve/run.log 2>&1
