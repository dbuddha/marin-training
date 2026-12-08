#!/bin/bash
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_XET=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p /workspace/p10logs /workspace/p10out
up() { python -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='/workspace/p10logs', path_in_repo='outputs/p10/podlogs/$RUNPOD_POD_ID', repo_id='dbuddha/marin-p9-work', repo_type='dataset')
" >/dev/null 2>&1; }
finish() { up; runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"; }
trap finish EXIT
(sleep "${P10_HARD_SEC:-21600}"; echo HARD_DEADLINE >> /workspace/p10logs/run.log; finish) &
(while sleep 180; do up; done) &
{
  nvidia-smi
  pip install -q transformers==4.57.5 'huggingface_hub<1' hf_transfer accelerate || pip install -q --break-system-packages transformers==4.57.5 'huggingface_hub<1' hf_transfer accelerate
  python /workspace/p10/scripts/p10/hinted_pilot.py
  echo EXIT $?
} > /workspace/p10logs/run.log 2>&1
