#!/bin/bash
set -x
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_XET=1 PATH="$HOME/.local/bin:$PATH"
mkdir -p /workspace/p9logs /workspace/p9out
finish() {
  python -c "
from huggingface_hub import HfApi
import os
api = HfApi(); m = os.environ['P9_MODE']
api.upload_folder(folder_path='/workspace/p9logs', path_in_repo=f'outputs/{m}/podlogs', repo_id='dbuddha/marin-p9-work', repo_type='dataset')
for d in os.listdir('/workspace/p9out'):
    api.upload_folder(folder_path=f'/workspace/p9out/{d}', path_in_repo=f'outputs/{m}', repo_id='dbuddha/marin-p9-work', repo_type='dataset', commit_message=f'p9 {m} final {d}')
" || true
  runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"
}
trap finish EXIT
(while sleep 600; do python -c "
from huggingface_hub import HfApi
import os
HfApi().upload_folder(folder_path='/workspace/p9logs', path_in_repo=f\"outputs/{os.environ['P9_MODE']}/podlogs\", repo_id='dbuddha/marin-p9-work', repo_type='dataset')
" >/dev/null 2>&1; done) &
(sleep "${P9_HARD_SEC:-3600}"; echo HARD_DEADLINE; finish; kill -9 -1) &
{
  nvidia-smi
  command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  git clone -q https://github.com/allenai/OLMo-Eval.git /opt/olmo-eval
  git -C /opt/olmo-eval checkout -q b0cb464f19dbe0cbcfddd8d19afab9cc8257d99c
  cd /opt/olmo-eval && uv sync --frozen --extra vllm --extra hf
  uv pip install --python /opt/olmo-eval/.venv/bin/python hf_transfer
  /opt/olmo-eval/.venv/bin/python -c "import vllm, olmo_eval, torch, transformers; print('vllm', vllm.__version__, torch.__version__, transformers.__version__)"
  echo SETUP_OK
} > /workspace/p9logs/setup.log 2>&1
grep -q SETUP_OK /workspace/p9logs/setup.log || exit 1
NG=$(nvidia-smi -L | wc -l)
cd /workspace
if [ -n "${P9_ONE:-}" ]; then
  sleep "${P9_DELAY:-0}"
  for j in $(seq 0 $((${P9_PROCS:-1} - 1))); do
    P9_SHARD=$j P9_NSHARD=1 P9_REF_PAR=$NG /opt/olmo-eval/.venv/bin/python /workspace/p9/scripts/p9_runner.py "/workspace/p9/scripts/queue_${P9_MODE}.json" >> /workspace/p9logs/shard_$j.log 2>&1 &
    PIDS="$PIDS $!"
    sleep 30
  done
  wait $PIDS
  exit 0
fi
for i in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$i P9_SHARD=$i P9_NSHARD=$NG /opt/olmo-eval/.venv/bin/python /workspace/p9/scripts/p9_runner.py "/workspace/p9/scripts/queue_${P9_MODE}.json" >> /workspace/p9logs/shard_$i.log 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
