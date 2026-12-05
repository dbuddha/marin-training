#!/bin/bash
set -x
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_XET=1 PATH="$HOME/.local/bin:$PATH"
mkdir -p /workspace/p9logs /workspace/p9out
finish() {
  python -c "
from huggingface_hub import HfApi
import os
HfApi().upload_file(path_or_fileobj='/workspace/p9logs/setup.log', path_in_repo=f\"outputs/{os.environ['P9_MODE']}/setup.log\", repo_id='dbuddha/marin-p9-work', repo_type='dataset')
" || true
  runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"
}
trap finish EXIT
(sleep "${P9_HARD_SEC:-3600}"; echo HARD_DEADLINE; finish; kill -9 -1) &
{
  nvidia-smi
  command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  git clone -q https://github.com/allenai/OLMo-Eval.git /opt/olmo-eval
  git -C /opt/olmo-eval checkout -q b0cb464f19dbe0cbcfddd8d19afab9cc8257d99c
  cd /opt/olmo-eval && uv sync --frozen --extra vllm --extra hf
  /opt/olmo-eval/.venv/bin/python -c "import vllm, olmo_eval; print('vllm', vllm.__version__)"
  echo SETUP_OK
} > /workspace/p9logs/setup.log 2>&1
grep -q SETUP_OK /workspace/p9logs/setup.log || exit 1
cd /workspace && python /workspace/p9/scripts/p9_runner.py "/workspace/p9/scripts/queue_${P9_MODE}.json" >> /workspace/p9logs/setup.log 2>&1
