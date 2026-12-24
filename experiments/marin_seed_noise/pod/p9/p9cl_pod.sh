#!/bin/bash
# Part 9C-L pod job over SSH. Usage: p9cl_pod.sh SHARD NSHARD DEADLINE_SEC
set -x
J=$1; N=$2; DL=$3
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_XET=1 PATH="$HOME/.local/bin:$PATH"
mkdir -p /workspace/p9logs /workspace/p9out
grep -q SETUP_OK /workspace/p9logs/setup.log 2>/dev/null || {
  nvidia-smi
  command -v rsync || (apt-get update -qq && apt-get install -y -qq rsync)
  command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
  git clone -q https://github.com/allenai/OLMo-Eval.git /opt/olmo-eval
  git -C /opt/olmo-eval checkout -q b0cb464f19dbe0cbcfddd8d19afab9cc8257d99c
  cd /opt/olmo-eval && uv sync --frozen --extra vllm --extra hf
  uv pip install --python /opt/olmo-eval/.venv/bin/python hf_transfer
  /opt/olmo-eval/.venv/bin/python -c "import vllm, olmo_eval, torch, transformers; print('vllm', vllm.__version__, torch.__version__, transformers.__version__)"
  echo SETUP_OK
} > /workspace/p9logs/setup.log 2>&1
grep -q SETUP_OK /workspace/p9logs/setup.log || exit 1
/opt/olmo-eval/.venv/bin/python -c "
import json; q = json.load(open('/workspace/p9/queue_llama_deletions.json'))
json.dump([x for i, x in enumerate(q) if i % $N == $J], open('/workspace/p9/queue_p9cl.json', 'w'))"
cd /workspace
P9_MODE=p9cl P9_NO_HUB=1 P9_CLAIM= P9_SHARD=$J P9_NSHARD=1 P9_DEADLINE_SEC=$DL P9_REF_PAR=1 \
  /opt/olmo-eval/.venv/bin/python /workspace/p9/p9_runner.py /workspace/p9/queue_p9cl.json >> /workspace/p9logs/shard_$J.log 2>&1
echo JOB_DONE >> /workspace/p9logs/shard_$J.log
