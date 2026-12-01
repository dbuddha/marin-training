#!/bin/bash
set -euo pipefail
mkdir -p /workspace/{out_delphi,out_calvin,logs,scripts}
export HF_HOME=/root/hf
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

# Install uv if missing
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# Env 1: Marin pinned lm-eval fork (for Delphi)
if [ ! -d /opt/venv_delphi ]; then
  uv venv /opt/venv_delphi --python 3.12 --system-site-packages || uv venv /opt/venv_delphi --python 3.11 --system-site-packages
  uv pip install --python /opt/venv_delphi/bin/python \
    "git+https://github.com/stanford-crfm/lm-evaluation-harness.git@d5e3391f22cde186c827674d5c3ec7c5f4fe0cab" \
    "huggingface_hub>=0.26" hf_transfer "datasets==3.6.0" "transformers==4.57.6" accelerate sentencepiece protobuf
fi

# Env 2: Calvin pinned allenai/OLMo-Eval@b0cb464f (for Mariner 30 repeats)
if [ ! -d /opt/olmo-eval ]; then
  git clone https://github.com/allenai/OLMo-Eval.git /opt/olmo-eval
  git -C /opt/olmo-eval checkout b0cb464f19dbe0cbcfddd8d19afab9cc8257d99c
  cd /opt/olmo-eval && uv sync --frozen --extra hf
fi

echo "SETUP_OK"
