#!/bin/bash
# env: HF_TOKEN P23_MODE (E|R) P23_ARM (C|P, R only) P23_PREP (1 to build train caches after E1 passes) P23_HARD_SEC P23_TAG
set -x
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 PATH="$HOME/.local/bin:$PATH" XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
W=dbuddha/marin-p9-work; S=/workspace/p23/scripts/p23; L=/workspace/p23/logs; O=/workspace/p23/out; C=/workspace/p23/caches
TAG=${P23_TAG:-$P23_MODE}
mkdir -p $L $O $C
up() {
  python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(folder_path='$L', path_in_repo='outputs/p23/$TAG/logs', repo_id='$W', repo_type='dataset')
api.upload_folder(folder_path='$O', path_in_repo='outputs/p23/$TAG/out', repo_id='$W', repo_type='dataset', ignore_patterns=['ckpt*/**'])
" >> $L/upload.log 2>&1
}
finish() { up; runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"; }
trap finish EXIT
(sleep "${P23_HARD_SEC:?}"; echo HARD_STOP >> $L/main.log; finish; kill -9 -1) &
(while sleep 300; do up; done) &

if [ "$P23_MODE" = E ] || [ "$P23_ARM" = P ]; then TREE=e68866d43; JAXV=0.10.0; else TREE=71147d1e9; JAXV=0.11.1; fi
NG=$([ "$P23_MODE" = E ] && echo 1 || echo 8)
{
  nvidia-smi
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
  git clone -q --filter=blob:none https://github.com/marin-community/marin.git /opt/marin && git -C /opt/marin checkout -q $TREE
  cd /opt/marin && uv sync --frozen --package marin-levanter --extra gpu --python 3.12
  if [ "$DRV" -lt 580 ]; then echo "driver $DRV < 580: jax[cuda12]"; uv pip install --python /opt/marin/.venv/bin/python "jax[cuda12]==$JAXV"; fi
  uv pip install --python /opt/marin/.venv/bin/python hf_transfer
  /opt/marin/.venv/bin/python -c "import jax; d = jax.devices(); print(jax.__version__, d); assert len(d) == $NG and d[0].platform == 'gpu'"
  echo "tree $(git -C /opt/marin rev-parse HEAD) driver $DRV"
  echo SETUP_OK
} > $L/setup.log 2>&1
grep -q SETUP_OK $L/setup.log || { echo SETUP_FAIL >> $L/main.log; exit 1; }
PY="/opt/marin/.venv/bin/python"
cd $S

if [ "$P23_MODE" = E ]; then
  $PY p23_prep.py unc cfg_E.json $C $O/unc_E.json > $L/unc_E.log 2>&1 || { echo UNC_FAIL >> $L/main.log; exit 1; }
  $PY p23_prep.py unc cfg_P.json $C $O/unc_P.json > $L/unc_P.log 2>&1 || { echo UNC_FAIL >> $L/main.log; exit 1; }
  for j in "E1 E baseline_proportional" "E2 P proportional_repeat_00"; do
    set -- $j
    $PY p23_run.py eval $2 $3 $C $O/$1 128 > $L/$1.log 2>&1
    if [ ! -f $O/$1/eval_results.json ] && grep -q RESOURCE_EXHAUSTED $L/$1.log; then
      echo "$1 OOM at eval batch 128 on one GPU; infra rerun at 64" >> $L/main.log
      $PY p23_run.py eval $2 $3 $C $O/$1 64 > $L/${1}_64.log 2>&1
    fi
    python3 score_p23.py $1 $O/$1/eval_results.json > $O/${1}_score.json 2>> $L/main.log
    echo "$1 $(grep -o '"verdict": "[A-Z_]*"' $O/${1}_score.json)" >> $L/main.log
  done
  up
  if [ "${P23_PREP:-0}" = 1 ] && grep -q '"verdict": "PASS"' $O/E1_score.json; then
    $PY p23_prep.py train cfg_C.json $C $O/counts.json /workspace/p23/work $(nproc) > $L/prep.log 2>&1 || { echo PREP_FAIL >> $L/main.log; exit 1; }
    rm -rf $C/uncheatable_eval $C/tokenized/uncheatable_eval
    python3 -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='$C', path_in_repo='outputs/p23/caches', repo_id='$W', repo_type='dataset', commit_message='p23 train caches')
HfApi().upload_file(path_or_fileobj='$O/counts.json', path_in_repo='outputs/p23/caches_counts.json', repo_id='$W', repo_type='dataset')
" >> $L/prep.log 2>&1 && echo PREP_OK >> $L/main.log
  fi
  exit 0
fi

python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('$W', repo_type='dataset', allow_patterns=['outputs/p23/caches/**', 'outputs/p23/caches_counts.json'], local_dir='/workspace/p23/dl')
" > $L/download.log 2>&1 || { echo DOWNLOAD_FAIL >> $L/main.log; exit 1; }
rm -rf $C && mv /workspace/p23/dl/outputs/p23/caches $C
$PY p23_prep.py unc cfg_$P23_ARM.json $C $O/unc.json > $L/unc.log 2>&1 || { echo UNC_FAIL >> $L/main.log; exit 1; }
$PY p23_run.py train $P23_ARM $C $O /workspace/p23/dl/outputs/p23/caches_counts.json > $L/train.log 2>&1
python3 score_p23.py $P23_ARM $O/eval_results.json $L/train.log > $O/R_score.json 2>> $L/main.log
echo "R-$P23_ARM $(grep -o '"verdict": "[A-Z_]*"' $O/R_score.json)" >> $L/main.log
