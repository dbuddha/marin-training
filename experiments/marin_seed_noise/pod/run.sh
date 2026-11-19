#!/bin/bash
set -u
cd /workspace
mkdir -p out logs
export HF_HOME=/root/hf HF_HUB_ENABLE_HF_TRANSFER=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false

eval_one() {
  name=$1 repo=$2 rev=$3 tasks=$4 shots=$5
  [ -f out/$name.json.gz ] && return
  dir=/root/m/$(basename $repo)
  [ -d $dir ] || python -c "from huggingface_hub import snapshot_download as s; s('$repo', revision='$rev', local_dir='$dir')" < /dev/null >> logs/$name.log 2>&1
  start=$(date +%s)
  lm_eval --model hf --model_args pretrained=$dir,dtype=bfloat16 --tasks $tasks --include_path /workspace/tasks \
    $shots --batch_size auto --log_samples --output_path out/$name < /dev/null >> logs/$name.log 2>&1
  echo "$name seconds $(( $(date +%s) - start ))" >> logs/timing.log
  python compact.py out/$name out/$name.json.gz < /dev/null >> logs/$name.log 2>&1
}

phase() {
  p=$1 tasks=$2 shots=$3
  while read -r tag repo rev; do
    eval_one "$p-$tag" "$repo" "$rev" "$tasks" "$shots"
    [ "$p" = p1 ] && [ "$tag" = 1e21-default ] && eval_one "$p-$tag-repeat" "$repo" "$rev" "$tasks" "$shots"
    rm -rf /root/m/$(basename $repo)
  done < models.txt
}

phase p1 mmlu_sl_verb,logprob_gsm8k_5shot,logprob_humaneval_10shot ""
[ -f phase2.on ] && phase p2 mmlu_sl_verb "--num_fewshot 5"
touch out/ALL_DONE
