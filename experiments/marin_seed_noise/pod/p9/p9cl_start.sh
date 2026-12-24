#!/bin/bash
# Start Part 9C-L job J on pod POD and keep pulling its outputs. Usage: p9cl_start.sh POD J END_EPOCH
set -u
POD=$1; J=$2; END=$3; D=$(cd "$(dirname "$0")" && pwd)
LOC=$D/../../local/p9cl/pod$J; mkdir -p "$LOC"
read -r IP PORT < <(cd "$D/.." && uv run python rp.py addr "$POD")
S="ssh -i $HOME/.ssh/runpod_marin_ed25519 -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=60 -p $PORT root@$IP"
echo "$POD $J $IP $PORT" > "$LOC/addr"
$S "mkdir -p /workspace/p9" && \
  scp -i ~/.ssh/runpod_marin_ed25519 -o StrictHostKeyChecking=accept-new -P "$PORT" \
    "$D/p9_runner.py" "$D/p9_fast.py" "$D/manifest_pins.json" "$D/queue_llama_deletions.json" "$D/p9cl_pod.sh" root@"$IP":/workspace/p9/ && \
  $S "nohup bash /workspace/p9/p9cl_pod.sh $J 5 23760 > /workspace/p9cl_job.log 2>&1 &"
nohup bash "$D/watchdog.sh" "$POD" "$END" > /dev/null 2>&1 &
while [ "$(date +%s)" -lt "$END" ]; do
  sleep 600
  rsync -a -e "${S% -p*} -p $PORT" root@"$IP":/workspace/p9out/ "$LOC/out/" 2>>"$LOC/pull.err"
  rsync -a -e "${S% -p*} -p $PORT" root@"$IP":/workspace/p9logs/ "$LOC/logs/" 2>>"$LOC/pull.err"
  grep -q JOB_DONE "$LOC/logs/shard_$J.log" 2>/dev/null && { echo "$(date -u) done" >> "$LOC/pull.err"; cd "$D/.." && uv run python rp.py rm "$POD" >> "$LOC/pull.err"; exit 0; }
done
