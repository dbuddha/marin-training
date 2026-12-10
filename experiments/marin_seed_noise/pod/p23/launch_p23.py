import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

D = Path(__file__).resolve().parent
P9 = D.parent / "p9"
W, GPU, IMAGE = "dbuddha/marin-p9-work", "NVIDIA H100 80GB HBM3", "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
RATE, CAP = 4.39, 60.0
FILES = ["run_p23.sh", "p23_prep.py", "p23_run.py", "build_cfg.py", "score_p23.py", "ref_p23.json", "partitions.json",
         "cfg_C.json", "cfg_P.json", "cfg_E.json"]
LOG = D / "pods_log.txt"
mode, spent = sys.argv[1], float(sys.argv[2])
rerun = "--infra-rerun" in sys.argv
arm = os.environ.get("P23_ARM", "C")
assert mode in ("E", "R") and arm in ("C", "P"), "usage: launch_p23.py E|R SPENT_USD [--infra-rerun]"
assert os.environ.get("P23_UNATTENDED") == "deepak-2026-12-10", "Amendment 23.A: set P23_UNATTENDED=deepak-2026-12-10"
part = (D.parents[1] / "protocol.md").read_text().split("## Part 23:")[1].split("\n## Part ")[0]
assert "\nDeviations approved by Deepak on 20" in part, "Part 23 deviations are not approved"
assert not subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(D.parents[1] / "protocol.md")], cwd=D).returncode, "protocol.md not committed"
gpus, hard = (1, 5400) if mode == "E" else (8, 4500)
prior = [l for l in (LOG.read_text().splitlines() if LOG.exists() else []) if f" mode {mode} " in l]
assert len(prior) == 0 or (len(prior) == 1 and rerun), f"{len(prior)} earlier {mode} launches; one infra rerun allowed, never a rescue"
worst = spent + (hard + 300) / 3600 * RATE * gpus
print(f"spent {spent:.2f}, this pod worst case {worst - spent:.2f}, total {worst:.2f} against cap {CAP:.0f}")
assert worst <= CAP, "cap"
if mode == "R":
    hf_hub_download(W, "outputs/p23/caches_counts.json", repo_type="dataset", force_download=True)
    e1 = json.loads(Path(hf_hub_download(W, "outputs/p23/E/out/E1_score.json", repo_type="dataset", force_download=True)).read_text())
    assert e1["verdict"] == "PASS", "Gate E1 did not pass: Gate R is closed"


def gql(q, v=None):
    req = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps({"query": q, "variables": v or {}}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}"})
    return json.loads(urllib.request.urlopen(req).read())


api = HfApi()
for f in FILES:
    api.upload_file(path_or_fileobj=str(D / f), path_in_repo=f"scripts/p23/{f}", repo_id=W, repo_type="dataset", commit_message=f"p23 {f}")
    got = hf_hub_download(W, f"scripts/p23/{f}", repo_type="dataset", force_download=True)
    assert hashlib.sha256(Path(got).read_bytes()).digest() == hashlib.sha256((D / f).read_bytes()).digest(), f
hf = open(os.path.expanduser("~/.p28_hf_token")).read().strip()
boot = ("pip install -q huggingface_hub hf_transfer 2>/dev/null || pip install -q --break-system-packages huggingface_hub hf_transfer; "
        f"python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('{W}', repo_type='dataset', allow_patterns=['scripts/p23/*'], local_dir='/workspace/p23')\" "
        "&& bash /workspace/p23/scripts/p23/run_p23.sh; runpodctl remove pod $RUNPOD_POD_ID")
tag = mode if mode == "E" else f"R{arm}"
env = {"HF_TOKEN": hf, "P23_MODE": mode, "P23_ARM": arm, "P23_PREP": "1", "P23_HARD_SEC": str(hard), "P23_TAG": tag}
inp = {"cloudType": "SECURE", "gpuCount": gpus, "volumeInGb": 0, "containerDiskInGb": 200, "minVcpuCount": 16 if gpus == 1 else 64,
       "minMemoryInGb": 60 if gpus == 1 else 400, "gpuTypeId": GPU, "name": f"marin-p23-{tag}", "imageName": IMAGE,
       "dockerArgs": f"bash -c {json.dumps(boot)}", "env": [{"key": k, "value": v} for k, v in env.items()]}
r = gql("mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) { id costPerHr machineId } }", {"input": inp})
pod = (r.get("data") or {}).get("podFindAndDeployOnDemand")
if not pod:
    sys.exit(f"pod not created: {json.dumps(r)}")
if float(pod["costPerHr"]) > RATE * gpus + 0.01:
    gql(f'mutation {{ podTerminate(input: {{podId: "{pod["id"]}"}}) }}')
    sys.exit(f"pod {pod['id']} costs {pod['costPerHr']} per hour, above {RATE * gpus:.2f}; terminated")
end = int(time.time()) + hard + 300
with open(LOG, "a") as f:
    f.write(f"{pod['id']} mode {mode} arm {arm} {gpus}xH100 rate {pod['costPerHr']} start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
            f"hard {hard}s watchdog to {end} rerun {rerun}\n")
subprocess.Popen(["nohup", "bash", str(P9 / "watchdog.sh"), pod["id"], str(end)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                 start_new_session=True)
print(pod["id"], tag, pod["costPerHr"], "hard stop", hard, "s; watchdog terminates at", end)
