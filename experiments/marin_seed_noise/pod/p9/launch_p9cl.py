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
P9 = D
W, GPU, IMAGE = "dbuddha/marin-p9-work", "NVIDIA H100 80GB HBM3", "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
CLOUD = os.environ.get("P9CL_CLOUD", "COMMUNITY")
RATE = {"COMMUNITY": 2.69, "SECURE": 4.39}[CLOUD]
CAP = float(os.environ.get("P9CL_CAP", "160"))
HARD, GAP = int(os.environ.get("P9CL_HARD_SEC", "23400")), 300
HF = os.environ.get("HF_P9_TOKEN") or sys.exit("set HF_P9_TOKEN to a write token for dbuddha/marin-p9-work")
LOG = D / "pods_log_p9cl.txt"
spent = float(sys.argv[1])
pods = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(6))


def gql(q, v=None):
    req = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps({"query": q, "variables": v or {}}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}"})
    return json.loads(urllib.request.urlopen(req).read())


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for f in ["p9_runner.py", "p9_fast.py", "run_p9.sh"]:
    assert sha(P9 / f) == sha(hf_hub_download(W, f"scripts/{f}", repo_type="dataset", force_download=True, token=HF)), f
api = HfApi(token=HF)
fs = api.list_repo_files(W, repo_type="dataset")
logged = {l.split()[0]: float(l.split("wmax $")[1].split()[0]) for l in (LOG.read_text().splitlines() if LOG.exists() else []) if "wmax $" in l}
if not logged:
    assert not [f for f in fs if f.startswith(("claims/p9cl/", "outputs/p9cl_"))], "work repo already has p9cl claims or outputs"
assert not [f for f in fs for j in pods if f.startswith(f"outputs/p9cl_{j}/")], "requested pod index already has outputs"
running = [p for p in gql("query { myself { pods { id name } } }")["data"]["myself"]["pods"] if p["name"].startswith("marin-p9cl")]
worst = spent + sum(logged.get(p["id"], (HARD + 300) / 3600 * RATE) for p in running) + len(pods) * (HARD + 300) / 3600 * RATE
print(f"spent {spent:.2f}, running p9cl pods {len(running)}, new {len(pods)}, worst case ${worst:.2f} against cap ${CAP:.0f}")
assert worst <= CAP, "cap"
for j in pods:
    api.upload_file(path_or_fileobj=str(D / "queue_llama_deletions.json"), path_in_repo=f"scripts/queue_p9cl_{j}.json",
                    repo_id=W, repo_type="dataset", commit_message=f"p9cl queue {j}")
boot = ("pip install -q huggingface_hub hf_transfer 2>/dev/null || pip install -q --break-system-packages huggingface_hub hf_transfer; "
        f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{W}', repo_type='dataset', allow_patterns=['scripts/*'], local_dir='/workspace/p9')\" "
        "&& bash /workspace/p9/scripts/run_p9.sh; runpodctl remove pod $RUNPOD_POD_ID")
for n, j in enumerate(pods):
    if n:
        time.sleep(GAP)
    mode = f"p9cl_{j}"
    env = {"HF_TOKEN": HF, "P9_MODE": mode, "P9_HARD_SEC": str(HARD), "P9_DEADLINE_SEC": str(HARD - 1500), "P9_WORKERS": "1",
           "P9_MEM": "60", "P9_GPUS": "1", "P9_ONE": "1", "P9_CLAIM": "p9cl", "P9_DELAY": "0", "P9_PROCS": "1", "P9_REF_MEM": ""}
    inp = {"cloudType": CLOUD, "gpuCount": 1, "volumeInGb": 0, "containerDiskInGb": 150, "minVcpuCount": 8, "minMemoryInGb": 60,
           "gpuTypeId": GPU, "name": f"marin-p9cl-{j}", "imageName": IMAGE, "dockerArgs": f"bash -c {json.dumps(boot)}",
           "env": [{"key": k, "value": v} for k, v in env.items()]}
    r = gql("mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) { id costPerHr machineId } }",
            {"input": inp})
    pod = (r.get("data") or {}).get("podFindAndDeployOnDemand")
    if not pod:
        print(json.dumps(r))
        sys.exit(f"pod {j} not created; earlier pods keep running")
    if float(pod["costPerHr"]) > RATE + 0.01:
        gql(f'mutation {{ podTerminate(input: {{podId: "{pod["id"]}"}}) }}')
        sys.exit(f"pod {pod['id']} costs {pod['costPerHr']} per hour, above {RATE}; terminated")
    end = int(time.time()) + HARD + 300
    with open(LOG, "a") as f:
        f.write(f"{pod['id']} {mode} {CLOUD} 1xH100 rate {pod['costPerHr']} start {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                f"hard {HARD}s wmax ${(HARD + 300) / 3600 * float(pod['costPerHr']):.2f} watchdog to {end}\n")
    subprocess.Popen(["nohup", "bash", str(P9 / "watchdog.sh"), pod["id"], str(end)], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    print(pod["id"], mode, pod["costPerHr"], flush=True)
