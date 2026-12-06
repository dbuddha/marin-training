import json, os, sys, urllib.request
mode, gpu, hard, dl, workers, mem = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
ngpu = int(sys.argv[7]) if len(sys.argv) > 7 else 1
disk = int(sys.argv[8]) if len(sys.argv) > 8 else 150
hf = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
boot = ("pip install -q huggingface_hub hf_transfer 2>/dev/null || pip install -q --break-system-packages huggingface_hub hf_transfer; "
        "python -c \"from huggingface_hub import snapshot_download; snapshot_download('dbuddha/marin-p9-work', repo_type='dataset', allow_patterns=['scripts/*'], local_dir='/workspace/p9')\" "
        "&& bash /workspace/p9/scripts/run_p9.sh; runpodctl remove pod $RUNPOD_POD_ID")
env = {"HF_TOKEN": hf, "P9_MODE": mode, "P9_HARD_SEC": str(hard), "P9_DEADLINE_SEC": str(dl), "P9_WORKERS": workers, "P9_MEM": mem, "P9_GPUS": str(ngpu), "P9_ONE": os.environ.get("P9_ONE", ""), "P9_CLAIM": os.environ.get("P9_CLAIM", ""), "P9_DELAY": os.environ.get("P9_DELAY", "0"), "P9_PROCS": os.environ.get("P9_PROCS", "1"), "P9_REF_MEM": os.environ.get("P9_REF_MEM", "")}
inp = {"cloudType": "SECURE", "gpuCount": ngpu, "volumeInGb": 0, "containerDiskInGb": disk, "minVcpuCount": 8 * ngpu, "minMemoryInGb": 60 * ngpu,
       "gpuTypeId": gpu, "name": f"marin-p9-{mode}", "imageName": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
       "dockerArgs": f"bash -c {json.dumps(boot)}", "env": [{"key": k, "value": v} for k, v in env.items()]}
q = {"query": "mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) { id costPerHr machineId } }", "variables": {"input": inp}}
req = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps(q).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}"})
r = json.loads(urllib.request.urlopen(req).read())
print(json.dumps(r))
