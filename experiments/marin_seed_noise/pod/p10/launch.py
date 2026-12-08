import json, os, sys, urllib.request
gpu = sys.argv[1] if len(sys.argv) > 1 else "NVIDIA H100 80GB HBM3"
hf = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
boot = ("pip install -q 'huggingface_hub<1' hf_transfer 2>/dev/null || pip install -q --break-system-packages 'huggingface_hub<1' hf_transfer; "
        "python -c \"from huggingface_hub import snapshot_download; snapshot_download('dbuddha/marin-p9-work', repo_type='dataset', allow_patterns=['scripts/p10/*'], local_dir='/workspace/p10')\" "
        "&& bash /workspace/p10/scripts/p10/run.sh; runpodctl remove pod $RUNPOD_POD_ID")
inp = {"cloudType": "SECURE", "gpuCount": 1, "volumeInGb": 0, "containerDiskInGb": 150, "minVcpuCount": 8, "minMemoryInGb": 60,
       "gpuTypeId": gpu, "name": "marin-p10-hinted", "imageName": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
       "dockerArgs": f"bash -c {json.dumps(boot)}", "env": [{"key": "HF_TOKEN", "value": hf}, {"key": "P10_REVERSE", "value": os.environ.get("P10_REVERSE", "")}, {"key": "P10_HARD_SEC", "value": os.environ.get("P10_HARD_SEC", "16200")}]}
q = {"query": "mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) { id costPerHr machineId } }", "variables": {"input": inp}}
req = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps(q).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}", "User-Agent": "curl/8"})
print(urllib.request.urlopen(req).read().decode())
