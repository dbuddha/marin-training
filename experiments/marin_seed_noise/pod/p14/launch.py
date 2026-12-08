import base64, json, os, sys, urllib.request
from pathlib import Path
size = sys.argv[1]
here = Path(__file__).resolve().parent
b64 = lambda p: base64.b64encode((here / p).read_bytes()).decode()
boot = "echo $P14_PY | base64 -d > /workspace/hinted_p14.py && echo $P14_SH | base64 -d > /workspace/run.sh && bash /workspace/run.sh; runpodctl remove pod $RUNPOD_POD_ID"
inp = {"cloudType": "SECURE", "gpuCount": 1, "volumeInGb": 0, "containerDiskInGb": 120, "minVcpuCount": 8, "minMemoryInGb": 60, "ports": "8000/http",
       "gpuTypeId": "NVIDIA H100 80GB HBM3", "name": f"marin-p14-{size}{os.environ.get('P14_TAG', '')}", "imageName": "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
       "dockerArgs": f"bash -c {json.dumps(boot)}",
       "env": [{"key": "P14_SIZE", "value": size}, {"key": "P14_RUNS", "value": os.environ.get("P14_RUNS", "")}, {"key": "P14_HARD_SEC", "value": "18000"}, {"key": "P14_PY", "value": b64("hinted_p14.py")}, {"key": "P14_SH", "value": b64("run.sh")}]}
q = {"query": "mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) { id costPerHr machineId } }", "variables": {"input": inp}}
req = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps(q).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}", "User-Agent": "curl/8"})
print(urllib.request.urlopen(req).read().decode())
