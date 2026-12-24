"""RunPod helper: SSH-only pods (no secrets in the pod), status and terminate."""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

KEY = Path(os.environ.get("RP_KEY", "~/.ssh/runpod_marin_ed25519")).expanduser()
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
RATE = {"COMMUNITY": 2.69, "SECURE": 4.39}


def gql(q, v=None):
    req = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps({"query": q, "variables": v or {}}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}"})
    return json.loads(urllib.request.urlopen(req).read())


def deploy(name, hard_sec, cloud="COMMUNITY", gpu="NVIDIA H100 80GB HBM3", ngpu=1, disk=150, vcpu=8, mem=60):
    boot = ("mkdir -p /root/.ssh && echo \"$PUBLIC_KEY\" > /root/.ssh/authorized_keys && chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys; "
            "command -v sshd >/dev/null || (apt-get update -qq && apt-get install -y -qq openssh-server); "
            "mkdir -p /run/sshd; ssh-keygen -A; /usr/sbin/sshd; "
            f"(sleep {hard_sec}; runpodctl remove pod $RUNPOD_POD_ID) & sleep infinity")
    inp = {"cloudType": cloud, "gpuCount": ngpu, "volumeInGb": 0, "containerDiskInGb": disk, "minVcpuCount": vcpu * max(ngpu, 1),
           "minMemoryInGb": mem * max(ngpu, 1), "gpuTypeId": gpu, "name": name, "imageName": IMAGE, "ports": "22/tcp",
           "supportPublicIp": True, "dockerArgs": f"bash -c {json.dumps(boot)}",
           "env": [{"key": "PUBLIC_KEY", "value": KEY.with_suffix(".pub").read_text().strip()}]}
    r = gql("mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) { id costPerHr machineId } }",
            {"input": inp})
    pod = (r.get("data") or {}).get("podFindAndDeployOnDemand")
    if not pod:
        sys.exit(json.dumps(r))
    if float(pod["costPerHr"]) > RATE[cloud] * ngpu + 0.01:
        terminate(pod["id"])
        sys.exit(f"{pod['id']} costs {pod['costPerHr']}/h, above {RATE[cloud] * ngpu}; terminated")
    return pod


def ssh_addr(pid, wait=900):
    t0 = time.time()
    while time.time() - t0 < wait:
        p = gql(f'query {{ pod(input: {{podId: "{pid}"}}) {{ id runtime {{ ports {{ ip isIpPublic privatePort publicPort }} }} }} }}')["data"]["pod"]
        for pt in ((p or {}).get("runtime") or {}).get("ports") or []:
            if pt["privatePort"] == 22 and pt["isIpPublic"]:
                return pt["ip"], pt["publicPort"]
        time.sleep(15)
    raise TimeoutError(pid)


def terminate(pid):
    return gql(f'mutation {{ podTerminate(input: {{podId: "{pid}"}}) }}')


def pods():
    return gql("query { myself { clientBalance currentSpendPerHr pods { id name costPerHr desiredStatus } } }")["data"]["myself"]


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "deploy":
        name, hard, cloud = sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "COMMUNITY"
        gpu = sys.argv[5] if len(sys.argv) > 5 else "NVIDIA H100 80GB HBM3"
        pod = deploy(name, hard, cloud, gpu)
        print(json.dumps({**pod, "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}), flush=True)
    elif cmd == "addr":
        print(*ssh_addr(sys.argv[2]))
    elif cmd == "rm":
        print(terminate(sys.argv[2]))
    elif cmd == "ls":
        print(json.dumps(pods(), indent=1))
