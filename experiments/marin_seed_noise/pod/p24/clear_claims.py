import json
import sys
from pathlib import Path

from huggingface_hub import CommitOperationDelete, HfApi, hf_hub_download

# usage: clear_claims.py held J... | stalled J... | after
W, N_INST = "dbuddha/marin-p9-work", 68830
D = Path(__file__).resolve().parent
TMP = D.parents[3] / "local/p24/claims"
mode, pods = sys.argv[1], sys.argv[2:]
fresh = set((D / "runs.txt").read_text().split())
api = HfApi()
fs = api.list_repo_files(W, repo_type="dataset")
claims = {f: f.split("__")[-1] for f in fs if f.startswith("claims/p24/") and f.split("__")[-1] in fresh}
owner = lambda f: Path(hf_hub_download(W, f, repo_type="dataset", local_dir=TMP, force_download=True)).read_text().split()[0]
if mode == "held":
    drop = [f for f in claims if owner(f) in {f"p24_l160_{j}" for j in pods}]
elif mode == "stalled":
    drop = []
    for j in pods:
        out = {f.split("/")[-1].removesuffix(".json.gz") for f in fs if f.startswith(f"outputs/p24_l160_{j}/llama_160m_1p2b/")}
        drop += [f for f, k in claims.items() if k not in out and owner(f) == f"p24_l160_{j}"]
elif mode == "after":
    units = json.loads((D.parents[1] / "results/p24_units.json").read_text())
    ok = {k.split("/")[1] for k, v in units.items()
          if sum(u[3] for u in v["units"].values()) == N_INST and v.get("scorer") == "official"}
    drop = [f for f, k in claims.items() if k not in ok]
else:
    sys.exit("mode must be held, stalled or after")
if drop:
    api.create_commit(W, repo_type="dataset", operations=[CommitOperationDelete(f) for f in drop], commit_message=f"p24 clear claims {mode}")
print(mode, pods, len(claims), "claims,", len(drop), "cleared:", sorted(claims[f] for f in drop))
