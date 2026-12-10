import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

SN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SN))
from p9_extract import extract  # noqa: E402

W, N_INST = "dbuddha/marin-p9-work", 68830
OUT = SN / "results/p24_units.json"
TMP = SN.parents[1] / "local/p24/pull"
held = tuple(f"outputs/p24_l160_{j}/" for j in sys.argv[1:])
res = json.loads(OUT.read_text()) if OUT.exists() else {}
complete = lambda r: sum(u[3] for u in r["units"].values()) == N_INST and r.get("scorer") == "official"
res = {k: v for k, v in res.items() if not v["source"].startswith(held)}
fs = sorted(f for f in HfApi().list_repo_files(W, repo_type="dataset") if f.startswith("outputs/p24_l160_")
            and f.endswith(".json.gz") and "/logs/" not in f and "_sent" not in f and not f.startswith(held))
seen = {v["source"] for v in res.values()}
dup = []
for f in fs:
    key = f"llama_160m_1p2b/{f.split('/')[-1].removesuffix('.json.gz')}"
    if f in seen or (key in res and complete(res[key])):
        dup += [f] if key in res and res[key]["source"] != f else []
        continue
    for k in range(5):
        try:
            p = hf_hub_download(W, f, repo_type="dataset", local_dir=TMP)
            break
        except Exception as e:
            print("retry", f, str(e)[:100], flush=True)
            time.sleep(60 * (k + 1))
    r = extract(p) | {"source": f}
    os.remove(p)
    if key not in res or complete(r):
        res[key] = r
OUT.write_text(json.dumps(res))
print(len(fs), "files,", len(res), "labels,", sum(map(complete, res.values())), "complete; other files for a label:", dup)
