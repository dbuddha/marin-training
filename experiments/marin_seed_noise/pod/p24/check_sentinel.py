import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

SN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SN))
from p9_extract import extract  # noqa: E402
from p9_fidelity import compare  # noqa: E402

W, MAX_SEC = "dbuddha/marin-p9-work", 1750
TMP = SN.parents[1] / "local/p24/sentinel"
get = lambda f: hf_hub_download(W, f, repo_type="dataset", local_dir=TMP, force_download=True)
ref = get("outputs/main_llama_off4/llama_160m_1p2b/proportional_repeat_00.json.gz")
for j in sys.argv[1:]:
    new = get(f"outputs/p24_l160_{j}/llama_160m_1p2b/proportional_repeat_00_sent{j}.json.gz")
    sec = json.loads(Path(get(f"outputs/p24_l160_{j}/heartbeat_0.json")).read_text())["durations"][0]
    g = compare(ref, new)["gate"]
    n = sum(u[3] for u in extract(new)["units"].values())
    ok = (n == 68830 and g["G0_all_matched"] and g["G1_token_counts_identical"] and g["G2_instance_agreement"] >= 0.995
          and sec <= MAX_SEC)
    line = json.dumps({"pod": j, "instances": n, "G0": g["G0_all_matched"], "G1": g["G1_token_counts_identical"],
                       "G2": g["G2_instance_agreement"], "sec": sec, "pass": ok})
    print(line)
    with open(Path(__file__).resolve().parent / "sentinel_log.jsonl", "a") as f:
        f.write(line + "\n")
