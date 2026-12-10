import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[1]))
from p24_analysis import FRESH, FRESH_SHA  # noqa: E402

NPOD, EST = 8, 1450
assert FRESH_SHA == "5215b8370cc1dcd2dc05244e2025b6ba3ad87acb24f076cf83211719cb0f0213"
(D / "runs.txt").write_text("\n".join(FRESH) + "\n")
items = [{"swarm": "llama_160m_1p2b", "label": k, "tasks": "RC", "ref": True, "est_sec": EST, "shard": 0} for k in FRESH]
for j in range(NPOD):
    sent = {"swarm": "llama_160m_1p2b", "label": "proportional_repeat_00", "tag": f"_sent{j}", "tasks": "RC", "ref": True,
            "est_sec": EST, "shard": 0}
    (D / f"queue_p24_l160_{j}.json").write_text(json.dumps([sent] + items) + "\n")
print(len(FRESH), "mixtures,", NPOD, "queues")
