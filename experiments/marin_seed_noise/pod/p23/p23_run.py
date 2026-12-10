import json
import sys
from pathlib import Path

import draccus
import levanter.config  # noqa: F401
from huggingface_hub import snapshot_download

from build_cfg import build

D = Path(__file__).resolve().parent
HF_REPO, HF_REV = "Calvin-Xu/mariner-swarm-qwen3-360m-1p6b", "978e52e5046d548d9905dec7c7030c68b594254d"
KEEP = ("eval/uncheatable_eval/", "eval/bpb_schema_version", "eval/loss", "train/loss")


def evaluate(g, sub, root, out, per_dev):
    from levanter.main import eval_lm
    w = json.loads((D / f"cfg_{g}.json").read_text())
    c = build(w, root, out, gpus=1, eval_only=True)
    c["trainer"]["per_device_eval_parallelism"] = per_dev
    c["trainer"]["tracker"] = {"type": "json_file", "output_path": out}
    ck = snapshot_download(HF_REPO, revision=HF_REV, allow_patterns=[f"{sub}/*"], local_dir=str(Path(root).parent / "hf"))
    cfg = draccus.decode(eval_lm.EvalLmConfig, {"hf_checkpoint": f"{ck}/{sub}", "trainer": c["trainer"], "data": c["data"],
                                                 "model": c["model"], "max_eval_length": w["train_seq_len"]})
    eval_lm.main(cfg)


def train(g, root, out, counts):
    from levanter.main import train_lm
    w = json.loads((D / f"cfg_{g}.json").read_text())
    c = build(w, root, out, gpus=8, counts=json.loads(Path(counts).read_text()))
    c["trainer"]["tracker"] = [{"type": "json_logger"}, {"type": "json_file", "output_path": out}]
    Path(out, "config_used.json").write_text(json.dumps(c, indent=1, sort_keys=True))
    train_lm.main(draccus.decode(train_lm.TrainLmConfig, c))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "eval":
        evaluate(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]))
    else:
        train(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    r = json.loads(Path(sys.argv[5] if mode == "eval" else sys.argv[4], "eval_results.json").read_text())
    print(json.dumps({k: v for k, v in r.items() if k.startswith(KEEP)}, indent=1, sort_keys=True))
