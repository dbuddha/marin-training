import copy
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
M = 1.05
GS = "gs://marin-us-east5/"
ALLOWED = ("data.components.", "data.cache_dir", "data.target_budget", "trainer.tracker", "trainer.checkpointer", "trainer.profiler",
           "trainer.xla_dump_upload", "trainer.distributed", "trainer.per_device_parallelism", "trainer.per_device_eval_parallelism",
           "trainer.mp", "trainer.log_jaxprs", "trainer.log_xla_hlo", "trainer.id", "model.attn_backend", "model.type", "model.rope.type",
           "optimizer.type", "hf_save_path", "trainer.progress_watchdog", "trainer.require_accelerator")


def typed(comp, local, child=False):
    if "components" in comp:
        kids = {k: typed(v, local, True) for k, v in comp["components"].items()}
        return {"type": "hierarchical_cached", "components": kids, "train_weights": comp["train_weights"],
                "token_counts": comp.get("token_counts"), "tags": comp.get("tags")}
    c = {k: v for k, v in comp.items() if k != "source"}
    if not child:
        c["type"] = "cached"
    c["cache_dir"] = local(comp["cache_dir"])
    c["format"] = {"type": "text", **comp["format"]}
    if comp.get("source") is not None:
        s = dict(comp["source"])
        s["type"] = "url"
        s["cache_dir"] = local(s["cache_dir"])
        s["format"] = {"type": "text", **s["format"]}
        c["source"] = s
    return c


def build(w, root, out, *, gpus, eval_only=False, counts=None):
    """w: W&B config. root: local cache root. counts: our token counts per hierarchical child."""
    c = copy.deepcopy(w)
    local = lambda p: p.replace(GS, root.rstrip("/") + "/") if isinstance(p, str) else p
    c["data"]["components"] = {k: typed(v, local) for k, v in w["data"]["components"].items()}
    for k, v in c["data"]["components"].items():
        if v["type"] == "hierarchical_cached":
            pos = [n for n, x in v["train_weights"].items() if x > 0]
            v["token_counts"] = {n: (counts or {}).get(f"{k}/{n}", 0) if n in pos else 0 for n in v["components"]}
    c["data"]["target_budget"] = round(M * w["data"]["experiment_budget"])
    c["data"]["cache_dir"] = None
    c["model"]["type"] = "qwen3"
    c["model"]["attn_backend"] = "jax_flash"
    c["model"]["rope"] = {"type": "llama3", **w["model"]["rope"]}
    c["optimizer"]["type"] = "adamH"
    t = c["trainer"]
    t["mp"] = "p=f32,c=bfloat16,o=bfloat16"
    t["tracker"] = {"type": "json_logger"}
    t["checkpointer"] = {**t["checkpointer"], "base_path": f"{out}/ckpt", "temporary_base_path": f"{out}/ckpt_tmp"}
    if "upload" in t["profiler"]:
        t["profiler"]["upload"] = {**t["profiler"]["upload"], "enabled": False}
    if "xla_dump_upload" in t:
        t["xla_dump_upload"] = {"enabled": False}
    t["distributed"] = {"initialize_jax_distributed": False}
    t["per_device_parallelism"] = w["trainer"]["train_batch_size"] // gpus
    t["per_device_eval_parallelism"] = 128 // gpus
    t["log_jaxprs"] = False
    t["log_xla_hlo"] = False
    t["id"] = f"p23-{w['trainer']['id']}"
    c["hf_save_path"] = None
    if eval_only:
        unc = {k: v for k, v in c["data"]["components"].items() if k.startswith("uncheatable_eval/")}
        c["data"]["components"] = unc
        c["data"]["train_weights"] = {k: 1.0 for k in unc}
        for k in ("experiment_budget", "target_budget"):
            c["data"][k] = None
    return c


def flat(x, p=""):
    if isinstance(x, dict):
        o = {}
        for k, v in x.items():
            o.update(flat(v, f"{p}.{k}" if p else k))
        return o
    if isinstance(x, list) and x and isinstance(x[0], (list, dict)):
        o = {}
        for i, v in enumerate(x):
            o.update(flat(v, f"{p}[{i}]"))
        return o
    return {p: x}


def diff(w, c):
    a, b = flat(w), flat(c)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
    bad = [k for k in changed if not k.startswith(ALLOWED)
           and not (k.startswith("data.components.") and (k.endswith(("cache_dir", ".type", "token_counts")) or ".token_counts." in k))]
    comp = [k for k in changed if k.startswith("data.components.") and not k.endswith(("cache_dir", ".type")) and ".token_counts." not in k
            and not k.endswith(("format.type",))]
    return changed, bad, comp


if __name__ == "__main__":
    g = sys.argv[1]
    w = json.loads((D / f"cfg_{g}.json").read_text())
    c = build(w, "/workspace/p23/caches", "/workspace/p23/out", gpus=8)
    changed, bad, comp = diff(w, c)
    print(f"{g}: {len(changed)} leaf fields changed; outside the allowed list: {bad}; component fields other than paths, types, counts: {comp}")
    for k in changed:
        if not k.startswith("data.components."):
            print("  ", k, "|", json.dumps(flat(w).get(k, "<absent>"))[:80], "->", json.dumps(flat(c).get(k, "<absent>"))[:80])
