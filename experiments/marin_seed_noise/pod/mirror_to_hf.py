import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/root/hf")
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import HfApi, snapshot_download

SWARMS = [
    ("llama_160m_1p2b", "mariner-llama-160m"),
    ("llama_200m_6b", "mariner-llama-200m"),
    ("qwen3_360m_1p6b", "mariner-qwen3-360m"),
]

README_REPEATS = """---
license: apache-2.0
---

# Mirror of MARINER Swarm Proportional Repeats (30 checkpoints)

Upstream source:
- `Calvin-Xu/mariner-swarm-llama-160m-1p2b` (`proportional_repeat_00`..`09`)
- `Calvin-Xu/mariner-swarm-llama-200m-6b` (`proportional_repeat_00`..`09`)
- `Calvin-Xu/mariner-swarm-qwen3-360m-1p6b` (`proportional_repeat_00`..`09`)

Exact pinned upstream commit SHAs are recorded in `manifest_pins.json`.
Licensed under Apache-2.0, preserving full upstream attribution to Pinlin (Calvin) Xu, Suhas Kotha, Kaiyue Wen, William Held, Percy Liang, and the Marin community.
"""


def mirror_calvin_repeats():
    pins = json.loads(Path("/workspace/manifest_pins.json").read_text())
    api = HfApi(token=os.environ.get("HF_TOKEN") or Path("/root/hf/token").read_text().strip())
    user = api.whoami()["name"]
    repo_id = f"{user}/mariner-swarm-repeats"
    api.create_repo(repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_file(path_or_fileobj=README_REPEATS.encode(), path_in_repo="README.md", repo_id=repo_id, repo_type="model")
    api.upload_file(path_or_fileobj="/workspace/manifest_pins.json", path_in_repo="manifest_pins.json", repo_id=repo_id, repo_type="model")

    for swarm_tag, pin_key in SWARMS:
        src_repo = pins[pin_key]["repo"]
        sha = pins[pin_key]["sha"]
        local_dir = Path(f"/root/mirror/{swarm_tag}")
        snapshot_download(
            repo_id=src_repo,
            revision=sha,
            allow_patterns=["proportional_repeat_*/*", "runs.csv", "README.md"],
            local_dir=str(local_dir),
        )
        api.upload_folder(
            folder_path=str(local_dir),
            path_in_repo=swarm_tag,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Mirror 10 repeats from {src_repo}@{sha[:10]} (Apache-2.0)",
        )
        shutil.rmtree(local_dir, ignore_errors=True)
        print(f"MIRRORED {swarm_tag} -> https://huggingface.co/{repo_id}", flush=True)


def upload_eval_outputs(folder, subdir):
    api = HfApi(token=os.environ.get("HF_TOKEN") or Path("/root/hf/token").read_text().strip())
    user = api.whoami()["name"]
    repo_id = f"{user}/marin-seed-noise-evals"
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=folder,
        path_in_repo=subdir,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Upload compact per-question eval outputs ({subdir})",
    )
    print(f"UPLOADED {folder} -> https://huggingface.co/datasets/{repo_id}/tree/main/{subdir}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "calvin_repeats":
        mirror_calvin_repeats()
    elif sys.argv[1] == "upload_evals":
        upload_eval_outputs(sys.argv[2], sys.argv[3])
