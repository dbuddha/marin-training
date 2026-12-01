import json
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

HERE = Path(__file__).resolve().parent

REPOS = [
    ("model", "3e18-default", "marin-community/delphi-3e18-447Mparams-1.2Btokens"),
    ("model", "3e18-seed42", "rohithck/delphi-3e18-447Mparams-1.2Btokens-seed42"),
    ("model", "3e18-seed62746", "rohithck/delphi-3e18-447Mparams-1.2Btokens-seed62746"),
    ("model", "9e18-default", "marin-community/delphi-9e18-550Mparams-2.9Btokens"),
    ("model", "9e18-seed42", "rohithck/delphi-9e18-550Mparams-2.9Btokens-seed42"),
    ("model", "9e18-seed62746", "rohithck/delphi-9e18-550Mparams-2.9Btokens-seed62746"),
    ("model", "2e19-default", "marin-community/delphi-2e19-837Mparams-3.6Btokens"),
    ("model", "2e19-seed42", "rohithck/delphi-2e19-837Mparams-3.6Btokens-seed42"),
    ("model", "2e19-seed62746", "rohithck/delphi-2e19-837Mparams-3.6Btokens-seed62746"),
    ("model", "3e19-default", "marin-community/delphi-3e19-998Mparams-5Btokens"),
    ("model", "3e19-seed42", "rohithck/delphi-3e19-998Mparams-5Btokens-seed42"),
    ("model", "3e19-seed62746", "rohithck/delphi-3e19-998Mparams-5Btokens-seed62746"),
    ("model", "5e19-default", "rohithck/delphi-5e19-1.2Bparams-7.4Btokens"),
    ("model", "5e19-seed42", "rohithck/delphi-5e19-1.2Bparams-7.4Btokens-seed42"),
    ("model", "5e19-seed62746", "rohithck/delphi-5e19-1.2Bparams-7.4Btokens-seed62746"),
    ("model", "9e19-default", "marin-community/delphi-9e19-1.4Bparams-10.6Btokens"),
    ("model", "9e19-seed42", "rohithck/delphi-9e19-1.4Bparams-10.6Btokens-seed42"),
    ("model", "9e19-seed62746", "rohithck/delphi-9e19-1.4Bparams-10.6Btokens-seed62746"),
    ("model", "2e20-default", "marin-community/delphi-2e20-1.9Bparams-14.8Btokens"),
    ("model", "2e20-seed42", "rohithck/delphi-2e20-1.9Bparams-14.8Btokens-seed42"),
    ("model", "2e20-seed62746", "rohithck/delphi-2e20-1.9Bparams-14.8Btokens-seed62746"),
    ("model", "3e20-default", "marin-community/delphi-3e20-2.5Bparams-18.6Btokens"),
    ("model", "3e20-seed42", "rohithck/delphi-3e20-2.5Bparams-18.6Btokens-seed42"),
    ("model", "3e20-seed62746", "rohithck/delphi-3e20-2.5Bparams-18.6Btokens-seed62746"),
    ("model", "6e20-default", "rohithck/delphi-6e20-2.9Bparams-29.9Btokens"),
    ("model", "6e20-seed42", "rohithck/delphi-6e20-2.9Bparams-29.9Btokens-seed42"),
    ("model", "6e20-seed62746", "rohithck/delphi-6e20-2.9Bparams-29.9Btokens-seed62746"),
    ("model", "1e21-default", "marin-community/delphi-1e21-3.4Bparams-46.3Btokens"),
    ("model", "1e21-seed42", "marin-community/delphi-1e21-3.4Bparams-46.3Btokens-seed42"),
    ("model", "1e21-seed62746", "marin-community/delphi-1e21-3.4Bparams-46.3Btokens-seed62746"),
    ("model", "1e22-default", "marin-community/delphi-1e22-9.7Bparams-160Btokens"),
    ("model", "1e22-seed42", "marin-community/delphi-1e22-9.7Bparams-160Btokens-seed42"),
    ("model", "1e22-seed62746", "marin-community/delphi-1e22-9.7Bparams-160Btokens-seed62746"),
    ("model", "mariner-llama-160m", "Calvin-Xu/mariner-swarm-llama-160m-1p2b"),
    ("model", "mariner-llama-200m", "Calvin-Xu/mariner-swarm-llama-200m-6b"),
    ("model", "mariner-qwen3-360m", "Calvin-Xu/mariner-swarm-qwen3-360m-1p6b"),
    ("dataset", "mariner-data", "Calvin-Xu/mariner-data"),
]


def main():
    pins = {}
    for kind, tag, repo in REPOS:
        ep = "models" if kind == "model" else "datasets"
        info = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/{ep}/{repo}").read())
        pins[tag] = {"kind": kind, "repo": repo, "sha": info["sha"]}
    out = HERE / "pod" / "manifest_pins.json"
    out.write_text(json.dumps(pins, indent=1))
    print(f"Pinned {len(pins)} repos to {out}")

    # Write models_delphi_small.txt (27 checkpoints from 3e18 to 6e20) for pod execution
    lines = []
    for kind, tag, repo in REPOS:
        if tag.startswith(("3e18", "9e18", "2e19", "3e19", "5e19", "9e19", "2e20", "3e20", "6e20")):
            lines.append(f"{tag} {repo} {pins[tag]['sha']}")
    (HERE / "pod" / "models_delphi_small.txt").write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} lines to pod/models_delphi_small.txt")

    # Mirror Calvin-Xu/mariner-data (35 MB, Apache-2.0) to dbuddha/mariner-data
    api = HfApi()
    user = api.whoami()["name"]
    target_ds = f"{user}/mariner-data"
    api.create_repo(target_ds, repo_type="dataset", exist_ok=True, private=False)
    local_md = HERE.parent / "marin_mixture_research" / "data" / "mariner-data"
    api.upload_folder(
        folder_path=str(local_md),
        repo_id=target_ds,
        repo_type="dataset",
        commit_message=f"Mirror Calvin-Xu/mariner-data@{pins['mariner-data']['sha'][:10]} (Apache-2.0, upstream attribution preserved)",
        ignore_patterns=[".git/*", ".cache/*"],
    )
    print(f"Mirrored mariner-data to https://huggingface.co/datasets/{target_ds}")


if __name__ == "__main__":
    main()
