"""Upload a local LeRobot dataset or a trained checkpoint to the Hugging Face Hub (public).

Group 10 (G10) helper script, added 2026-12-12. The report (spec section 6.3, item 7) needs public
links to the datasets and to the best checkpoint; datasets/checkpoints must NOT go into git.

Why not LeRobotDataset.push_to_hub(): it pushes to the dataset's own repo_id, and our local copies
use the placeholder namespace "ethan_local/...". Here we choose the Hub repo name explicitly.

Two details that matter for datasets:
  * Only data/, meta/ and videos/ are uploaded. images/ is an empty leftover from recording.
  * LeRobot v3 resolves Hub datasets by a git tag equal to meta/info.json "codebase_version"
    (e.g. "v3.0"). Without that tag, LeRobotDataset("<user>/<name>") and the online dataset
    visualizer cannot load the repo, so we create it after uploading.

Usage (from the repo root; needs `hf auth login` first):
    .venv/bin/python tools/upload_hf.py dataset datasets/ethan_local/toy_v1 ethan0912/G10_toy_v1
    .venv/bin/python tools/upload_hf.py model outputs/train/<run>/checkpoints/last/pretrained_model ethan0912/G10_<run>
"""

import json
import sys
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    kind, local, repo_id = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    assert kind in ("dataset", "model"), "first argument must be 'dataset' or 'model'"
    assert local.is_dir(), f"{local} is not a folder"
    api = HfApi()
    api.create_repo(repo_id, repo_type=kind, private=False, exist_ok=True)

    if kind == "dataset":
        version = json.loads((local / "meta" / "info.json").read_text())["codebase_version"]
        api.upload_large_folder(
            repo_id=repo_id, repo_type="dataset", folder_path=local,
            allow_patterns=["data/**", "meta/**", "videos/**"],
        )
        # Tag the uploaded revision so LeRobot can resolve it (see module docstring).
        existing = {t.name for t in api.list_repo_refs(repo_id, repo_type="dataset").tags}
        if version not in existing:
            api.create_tag(repo_id, tag=version, repo_type="dataset")
    else:
        # A pretrained_model folder: config.json, model.safetensors, train_config.json, processor files.
        api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=local)

    print(f"done: https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo_id}")


if __name__ == "__main__":
    main()
