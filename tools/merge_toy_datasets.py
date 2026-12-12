"""Merge two local LeRobot datasets (toy_v1 + toy_aligned_v1) into one, then sanity-check it.

Group 10 (G10) helper script, added 2026-12-12.

WHY THIS EXISTS
---------------
Our "after feedback" ACT model (act_toy_after) was trained on toy_aligned_v1 ONLY, i.e. the
feedback data *replaced* the original data instead of being *added* to it. The 2x2 evaluation
showed each model succeeds only on its own training distribution (0/20 on the other one), so the
natural follow-up is to train on the union of both datasets and check whether adding the feedback
data keeps the original skill.

WHY NOT `lerobot-edit-dataset --operation.type=merge`
-----------------------------------------------------
In lerobot's scripts/lerobot_edit_dataset.py, handle_merge() loads every source dataset with the
SAME `root` (`LeRobotDataset(repo_id, root=cfg.root)`). With our layout each dataset lives in its
own folder (datasets/ethan_local/<name>), so a single root cannot point at both. Our first merge
attempt (datasets/ethan_local/toy_merged, 12/11) ended up with metadata for 114 episodes but videos
for only the first 54, and training crashed with "Episode index 54 out of range". Here we build
each source dataset with its own root and call lerobot's merge_datasets() directly.

The old toy_merged folder is left untouched; the output goes to a NEW folder (toy_merged_v2).

Usage (from the repo root):
    .venv/bin/python tools/merge_toy_datasets.py
"""

from pathlib import Path

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = Path("datasets/ethan_local")
SOURCES = ["toy_v1", "toy_aligned_v1"]  # order matters: toy_v1 episodes become 0..53, aligned 54..113
OUT_NAME = "toy_merged_v2"


def main() -> None:
    out_dir = ROOT / OUT_NAME
    if out_dir.exists():
        # Refuse to overwrite: a half-written folder from a crashed run should be inspected by hand.
        raise SystemExit(f"{out_dir} already exists; delete it yourself if you really want to rebuild.")

    # Each source gets its OWN root -- this is the fix for the bug described above.
    sources = [LeRobotDataset(f"ethan_local/{n}", root=ROOT / n) for n in SOURCES]
    for n, ds in zip(SOURCES, sources):
        print(f"source {n}: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames")

    merged = merge_datasets(sources, output_repo_id=f"ethan_local/{OUT_NAME}", output_dir=out_dir)

    # ---- sanity checks (fail loudly instead of letting training crash an hour later) ----
    exp_eps = sum(ds.meta.total_episodes for ds in sources)
    exp_frames = sum(ds.meta.total_frames for ds in sources)
    reloaded = LeRobotDataset(f"ethan_local/{OUT_NAME}", root=out_dir)
    print(f"merged: {reloaded.meta.total_episodes} episodes, {reloaded.meta.total_frames} frames")
    assert reloaded.meta.total_episodes == exp_eps, "episode count mismatch"
    assert reloaded.meta.total_frames == exp_frames, "frame count mismatch"

    # Every episode must resolve to an existing video file for every camera. This is exactly the
    # check the old toy_merged would have failed (episode 54 had no video entry).
    for ep in range(reloaded.meta.total_episodes):
        for key in reloaded.meta.video_keys:
            p = reloaded.root / reloaded.meta.get_video_file_path(ep, key)
            assert p.is_file(), f"missing video for episode {ep}, camera {key}: {p}"

    # Decode one frame from the very first and very last episode (one from each source dataset).
    for ep in (0, exp_eps - 1):
        start = reloaded.meta.episodes[ep]["dataset_from_index"]
        item = reloaded[start]
        shapes = {k: tuple(v.shape) for k, v in item.items() if k in reloaded.meta.video_keys}
        print(f"episode {ep} first frame decoded OK: {shapes}")
    print("all checks passed")


if __name__ == "__main__":
    main()
