"""Read-only acceptance checks for the merged dataset built by tools/merge_toy_datasets.py.

Group 10 (G10) helper script, added 2026-12-12 after a review round with Codex + Gemini.

WHY THIS EXISTS
---------------
merge_toy_datasets.py only checked counts, that video files exist, and decoded two frames. "The file
exists" does not prove an episode points at the RIGHT video segment or that the normalisation
statistics are right. ACT normalises state/action with MEAN_STD taken from meta/stats.json, so a
wrong merged mean/std would silently hurt training. This script checks, without writing anything:

  1. Indices: global `index` is 0..N-1, every episode has the expected length, `frame_index`
     restarts at 0 in every episode, episode ranges in meta match the parquet rows.
  2. Tasks: the merged task table has the same task strings as the sources (no duplicates).
  3. Statistics: mean/std/count of `action` and `observation.state` in meta/stats.json equal the
     values recomputed in float64 from all parquet rows.
  4. Content: for BOTH cameras plus state/action, frames at the source boundary (merged ep 0 first
     frame, ep 53 last frame, ep 54 first frame, ep 55 frame 500, ep 113 last frame) equal the
     corresponding frames of the source datasets.
  5. ACT chunk boundary: loading with a 100-step action horizon near the end of episode 53 must pad
     the steps beyond the episode instead of reading actions from episode 54.

Known, accepted issue (found by Codex): lerobot's aggregate does not recompute stats of the
`index` / `episode_index` columns after renumbering. ACT never feeds these columns to the model,
so this does not affect training; we print them for the record only.

Usage (from the repo root):
    .venv/bin/python tools/verify_merged_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = Path("datasets/ethan_local")
MERGED = "toy_merged_v2"
SOURCES = ["toy_v1", "toy_aligned_v1"]  # same order as in merge_toy_datasets.py


def load(name, **kw):
    return LeRobotDataset(f"ethan_local/{name}", root=ROOT / name, **kw)


def main() -> None:
    m = load(MERGED)
    src = [load(n) for n in SOURCES]
    n_eps = [s.meta.total_episodes for s in src]
    failures = []

    def check(ok, msg):
        print(("  PASS " if ok else "  FAIL ") + msg)
        if not ok:
            failures.append(msg)

    # ---- 1. indices -------------------------------------------------------------------------
    print("[1] indices")
    df = pd.concat(pd.read_parquet(p) for p in sorted((m.root / "data").rglob("*.parquet")))
    df = df.sort_values("index").reset_index(drop=True)
    N = m.meta.total_frames
    check(len(df) == N, f"parquet rows {len(df)} == total_frames {N}")
    check(np.array_equal(df["index"].to_numpy(), np.arange(N)), "global index == 0..N-1")
    lens = df.groupby("episode_index").size()
    check(list(lens.index) == list(range(sum(n_eps))), "episode_index covers 0..113 in order")
    check(lens.nunique() == 1, f"every episode has the same length ({sorted(set(lens))})")
    first = df.groupby("episode_index")["frame_index"].min()
    check(bool((first == 0).all()), "frame_index restarts at 0 in every episode")
    ep_meta_ok = all(
        m.meta.episodes[e]["dataset_from_index"] == df.index[df.episode_index == e].min()
        and m.meta.episodes[e]["dataset_to_index"] == df.index[df.episode_index == e].max() + 1
        for e in range(sum(n_eps))
    )
    check(ep_meta_ok, "meta episode ranges (dataset_from/to_index) match parquet rows")
    print(f"  info: splits={m.meta.info.get('splits')}")

    # ---- 2. tasks ---------------------------------------------------------------------------
    print("[2] tasks")
    src_tasks = set().union(*[set(s.meta.tasks.index) for s in src])
    check(set(m.meta.tasks.index) == src_tasks, f"task strings equal union of sources ({len(src_tasks)})")
    check(set(df["task_index"].unique()) <= set(m.meta.tasks["task_index"]), "all task_index values exist")

    # ---- 3. statistics used by ACT's MEAN_STD normalisation -----------------------------------
    print("[3] stats (float64 recompute vs meta/stats.json)")
    for key in ["action", "observation.state"]:
        x = np.stack(df[key].to_numpy()).astype(np.float64)
        st = m.meta.stats[key]
        dmean = np.abs(x.mean(0) - np.asarray(st["mean"])).max()
        dstd = np.abs(x.std(0) - np.asarray(st["std"])).max()
        cnt = int(np.asarray(st["count"]).reshape(-1)[0])
        check(dmean < 1e-4 and dstd < 1e-4, f"{key}: max|mean diff|={dmean:.2e}, max|std diff|={dstd:.2e}")
        check(cnt == N, f"{key}: count {cnt} == {N}")
    for key in ["index", "episode_index"]:  # known issue, informational only
        print(f"  info (not used by ACT): stats[{key}].mean={np.asarray(m.meta.stats[key]['mean']).ravel()[0]:.1f}"
              f" vs true {df[key].mean():.1f}")

    # ---- 4. frame content at the source boundary ----------------------------------------------
    print("[4] content at source boundary (both cameras + state + action)")
    L = int(lens.iloc[0])
    # (merged episode, frame in episode) -> (source id, source episode)
    probes = [(0, 0), (n_eps[0] - 1, L - 1), (n_eps[0], 0), (n_eps[0] + 1, 500), (sum(n_eps) - 1, L - 1)]
    keys = list(m.meta.video_keys) + ["observation.state", "action"]
    for ep, fr in probes:
        sid, sep = (0, ep) if ep < n_eps[0] else (1, ep - n_eps[0])
        a = m[m.meta.episodes[ep]["dataset_from_index"] + fr]
        b = src[sid][src[sid].meta.episodes[sep]["dataset_from_index"] + fr]
        for k in keys:
            d = (a[k].float() - b[k].float()).abs().max().item()
            # videos are copied, not re-encoded, so decoded pixels should match almost exactly
            check(d < 1e-3, f"merged ep{ep} f{fr} == {SOURCES[sid]} ep{sep} f{fr} [{k}] max diff {d:.1e}")

    # ---- 5. ACT action-chunk boundary ---------------------------------------------------------
    print("[5] ACT chunk does not cross into the next episode")
    fps = m.meta.fps
    mc = load(MERGED, delta_timestamps={"action": [i / fps for i in range(100)]})
    ep = n_eps[0] - 1
    idx = mc.meta.episodes[ep]["dataset_from_index"] + L - 10  # 10 frames before the end of ep 53
    item = mc[idx]
    pad = item["action_is_pad"]
    check(not pad[:10].any().item() and pad[10:].all().item(), "first 10 steps real, last 90 padded")
    ref = src[0][src[0].meta.episodes[ep]["dataset_from_index"] + L - 1]["action"]
    check(torch.allclose(item["action"][9], ref), "step 9 equals the last action of toy_v1 ep 53")

    print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")


if __name__ == "__main__":
    main()
