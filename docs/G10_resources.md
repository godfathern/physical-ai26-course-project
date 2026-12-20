# G10 public resources (report section 7)

Spec section 4.5 asks us to record the commit hash of every dataset and checkpoint we report.
Uploaded with `tools/upload_hf.py`; each dataset also carries the `v3.0` tag LeRobot needs.

## Datasets (Hugging Face, public)

| Dataset | Link | Commit (= `v3.0` tag) | Episodes / frames | Collected with |
|---|---|---|---|---|
| toy_v1 | https://huggingface.co/datasets/ethan0912/G10_toy_v1 | `50b2d4a90c88` | 54 / 130,950 | `HCIS-ToyBlocksCollection-SingleArm-v0` (course default randomization), state machine |
| toy_aligned_v1 | https://huggingface.co/datasets/ethan0912/G10_toy_aligned_v1 | `f4d1ac1f6ec5` | 60 / 145,500 | `HCIS-ToyBlocksCollection-SingleArm-EvalAligned-v0` (randomization copied from the graded eval), state machine |
| toy_merged_v2 | https://huggingface.co/datasets/ethan0912/G10_toy_merged_v2 | `077d8ea226b8` | 114 / 276,450 | toy_v1 (episodes 0-53) + toy_aligned_v1 (54-113), merged with `tools/merge_toy_datasets.py`, checked with `tools/verify_merged_dataset.py` |

| toy_wide_all | https://huggingface.co/datasets/ethan0912/G10_toy_wide_all | `31e1231b4405` | 43 / 104,275 | `HCIS-ToyBlocksCollection-SingleArm-Wide-v0` (each block uniform over x 3.22-3.53, y 0.69-0.97), our wide state machine (`toy_blocks_collection_wide.py`); pilot 6 + overnight run 37 |
| toy_mw_v1 | https://huggingface.co/datasets/ethan0912/G10_toy_mw_v1 | `3525917b1e10` | 157 / 380,725 | toy_merged_v2 (0-113) + toy_wide_all (114-156) |
| toy_blocks_throw_v1 (demo extra, branch `swing-toy`) | https://huggingface.co/datasets/godfarthern/G10_toy_blocks_throw_v1 | `5e69482d9943` | 56 / 155,900 | `HCIS-ToyBlocksThrow-SingleArm-v0` (box 0.97 m in front of the robot, kinematic), scripted thrower `toy_blocks_throw.py` at repo commit `2947ab7`; 56 of 65 attempts succeeded. Front camera does not see the hand during the wind-up and swing |

Verified 2026-12-12 (first three), 2026-12-15 (toy_wide_all, toy_mw_v1) and 2026-12-20 (toy_blocks_throw_v1,
under godfarthern/): all are public and
`LeRobotDatasetMetadata("<owner>/<name>")` loads them from the Hub with the episode/frame counts above
and both cameras (wrist, front). Load a dataset with `LeRobotDataset("ethan0912/G10_toy_merged_v2")`.

## Checkpoints (Hugging Face, public)

All are ACT, batch 8, config `n_action_steps = 100` (the value every evaluation below used).
Numbers are from the environment after the TA's 2026-12-14 hotfix (damping 10, fixed seeding);
results measured before that hotfix are void. Uploaded 2026-12-15 (`pretrained_model/` only).

| Checkpoint | Link | Commit | Training data / steps | Official eval |
|---|---|---|---|---|
| **act_toy_merged_200k (current final model)** | https://huggingface.co/ethan0912/G10_act_toy_merged_200k | `f733a187bbdd` | toy_merged_v2, 200K, seed 1000 | 18/20 |
| act_toy_merged_s2_200k | https://huggingface.co/ethan0912/G10_act_toy_merged_s2_200k | `8cbbf1da0d03` | toy_merged_v2, 200K, seed 2000 | running |
| act_toy_merged | https://huggingface.co/ethan0912/G10_act_toy_merged | `4c516ab2fa44` | toy_merged_v2, 100K | 15/20 |
| act_toy_mw_200k | https://huggingface.co/ethan0912/G10_act_toy_mw_200k | `1c01ddf90a6c` | toy_mw_v1, 200K (not selected) | 13/20 |
| act_toy_mw_aug_200k | https://huggingface.co/ethan0912/G10_act_toy_mw_aug_200k | `d195cce932db` | toy_mw_v1 + brightness/contrast augmentation, 200K (not selected) | 16/20 |
| act_toy_before | https://huggingface.co/ethan0912/G10_act_toy_before | `57a7affe3a1c` | toy_v1 only, 100K | 0/20 |
| act_toy_after | https://huggingface.co/ethan0912/G10_act_toy_after | `f92df65c32c8` | toy_aligned_v1 only, 100K | 12/20 |
| act_toy_long | https://huggingface.co/ethan0912/G10_act_toy_long | `d5165dd7f501` | toy_aligned_v1 only, 200K | 13/17 (run stopped early) |

The final model may still change: a new wide-layout dataset is being collected (2026-12-15/16) and two new
candidates are trained on it; a rule fixed in advance decides on 2026-12-18 whether one replaces
act_toy_merged_200k. New datasets/checkpoints will be added here.

## Code

GitHub fork: https://github.com/godfathern/physical-ai26-course-project
