"""DIAGNOSTIC -- NOT the graded evaluation. Strict "released and stays in the box" success.

Group 10 (G10), added 2026-12-12 after review round 4 with Codex + Gemini (weakness W2).

Why this exists
---------------
The graded success term (toys_in_box in eval/toy_blocks_collection_eval.py) fires the first
instant all three block roots are inside the box's x/y range with box-frame z in (0, 0.11) m.
The box is 0.109 m tall, so it fires while the last block is still in the gripper, about 1 mm
above the rim. diag/toy_blocks_hold4s_eval.py only asked that this same condition hold for 4 s;
it did not check that the gripper had let go. This file asks for all of the following to hold
continuously for HOLD_S seconds:

  1. Inside: every block root inside the graded x/y range, and box-frame z in (0, Z_STRICT_MAX)
     with Z_STRICT_MAX = 0.104 m, i.e. 5 mm below the 0.109 m rim.
  2. Released: both Franka finger joints open at least FINGER_OPEN_MIN (0.035 m of the 0.04 m
     full opening) OR the hand frame is farther than EE_CLEAR_M from every block. The OR avoids
     counting a policy as failing if it closes the gripper again after moving away (Gemini).
  Time limit, scene, randomization and camera are the graded ones; a run that does not satisfy
  the condition before the time limit is a failure.

One rollout gives BOTH metrics: we record the step at which the graded condition first held
(env._diag_info["official_first_step"]) without stopping the episode, so the graded success
rate can be read from the same run (the policy is causal, so everything before that step is the
graded run).

Limits (state them in the report): block ROOT below the rim is not a full-geometry containment
check, and an open gripper is not a contact measurement.

Recording: the values below are computed inside the termination term, i.e. BEFORE Isaac Lab
auto-resets a finished episode, and stored in env._diag_info. scripts/rollout.py copies that
dict into the episode's factors["diag"] when the episode ends.
"""

import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ta_eval import ta  # noqa: E402  (unmodified graded eval file, loaded under a private name)

HOLD_S = 4.0
Z_STRICT_MAX = 0.104
FINGER_OPEN_MIN = 0.035
EE_CLEAR_M = 0.08


def _block_offsets(env, cfgs, box_cfg):
    """Block root positions in the storage box frame, shape (num_envs, n_blocks, 3)."""
    from isaaclab.utils.math import quat_apply_inverse

    box = env.scene[box_cfg.name]
    c_pos, c_quat = box.data.root_pos_w, box.data.root_quat_w
    offs = [quat_apply_inverse(c_quat, env.scene[c.name].data.root_pos_w - c_pos) for c in cfgs]
    return torch.stack(offs, dim=1)


def toys_released_held(
    env,
    green_block_cfg: SceneEntityCfg,
    blue_block_cfg: SceneEntityCfg,
    red_block_cfg: SceneEntityCfg,
    storage_box_cfg: SceneEntityCfg,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    hold_s: float,
    z_strict_max: float,
    finger_open_min: float,
    ee_clear_m: float,
) -> torch.Tensor:
    """True once inside+released has held for hold_s seconds. Parameters are listed one by one
    because Isaac Lab's termination manager rejects term functions that take **kwargs."""
    n, dev = env.num_envs, env.device
    blocks = [green_block_cfg, blue_block_cfg, red_block_cfg]

    # Graded condition, evaluated exactly as the course does (recorded, never terminates here).
    official = ta.toys_in_box(env, *blocks, storage_box_cfg, x_range, y_range, z_range)

    off = _block_offsets(env, blocks, storage_box_cfg)
    inside = (
        (off[..., 0] > x_range[0]) & (off[..., 0] < x_range[1])
        & (off[..., 1] > y_range[0]) & (off[..., 1] < y_range[1])
        & (off[..., 2] > 0.0) & (off[..., 2] < z_strict_max)
    ).all(dim=1)

    robot = env.scene["robot"]
    finger_ids, _ = robot.find_joints("panda_finger_joint.*")
    fingers = robot.data.joint_pos[:, finger_ids]  # (n, 2), metres per finger
    # ee_frame target 0 is "end_effector": panda_hand + 0.1034 m along its z (between the fingertips).
    hand = env.scene["ee_frame"].data.target_pos_w[:, 0, :]
    block_w = torch.stack([env.scene[c.name].data.root_pos_w for c in blocks], dim=1)
    ee_dist = (block_w - hand[:, None, :]).norm(dim=-1).min(dim=1).values
    released = (fingers >= finger_open_min).all(dim=1) | (ee_dist > ee_clear_m)
    strict = inside & released

    # Per-episode bookkeeping; episode_length_buf <= 1 means a new episode just started.
    info = getattr(env, "_diag_info", None)
    new_ep = env.episode_length_buf <= 1
    if info is None or info["hold_steps"].shape[0] != n:
        z = lambda: torch.full((n,), -1, dtype=torch.long, device=dev)  # noqa: E731
        info = {"hold_steps": torch.zeros(n, dtype=torch.long, device=dev),
                "official_first_step": z(), "strict_first_step": z()}
    step = env.episode_length_buf.clone()
    for k in ("official_first_step", "strict_first_step"):
        info[k] = torch.where(new_ep, torch.full_like(info[k], -1), info[k])
    info["hold_steps"] = torch.where(new_ep, torch.zeros_like(info["hold_steps"]), info["hold_steps"])
    info["official_first_step"] = torch.where(
        official & (info["official_first_step"] < 0), step, info["official_first_step"])
    info["strict_first_step"] = torch.where(
        strict & (info["strict_first_step"] < 0), step, info["strict_first_step"])
    info["hold_steps"] = torch.where(strict, info["hold_steps"] + 1, torch.zeros_like(info["hold_steps"]))
    # Snapshot of the state at this step, so the log shows what the episode ended with.
    info["finger_pos"] = fingers.clone()
    info["ee_min_dist"] = ee_dist.clone()
    info["block_offsets"] = off.clone()
    info["inside_strict"] = inside.clone()
    info["released"] = released.clone()
    info["official_now"] = official.clone()
    env._diag_info = info
    return info["hold_steps"] >= int(round(hold_s / env.step_dt))


@configclass
class ToyBlocksReleased4sEnvCfg(ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        term = self.terminations.success
        term.func = toys_released_held
        term.params = {
            **term.params,
            "hold_s": HOLD_S,
            "z_strict_max": Z_STRICT_MAX,
            "finger_open_min": FINGER_OPEN_MIN,
            "ee_clear_m": EE_CLEAR_M,
        }


TASK_ID = "Diag-ToyBlocksCollection-Released4s-v0"
gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksReleased4sEnvCfg"},
)
