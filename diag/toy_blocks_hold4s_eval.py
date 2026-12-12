"""DIAGNOSTIC -- NOT the graded evaluation.

The graded Toy Blocks task, except that "success" requires all three blocks to stay inside the
box for HOLD_S seconds in a row, instead of being declared the instant they first get there.

Why this exists
---------------
The graded success term (toys_in_box in eval/toy_blocks_collection_eval.py) checks each block's
root position in the box's own frame against x/y/z ranges. Its z upper bound is 0.11 m, while
the box is 0.109 m tall, so the condition becomes true when the last block's centre is still
about 1 mm ABOVE the rim. In all 20 graded ACT successes the red block was still in the gripper
at that moment (its centre 11.2-12.4 cm above the box floor one step earlier), and because
success terminates the episode immediately, no graded run ever shows the last block being let
go. Videos therefore end with the block hanging over the box.

This variant answers two questions the graded runs cannot:
  1. After the graded condition first holds, does the policy actually release the last block,
     and does it stay in the box? (A stricter success rate: "held for 4 s".)
  2. A complete video -- block released, settled, arm moving away -- for the poster.

Everything else is the graded task: same scene, camera, lighting and position randomization,
same x/y/z ranges, same 60 s episode limit. The rollout log records this file's path and hash
as eval_file, so these runs cannot be confused with graded ones.
"""
import sys
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

# _ta_eval.py loads eval/toy_blocks_collection_eval.py unchanged; `ta` is that module.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ta_eval import ta  # noqa: E402

HOLD_S = 4.0  # seconds the graded condition must hold continuously


def toys_in_box_held(
    env,
    green_block_cfg: SceneEntityCfg,
    blue_block_cfg: SceneEntityCfg,
    red_block_cfg: SceneEntityCfg,
    storage_box_cfg: SceneEntityCfg,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    hold_s: float,
) -> torch.Tensor:
    """True (per env) once the graded toys_in_box condition has held for hold_s seconds in a row.

    The parameters are spelled out one by one on purpose: Isaac Lab's termination manager reads
    this signature and rejects a term whose function takes **kwargs (it then reports that the
    configured parameters do not match).
    """
    # 1) The graded condition, computed by the course's own function with the same arguments.
    inside = ta.toys_in_box(
        env, green_block_cfg, blue_block_cfg, red_block_cfg, storage_box_cfg, x_range, y_range, z_range
    )

    # 2) A per-env counter of consecutive steps with the condition true, kept on the env object.
    cnt = getattr(env, "_diag_hold_steps", None)
    if cnt is None or cnt.shape[0] != env.num_envs:
        cnt = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    # A fresh episode has episode_length_buf == 1 on its first step: start its count at zero so
    # nothing carries over from the previous episode.
    cnt = torch.where(env.episode_length_buf <= 1, torch.zeros_like(cnt), cnt)
    # Count up while all three blocks are inside; drop back to zero the moment one is not.
    cnt = torch.where(inside, cnt + 1, torch.zeros_like(cnt))
    env._diag_hold_steps = cnt

    # 3) Success once the run of "inside" steps is long enough. env.step_dt is the control
    #    period (1/60 s here), so 4 s = 240 consecutive steps.
    return cnt >= int(round(hold_s / env.step_dt))


@configclass
class ToyBlocksHold4sEnvCfg(ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        # Build the graded config first, then swap only the success function and add hold_s.
        # The block/box handles and the x/y/z ranges are reused exactly as the graded file sets them.
        super().__post_init__()
        term = self.terminations.success
        term.func = toys_in_box_held
        term.params = {**term.params, "hold_s": HOLD_S}


# A separate task id, so this can never be mistaken for the graded task in a rollout log.
TASK_ID = "Diag-ToyBlocksCollection-Hold4s-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksHold4sEnvCfg"},
)
