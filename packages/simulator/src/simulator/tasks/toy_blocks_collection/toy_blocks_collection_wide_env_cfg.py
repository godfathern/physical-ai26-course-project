"""G10 addition: Toy Blocks task with WIDE randomization, for collecting the dataset toy_wide_v1.

Added 2026-12-12 after review round 4 with Codex + Gemini (weakness W1: no model had been shown to
work outside the two layouts we collected).

Why
---
The course's default collection layout (A) and the graded evaluation layout (B) are different
arrangements, not one layout with a range around it:

    block   A (default collection)   B (graded evaluation)
    green   (3.25, 0.95)             (3.45, 0.82)
    blue    (3.40, 0.80)             (3.33, 0.82)
    red     (3.50, 0.90)             (3.39, 0.72)        (world x, y in metres; box at (3.0, 0.8))

A model trained on one layout scored 0/20 on the other. The private leaderboard tests unseen
scenarios, so this task places EACH block independently and uniformly over one region that covers
A, B and the space between them, instead of jittering a fixed layout.

Position rule (per episode, rejection sampling, up to MAX_TRIES tries per env):
  * each block: x ~ U(3.22, 3.53), y ~ U(0.69, 0.97)
  * every pair of blocks >= 0.085 m apart (xy), every block >= 0.24 m from the box centre
  * held-out "Layout C" is kept out of the training data: a block may not fall inside its own
    colour's Layout C box (+-4 cm around green (3.38, 0.72), blue (3.49, 0.90), red (3.26, 0.94)).
    Layout C (+-3 cm) is used ONLY for the final held-out evaluation (diag/), never for training.

Lighting: intensity U(2000, 9000), colour temperature U(2500, 7500) K -- wider than the graded
evaluation (2500-8000, 3000-6500 K). The held-out lighting test uses intensities outside 2000-9000.

Instruction wording: name / colour forms 0.5 / 0.5, as in the graded evaluation. (ACT and Diffusion
ignore the text; this only keeps the recorded task strings consistent with evaluation.)

Everything else (scene, robot, cameras, box, episode length) is the course task.
The scripted motion is the customized state machine in
simulator/datagen/state_machine/toy_blocks_collection_wide.py (pre-grasp offset + random heights).
"""

import torch
from isaaclab.utils import configclass

from simulator.utils.domain_randomization import (
    _episode_seed,
    _is_explicit_rollout_reset,
    _rollout_episode_id,
    reset_objects_apart,
)

from .toy_blocks_collection_env_cfg import ToyBlocksCollectionEnvCfg

BLOCKS = ("green_block", "blue_block", "red_block")
REGION_X = (3.22, 3.53)
REGION_Y = (0.69, 0.97)
MIN_PAIR_DIST = 0.085
BOX_XY = (3.0, 0.8)
MIN_BOX_DIST = 0.24
LAYOUT_C = {"green_block": (3.38, 0.72), "blue_block": (3.49, 0.90), "red_block": (3.26, 0.94)}
LAYOUT_C_EXCLUDE_HALF = 0.04
MAX_TRIES = 200


def sample_wide_layout(n: int, device, generator=None) -> torch.Tensor:
    """Return (n, 3 blocks, 2) world-xy positions that satisfy the rule in the module docstring."""
    out = torch.empty(n, len(BLOCKS), 2, device=device)
    todo = torch.arange(n, device=device)
    lo = torch.tensor([REGION_X[0], REGION_Y[0]], device=device)
    hi = torch.tensor([REGION_X[1], REGION_Y[1]], device=device)
    box = torch.tensor(BOX_XY, device=device)
    excl = torch.tensor([LAYOUT_C[b] for b in BLOCKS], device=device)  # (3, 2)
    for _ in range(MAX_TRIES):
        if len(todo) == 0:
            break
        xy = lo + (hi - lo) * torch.rand(len(todo), len(BLOCKS), 2, device=device, generator=generator)
        d = torch.cdist(xy, xy) + torch.eye(len(BLOCKS), device=device) * 1.0
        ok = (d >= MIN_PAIR_DIST).flatten(1).all(dim=1)
        ok &= ((xy - box).norm(dim=-1) >= MIN_BOX_DIST).all(dim=1)
        ok &= ~((xy - excl).abs() <= LAYOUT_C_EXCLUDE_HALF).all(dim=-1).any(dim=1)
        out[todo[ok]] = xy[ok]
        todo = todo[~ok]
    if len(todo) > 0:  # practically never with these numbers; fail loudly rather than overlap
        raise RuntimeError(f"wide layout sampling failed for {len(todo)} env(s) after {MAX_TRIES} tries")
    return out


def _wide_layout_for_reset(env, env_ids: torch.Tensor) -> torch.Tensor:
    """(len(env_ids), 3, 2) layout for this reset.

    Data collection (no rollout episode ids): global torch RNG, as before.
    scripts/rollout.py (env._rollout_episode_ids set): same contract as reset_objects_apart, so
    DevWide scenes are the same for every policy under one --seed:
      * explicit round reset -> layout drawn from a generator keyed by (seed, episode id);
      * IsaacLab auto-reset inside step() -> restore the stored layout, consume no randomness.
    """
    ids = env_ids.tolist()
    episode_ids = [_rollout_episode_id(env, int(i)) for i in ids]
    if not episode_ids or episode_ids[0] is None:
        return sample_wide_layout(len(ids), env.device)

    stored = getattr(env, "_rollout_wide_layout", None)
    if not _is_explicit_rollout_reset(env) and stored is not None:
        return stored[env_ids]

    xy = torch.empty(len(ids), len(BLOCKS), 2, device=env.device)
    for row, episode_id in enumerate(episode_ids):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(_episode_seed(env, "wide_layout", episode_id))
        xy[row] = sample_wide_layout(1, "cpu", generator=gen)[0].to(env.device)
    if stored is None:
        stored = torch.zeros(env.num_envs, len(BLOCKS), 2, device=env.device)
    stored[env_ids] = xy
    env._rollout_wide_layout = stored
    return xy


def reset_blocks_wide(env, env_ids: torch.Tensor) -> None:
    """Reset event: place the three blocks by sample_wide_layout; keep default height/orientation."""
    xy = _wide_layout_for_reset(env, env_ids)
    for i, name in enumerate(BLOCKS):
        asset = env.scene[name]
        root = asset.data.default_root_state[env_ids].clone()
        pos = root[:, 0:3].clone()
        pos[:, 0:2] = xy[:, i, :]  # init_state.pos is in env-local coordinates; so is this
        pos = pos + env.scene.env_origins[env_ids]
        asset.write_root_pose_to_sim(torch.cat([pos, root[:, 3:7]], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)


@configclass
class ToyBlocksCollectionWideEnvCfg(ToyBlocksCollectionEnvCfg):
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    light_intensity_range: tuple[float, float] = (2000.0, 9000.0)
    light_color_temperature_range: tuple[float, float] = (2500.0, 7500.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        # The parent registers the course's position event (reset_objects_apart, jitter around
        # init_state). Swap its function for the wide rule; lighting and wording use the fields above.
        swapped = 0
        for name in dir(self.events):
            term = getattr(self.events, name, None)
            if getattr(term, "func", None) is reset_objects_apart:
                term.func = reset_blocks_wide
                term.params = {}
                swapped += 1
        if swapped != 1:
            raise RuntimeError(f"expected exactly one reset_objects_apart event, found {swapped}")


@configclass
class ToyBlocksCollectionLayoutCCheckEnvCfg(ToyBlocksCollectionEnvCfg):
    """Solvability check ONLY (never training data): the held-out Layout C (+-3 cm) with the graded
    lighting, collected with the course state machine. If the scripted teacher cannot solve these
    scenes, a policy failing there says nothing about generalization (review round 4)."""

    object_pose_ranges: dict[str, dict[str, tuple[float, float]]] = {
        name: {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (0.0, 0.0)} for name in BLOCKS
    }
    light_intensity_range: tuple[float, float] = (2500.0, 8000.0)
    light_color_temperature_range: tuple[float, float] = (3000.0, 6500.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        for name, (x, y) in LAYOUT_C.items():
            z = getattr(self.scene, name).init_state.pos[2]
            getattr(self.scene, name).init_state.pos = (x, y, z)
