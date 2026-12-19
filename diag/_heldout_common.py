"""Shared definitions for the held-out / development scenes (wide-data study). Registers nothing.

One small file per scene registers one task id (rollout.py needs exactly one id per --task file):
  diag/toy_blocks_devwide_eval.py, diag/toy_blocks_heldout_pose_eval.py,
  diag/toy_blocks_heldout_light_eval.py, diag/toy_blocks_heldout_both_eval.py

DIAGNOSTIC -- NOT the graded evaluation.

Group 10 (G10), added 2026-12-13 after review round 4 with Codex + Gemini (weakness W1).
FROZEN before any model trained on toy_wide_v1 is evaluated. Do not edit the numbers below after
looking at results; if a change is unavoidable, add a new task id instead.

Every task here is the graded task (same scene, camera, success check, 60 s limit) with only the
block start positions and/or the light changed. Four task ids:

  Diag-ToyBlocks-DevWide-v0       development set, used to CHOOSE the final method/checkpoint:
                                  blocks by the same rule as toy_wide_v1 (independent uniform over
                                  the A+B region, Layout C excluded), lighting 2000-9000 / 2500-7500 K.
                                  Evaluate with its own --seed (7000), not the eval seed 42.
  Diag-ToyBlocks-HeldoutPose-v0   held-out LAYOUT: "Layout C" -- green (3.38, 0.72), blue (3.49, 0.90),
                                  red (3.26, 0.94), each +-3 cm. No training set contains a block
                                  within +-4 cm of its own Layout C point (toy_v1 and toy_aligned_v1
                                  were collected around layouts A and B, toy_wide_v1 excludes it).
                                  Lighting = graded range (2500-8000 / 3000-6500 K).
  Diag-ToyBlocks-HeldoutLight-v0  held-out LIGHT: graded layout B (+-3 cm); light intensity drawn
                                  with probability 1/2 from 1500-1900 and 1/2 from 9100-9500, i.e.
                                  outside everything we collected (2000-9000); colour temperature =
                                  graded range 3000-6500 K (only one factor changed).
  Diag-ToyBlocks-HeldoutBoth-v0   both of the above at once (stress test; lowest priority).

Rules agreed before running (review round 4): held-out tasks are run ONCE, on models whose method
and checkpoint were already fixed using DevWide + the graded/default scenes; their results are
never used to tune anything. Before the held-out pose test, the course state machine must solve
Layout C (checked separately), so a policy failure there is not an unsolvable scene.
"""

import sys
from pathlib import Path

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from simulator.tasks.toy_blocks_collection.toy_blocks_collection_wide_env_cfg import (
    LAYOUT_C,
    reset_blocks_wide,
)
from simulator.utils.domain_randomization import _episode_rng, _rollout_episode_id, randomize_light

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ta_eval import ta  # noqa: E402  (unmodified graded eval file, loaded under a private name)

LAYOUT_C_HALF = 0.03
HELDOUT_INTENSITY_BANDS = ((1500.0, 1900.0), (9100.0, 9500.0))
DEV_INTENSITY = (2000.0, 9000.0)
DEV_COLOR_TEMPERATURE = (2500.0, 7500.0)


class randomize_light_two_bands(randomize_light):
    """Like randomize_light, but the intensity comes from one of two bands (chosen 50/50 per episode).

    Under scripts/rollout.py the band is keyed by (seed, counted episode id), like every other
    rollout factor, so it does not depend on how many auto-resets happened before (which depends
    on the policy) and each env gets its own band. Auto-resets restore the stored light in the
    parent class, whatever band is passed. Outside rollout the private seeded RNG is used."""

    def __call__(self, env, env_ids, intensity_bands, color_variation, textures,
                 color_temperature_range=None, asset_cfg=None):
        kw = {} if asset_cfg is None else {"asset_cfg": asset_cfg}
        name = (asset_cfg or SceneEntityCfg("light")).name
        ids = list(range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()))
        for env_id in ids:
            episode_id = _rollout_episode_id(env, env_id)
            rng = self._rng if episode_id is None else _episode_rng(env, f"light_band:{name}", episode_id)
            band = intensity_bands[0] if rng.random() < 0.5 else intensity_bands[1]
            one = torch.tensor([env_id], device=env.device)
            super().__call__(env, one, band, color_variation, textures, color_temperature_range, **kw)


def _placement(cfg):
    term = cfg.events.domain_randomize_0
    if term.func.__name__ != "reset_objects_apart":
        raise RuntimeError(f"expected block placement as event 0, got {term.func.__name__}")
    return term


def _light(cfg):
    term = cfg.events.domain_randomize_1
    if "intensity_range" not in term.params:
        raise RuntimeError("expected the light randomization as event 1")
    return term


def _use_layout_c(cfg) -> None:
    for name, (x, y) in LAYOUT_C.items():
        z = getattr(cfg.scene, name).init_state.pos[2]
        getattr(cfg.scene, name).init_state.pos = (x, y, z)
    _placement(cfg).params["pose_ranges"] = {
        name: {"x": (-LAYOUT_C_HALF, LAYOUT_C_HALF), "y": (-LAYOUT_C_HALF, LAYOUT_C_HALF), "z": (0.0, 0.0)}
        for name in LAYOUT_C
    }


def _use_two_band_light(cfg) -> None:
    term = _light(cfg)
    term.func = randomize_light_two_bands
    params = dict(term.params)
    params.pop("intensity_range")
    params["intensity_bands"] = HELDOUT_INTENSITY_BANDS
    term.params = params


@configclass
class DevWideEnvCfg(ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        term = _placement(self)
        term.func = reset_blocks_wide
        term.params = {}
        light = _light(self)
        light.params["intensity_range"] = DEV_INTENSITY
        light.params["color_temperature_range"] = DEV_COLOR_TEMPERATURE


@configclass
class HeldoutPoseEnvCfg(ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _use_layout_c(self)


@configclass
class HeldoutLightEnvCfg(ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _use_two_band_light(self)


@configclass
class HeldoutBothEnvCfg(ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _use_layout_c(self)
        _use_two_band_light(self)
