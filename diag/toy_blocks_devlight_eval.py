"""DIAGNOSTIC -- NOT the graded evaluation. G10, 2026-12-20: development LIGHT check (review round 21).

Why this exists
  The private board has a "lighting only" item. Our held-out light task (toy_blocks_heldout_light_eval.py,
  bands 1500-1900 and 9100-9500) may be run only once, after the model is fixed, so it cannot be used to
  choose between candidates. This task is the development stand-in used for that choice.

What changes vs the graded task
  Only the light intensity. Layout = graded layout B (+-3 cm), colour temperature = graded range, exactly as
  in the held-out light task. Intensity is drawn 50/50 from two bands that lie OUTSIDE everything we
  collected (2000-9000) but do NOT overlap the held-out bands:
      DEV_LIGHT_BANDS = (1000-1450, 9550-11000)
  So it measures the same kind of shift (unseen light level) without touching the held-out scenes.
  Evaluate with its own --seed (43), not the eval seed 42.
"""

import sys
from pathlib import Path

import gymnasium as gym
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _heldout_common as hc  # noqa: E402

DEV_LIGHT_BANDS = ((1000.0, 1450.0), (9550.0, 11000.0))
# Guard: the development bands must never overlap the held-out bands.
for lo, hi in DEV_LIGHT_BANDS:
    for hlo, hhi in hc.HELDOUT_INTENSITY_BANDS:
        assert hi < hlo or lo > hhi, "dev light band overlaps a held-out band"


@configclass
class DevLightEnvCfg(hc.ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        # Same mechanics as _use_two_band_light, but with the development bands.
        term = hc._light(self)
        term.func = hc.randomize_light_two_bands
        params = dict(term.params)
        params.pop("intensity_range")
        params["intensity_bands"] = DEV_LIGHT_BANDS
        term.params = params


TASK_ID = "Diag-ToyBlocks-DevLight-v0"
gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:DevLightEnvCfg"},
)
