"""DIAGNOSTIC -- NOT the graded evaluation.

The graded Toy Blocks task, but with every randomized starting condition set to the course's
*default collection config* instead of the evaluation's. Used for a 2x2 cross test:

                         evaluated on graded config      evaluated on default collection config
    trained on toy_v1          (graded run: 0/20)               <- this file
    trained on toy_aligned_v1  (graded run: 20/20)              <- this file

Why this matters
----------------
The two datasets were collected with different randomization, and the difference is not only
where the blocks start:

    factor                          default collection config     graded evaluation
                                    (toy_v1)                      (toy_aligned_v1 matches this)
    green start (x, y)              (3.25, 0.95) +-5 cm           (3.45, 0.82) +-3 cm
    blue  start (x, y)              (3.40, 0.80) +-5 cm           (3.33, 0.82) +-3 cm
    red   start (x, y)              (3.50, 0.90) +-5 cm           (3.39, 0.72) +-3 cm
    light intensity                 4500 - 5500                   2500 - 8000
    light colour temperature (K)    5300 - 5900                   3000 - 6500
    object reference wording        name 99% / colour 1%          name 50% / colour 50%

(Sources: packages/simulator/.../toy_blocks_collection_env_cfg.py at upstream commit 99327bf,
and eval/toy_blocks_collection_eval.py. The measured lighting in the datasets' stats.json
agrees: toy_v1 4522-5498 / 5335-5899 K, toy_aligned_v1 2594-7936 / 3032-6331 K.)

So "toy_v1 scored 0% on the graded config" mixes two kinds of unseen conditions: block
positions and (mostly) lighting. Running both policies on the default collection config
separates them:
  * The toy_v1 policy here is fully in its own training distribution. If it still fails,
    the toy_v1 data or its training is the problem, not coverage.
  * The toy_aligned_v1 policy here sees unseen block positions, but its lighting range
    (2500-8000) contains this narrower one, so lighting is not new to it. Any drop is a
    clean "unseen block positions" effect.

What is kept from the graded file: scene, table, box, camera, robot pose, minimum block
spacing (8 cm), episode length (60 s) and the success criterion. Only the three event-term
parameters below are changed, after the graded file has built its config.

(The file name says "defaultpos" because the first version changed positions only; it now
reproduces the whole default collection randomization, as described above.)
"""
import sys
from pathlib import Path

import gymnasium as gym
from isaaclab.utils import configclass

# _ta_eval.py loads eval/toy_blocks_collection_eval.py unchanged; `ta` is that module.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _ta_eval import ta  # noqa: E402

# Default collection config of the course repo (upstream 99327bf), copied value by value.
DEFAULT_COLLECTION_POS = {
    "green_block": (3.25, 0.95, 0.45),
    "blue_block": (3.4, 0.8, 0.45),
    "red_block": (3.5, 0.9, 0.45),
}
DEFAULT_HALF_RANGE = 0.05  # each block is jittered uniformly by +-5 cm in x and y
DEFAULT_LIGHT_INTENSITY = (4500.0, 5500.0)
DEFAULT_LIGHT_COLOR_TEMPERATURE = (5300.0, 5900.0)
DEFAULT_REFERENCE_WEIGHTS = {"name": 0.99, "color": 0.01}


@configclass
class ToyBlocksDefaultPosEnvCfg(ta.ToyBlocksCollectionEvalEnvCfg):
    # Read by the graded file's __post_init__ when it builds the "how the instruction names
    # each block" event, so overriding the class attribute is enough. (ACT and Diffusion
    # Policy do not read the instruction text; this is set only for fidelity.)
    reference_weights: dict[str, float] = DEFAULT_REFERENCE_WEIGHTS

    def __post_init__(self) -> None:
        # Let the graded file build everything first (scene, events, success term) ...
        super().__post_init__()

        # ... then move the jitter centres. The +-range below is an offset from init_state.pos.
        for name, pos in DEFAULT_COLLECTION_POS.items():
            getattr(self.scene, name).init_state.pos = pos

        # The graded file registers its randomization as events.domain_randomize_0, _1, _2
        # (leisaac's domain_randomization() names them by list position). Check each one is
        # the term we expect before editing it, so a change in the course file fails loudly
        # instead of silently randomizing the wrong thing.
        placement = self.events.domain_randomize_0
        if placement.func.__name__ != "reset_objects_apart":
            raise RuntimeError(f"expected block placement as event 0, got {placement.func.__name__}")
        placement.params["pose_ranges"] = {
            name: {
                "x": (-DEFAULT_HALF_RANGE, DEFAULT_HALF_RANGE),
                "y": (-DEFAULT_HALF_RANGE, DEFAULT_HALF_RANGE),
                "z": (0.0, 0.0),
            }
            for name in DEFAULT_COLLECTION_POS
        }

        light = self.events.domain_randomize_1
        if "intensity_range" not in light.params:
            raise RuntimeError("expected the light randomization as event 1")
        light.params["intensity_range"] = DEFAULT_LIGHT_INTENSITY
        light.params["color_temperature_range"] = DEFAULT_LIGHT_COLOR_TEMPERATURE


# A separate task id, so this can never be mistaken for the graded task in a rollout log.
TASK_ID = "Diag-ToyBlocksCollection-DefaultCollectionCfg-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksDefaultPosEnvCfg"},
)
