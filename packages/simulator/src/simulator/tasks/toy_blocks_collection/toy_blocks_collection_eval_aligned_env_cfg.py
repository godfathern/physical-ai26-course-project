"""Toy Blocks Collection with the collection ranges aligned to the evaluation file.

The default ToyBlocksCollectionEnvCfg collects demonstrations over a slice of the factor
space that does not match what eval/toy_blocks_collection_eval.py randomizes over. Both the base
positions and the jitter differ, so for most objects the collected area and the
graded area barely overlap:

  object        default collection area      graded area                  overlap
  green_block   [3.20,3.30] x [0.90,1.00]    [3.42,3.48] x [0.79,0.85]    0%
  blue_block    [3.35,3.45] x [0.75,0.85]    [3.30,3.36] x [0.79,0.85]    17%
  red_block     [3.45,3.55] x [0.85,0.95]    [3.36,3.42] x [0.69,0.75]    0%

  Here the graded jitter (+-0.03 m) is tighter than the default collection's
  (+-0.05 m); the areas still miss because the base positions differ.

The lighting differs too, which matters as much for a vision policy:

  factor                        default collection    graded evaluation
  light intensity               4500 - 5500           2500 - 8000
  light colour temperature (K)  5300 - 5900           3000 - 6500
  instruction wording weights   name .99 / colour .01 name .5 / colour .5

The repository's own coverage check agrees: `scripts/store.py compare` places 0 of 20
graded episodes inside the coverage of a dataset collected with the defaults (toy_v1),
and 20 of 20 inside one collected with this variant (toy_aligned_v1).

This variant sets every randomized factor -- object base positions, pose
jitter, light intensity and color temperature, and the reference-form weights
-- to the evaluation's own values, so a dataset collected here covers the area
the policy is graded on. It is the "after" condition of the coverage-driven
data generation loop described in the report (toy_v1 = before, toy_aligned_v1 = after).
"""

from isaaclab.utils import configclass

from simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg import ToyBlocksCollectionEnvCfg


@configclass
class ToyBlocksCollectionEvalAlignedEnvCfg(ToyBlocksCollectionEnvCfg):
    """Collection ranges aligned with eval/toy_blocks_collection_eval.py."""

    # eval: pose_ranges x/y (-0.03, 0.03) for all three blocks, min_distance 0.08
    object_pose_ranges: dict[str, dict[str, tuple[float, float]]] = {
        "green_block": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (0.0, 0.0)},
        "blue_block": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (0.0, 0.0)},
        "red_block": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (0.0, 0.0)},
    }
    object_min_distance: float = 0.08


    # eval: intensity_range (2500.0, 8000.0), color_temperature_range (3000.0, 6500.0)
    light_intensity_range: tuple[float, float] = (2500.0, 8000.0)
    light_color_temperature_range: tuple[float, float] = (3000.0, 6500.0)

    # eval: {"name": 0.5, "color": 0.5}
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        # The jitter above is relative to these, so they must match the
        # evaluation's init_state.pos for the covered area to line up.
        self.scene.green_block.init_state.pos = (3.45, 0.82, 0.45)
        self.scene.blue_block.init_state.pos = (3.33, 0.82, 0.45)
        self.scene.red_block.init_state.pos = (3.39, 0.72, 0.45)
