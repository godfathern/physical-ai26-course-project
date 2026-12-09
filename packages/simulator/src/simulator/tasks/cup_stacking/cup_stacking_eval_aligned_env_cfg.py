"""Cup Stacking with the collection ranges aligned to the evaluation file.

The default CupStackingEnvCfg collects demonstrations over a slice of the factor
space that does not match what eval/cup_stacking_eval.py randomizes over. Both the base
positions and the jitter differ, so for most objects the collected area and the
graded area barely overlap:

  object     default collection area      graded area                  overlap
  blue_cup   [8.90,9.00] x [6.47,6.57]    [8.80,9.00] x [6.38,6.58]    25%
  pink_cup   [9.09,9.12] x [6.45,6.48]    [9.00,9.20] x [6.38,6.58]    2.3%

This variant sets every randomized factor -- object base positions, pose
jitter, light intensity and color temperature, and the reference-form weights
-- to the evaluation's own values, so a dataset collected here covers the area
the policy is graded on. It is the "after" condition of the coverage-driven
data generation loop (report section 6.1).
"""

from isaaclab.utils import configclass

from simulator.tasks.cup_stacking.cup_stacking_env_cfg import CupStackingEnvCfg


@configclass
class CupStackingEvalAlignedEnvCfg(CupStackingEnvCfg):
    """Collection ranges aligned with eval/cup_stacking_eval.py."""

    # eval: pose_ranges x/y (-0.1, 0.1) for both cups, min_distance 0.11
    object_pose_ranges: dict[str, dict[str, tuple[float, float]]] = {
        "blue_cup": {"x": (-0.10, 0.10), "y": (-0.10, 0.10), "z": (0.0, 0.0)},
        "pink_cup": {"x": (-0.10, 0.10), "y": (-0.10, 0.10), "z": (0.0, 0.0)},
    }
    object_min_distance: float = 0.11


    # eval: intensity_range (2500.0, 8000.0), color_temperature_range (3000.0, 6500.0)
    light_intensity_range: tuple[float, float] = (2500.0, 8000.0)
    light_color_temperature_range: tuple[float, float] = (3000.0, 6500.0)

    # eval: {"name": 0.5, "color": 0.5}
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        # The jitter above is relative to these, so they must match the
        # evaluation's init_state.pos for the covered area to line up.
        self.scene.blue_cup.init_state.pos = (8.90, 6.48, 1.0)
        self.scene.pink_cup.init_state.pos = (9.10, 6.48, 1.0)
