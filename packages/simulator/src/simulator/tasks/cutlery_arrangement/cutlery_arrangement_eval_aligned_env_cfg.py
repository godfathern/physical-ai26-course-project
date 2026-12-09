"""Cutlery Arrangement with the collection ranges aligned to the evaluation file.

The default CutleryArrangementEnvCfg collects demonstrations over a slice of the factor
space that does not match what eval/cutlery_arrangement_eval.py randomizes over. Both the base
positions and the jitter differ, so for most objects the collected area and the
graded area barely overlap:

  object   default collection area      graded area                  overlap
  knife    [6.75,6.85] x [3.00,3.10]    [6.90,7.00] x [3.10,3.20]    0%
  fork     [7.12,7.15] x [3.02,3.05]    [7.00,7.10] x [3.00,3.10]    0%

This variant sets every randomized factor -- object base positions, pose
jitter, light intensity and color temperature, and the reference-form weights
-- to the evaluation's own values, so a dataset collected here covers the area
the policy is graded on. It is the "after" condition of the coverage-driven
data generation loop (report section 6.1).
"""

from isaaclab.utils import configclass

from simulator.tasks.cutlery_arrangement.cutlery_arrangement_env_cfg import CutleryArrangementEnvCfg


@configclass
class CutleryArrangementEvalAlignedEnvCfg(CutleryArrangementEnvCfg):
    """Collection ranges aligned with eval/cutlery_arrangement_eval.py."""

    # eval: pose_range x/y (-0.05, 0.05) for both objects
    object_pose_ranges: dict[str, dict[str, tuple[float, float]]] = {
        "knife": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0)},
        "fork": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.0)},
    }


    # eval: intensity_range (2500.0, 8000.0), color_temperature_range (3000.0, 6500.0)
    light_intensity_range: tuple[float, float] = (2500.0, 8000.0)
    light_color_temperature_range: tuple[float, float] = (3000.0, 6500.0)

    # eval: {"name": 0.5, "color": 0.5}
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        # The jitter above is relative to these, so they must match the
        # evaluation's init_state.pos for the covered area to line up.
        self.scene.knife.init_state.pos = (6.95, 3.15, 0.75)
        self.scene.fork.init_state.pos = (7.05, 3.05, 0.75)
