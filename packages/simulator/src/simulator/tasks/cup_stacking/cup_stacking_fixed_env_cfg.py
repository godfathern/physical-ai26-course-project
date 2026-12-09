"""Cup Stacking with every randomized factor frozen.

A known-answer control for the learning pipeline, not a condition of the
coverage experiment. The policies trained on the `before` and `after` datasets
both score ~0% even when rolled out in their own training environment, so the
question "can ACT learn this task at all from demonstrations collected here?"
has to be answered before any coverage number can be read as the cause.

Here the cups always start at the same place under the same light with the same
instruction, so a policy only has to reproduce one trajectory. If ACT still
fails, the fault is in the pipeline or the hyper-parameters; if it succeeds, the
`before`/`after` failures are about how thinly ~80 demonstrations cover a
20 cm x 20 cm x 20 cm x 20 cm factor space.
"""

from isaaclab.utils import configclass

from simulator.tasks.cup_stacking.cup_stacking_eval_aligned_env_cfg import (
    CupStackingEvalAlignedEnvCfg,
)


@configclass
class CupStackingFixedEnvCfg(CupStackingEvalAlignedEnvCfg):
    """No position jitter, no lighting variation, one fixed instruction."""

    object_pose_ranges: dict[str, dict[str, tuple[float, float]]] = {
        "blue_cup": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
        "pink_cup": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
    }

    # Midpoint of the evaluation's intensity and colour-temperature ranges,
    # held constant so lighting contributes no variation at all.
    light_intensity_range: tuple[float, float] = (5250.0, 5250.0)
    light_color_temperature_range: tuple[float, float] = (4750.0, 4750.0)

    # Always refer to the cups by name, never by colour.
    reference_weights: dict[str, float] = {"name": 1.0, "color": 0.0}
