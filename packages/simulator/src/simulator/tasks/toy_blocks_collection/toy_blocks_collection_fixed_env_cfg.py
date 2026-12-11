"""Toy Blocks Collection with every randomized factor frozen.

A known-answer control for the learning pipeline, not a condition of the
coverage experiment. Both cup-stacking ACT policies scored ~0% even when rolled
out in their own training environment (notes/03_policy_failure_diagnosis.md),
so before spending collection time on the full toy-blocks factor space, the
question "can the policy learn this task at all from demonstrations collected
here?" has to be answered first.

Here the three blocks always start at the evaluation's nominal positions under
the same light with the same instruction, so a policy only has to reproduce one
trajectory. If it still fails, the fault is in the pipeline or the
hyper-parameters; if it succeeds, failures on the randomized datasets are about
how densely the demonstrations cover the factor space.
"""

from isaaclab.utils import configclass

from simulator.tasks.toy_blocks_collection.toy_blocks_collection_eval_aligned_env_cfg import (
    ToyBlocksCollectionEvalAlignedEnvCfg,
)


@configclass
class ToyBlocksCollectionFixedEnvCfg(ToyBlocksCollectionEvalAlignedEnvCfg):
    """No position jitter, no lighting variation, one fixed instruction."""

    object_pose_ranges: dict[str, dict[str, tuple[float, float]]] = {
        "green_block": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
        "blue_block": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
        "red_block": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
    }

    # Midpoint of the evaluation's intensity and colour-temperature ranges,
    # held constant so lighting contributes no variation at all.
    light_intensity_range: tuple[float, float] = (5250.0, 5250.0)
    light_color_temperature_range: tuple[float, float] = (4750.0, 4750.0)

    # Always refer to the blocks by name, never by colour.
    reference_weights: dict[str, float] = {"name": 1.0, "color": 0.0}
