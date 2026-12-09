"""Cup Stacking restricted to the cells the coverage check still reports as empty.

Third round of the loop. After collecting with CupStackingEvalAlignedEnvCfg,
`scripts/store.py verify` reported blue_cup covering 13 of 16 cells; the three
it still missed were

    (i=0, j=1)  x [8.80, 8.85]  y [6.43, 6.48]   1 episode  (needs 2)
    (i=0, j=3)  x [8.80, 8.85]  y [6.53, 6.58]   0 episodes
    (i=1, j=3)  x [8.85, 8.90]  y [6.53, 6.58]   0 episodes

all of them at low x (far side from the arm's reach in x) and high y. This
variant samples blue_cup only from the rectangle that encloses them,
x [8.80, 8.90] x y [6.43, 6.58], and leaves pink_cup over the full graded area,
so a short run fills the gap instead of re-sampling cells that are already
covered. Every other factor stays as in the eval-aligned variant.

If these cells stay empty even when sampled directly, the cause is not sampling
luck but the scripted policy failing there -- which is itself a result worth
reporting, since only successful episodes are recorded.
"""

from isaaclab.utils import configclass

from simulator.tasks.cup_stacking.cup_stacking_eval_aligned_env_cfg import (
    CupStackingEvalAlignedEnvCfg,
)


@configclass
class CupStackingGapFillEnvCfg(CupStackingEvalAlignedEnvCfg):
    """blue_cup restricted to the uncovered cells; pink_cup unchanged."""

    # blue_cup base is (8.90, 6.48): x (-0.10, 0.00) -> [8.80, 8.90]
    #                                y (-0.05, 0.10) -> [6.43, 6.58]
    object_pose_ranges: dict[str, dict[str, tuple[float, float]]] = {
        "blue_cup": {"x": (-0.10, 0.00), "y": (-0.05, 0.10), "z": (0.0, 0.0)},
        "pink_cup": {"x": (-0.10, 0.10), "y": (-0.10, 0.10), "z": (0.0, 0.0)},
    }
