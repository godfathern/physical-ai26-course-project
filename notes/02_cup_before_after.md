# Finding 2 — aligning the collection ranges closes most of the coverage gap

Date: 2026-12-04. Task: cup stacking. Artifacts: `stores/cup_v1/`, `stores/cup_aligned_v1/`.

## Setup

Two datasets, same task, same scripted state machine, same recorder:

| Dataset | Task id | Episodes | Attempts | Success |
|---|---|---|---|---|
| `cup_v1` (before) | `HCIS-CupStacking-SingleArm-v0` | 105 | 186 | 56% |
| `cup_aligned_v1` (after) | `HCIS-CupStacking-SingleArm-EvalAligned-v0` | 79 | 95 | 83% |

Both checked with the same three specs (`my_specs/cup_stacking/*.ttl`), whose
areas and ranges are the evaluation file's.

## Coverage

| Axis (cells needing >= 2 episodes) | before (105 ep) | after (79 ep) |
|---|---|---|
| blue_cup position, 4x4 over the graded area | 5 / 16 | 13 / 16 |
| pink_cup position, 4x4 | 3 / 16 | **16 / 16** |
| Lighting, 3x3 over intensity x colour temperature | 2 / 9 | **9 / 9** |
| Colour references ("blue object", "pink object") | 0 / 2 | **2 / 2** |

The after set reaches far better coverage with **fewer** episodes (79 vs 105),
so the difference is the sampling distribution, not the amount of data.

Note the success rate also rose, 56% -> 83%. The eval-aligned variant moves the
cups to the evaluation's nominal positions, which the scripted policy handles
more reliably than the recording configuration's own positions.

## What is still uncovered, and the third round

blue_cup still misses three cells, all at low x and high y:

    (i=0, j=1)  x [8.80, 8.85]  y [6.43, 6.48]   1 episode
    (i=0, j=3)  x [8.80, 8.85]  y [6.53, 6.58]   0
    (i=1, j=3)  x [8.85, 8.90]  y [6.53, 6.58]   0

`CupStackingGapFillEnvCfg` (`HCIS-CupStacking-SingleArm-GapFill-v0`) samples
blue_cup only from the rectangle enclosing them, x [8.80, 8.90] x y [6.43, 6.58].
A short run there either fills the cells — the verification feeding the next
round of data generation, which is what the project is about — or shows the
scripted policy fails in that corner, since only successful episodes are
recorded. Either outcome is a result.

## Caveats

- The two training runs use 80 (before) and 79 (after) episodes; the one-episode
  difference comes from where the collection runs happened to stop.
- Coverage is computed over the whole dataset, not only the episodes used in
  training.
