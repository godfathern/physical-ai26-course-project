# Finding 1 — the default collection settings do not cover the graded area

Date: 2026-12-04. Artifacts: `stores/cup_v1/findings/`, `stores/cup_v1/figures/`.

## Observation

For every task, the recording configuration
(`packages/simulator/src/simulator/tasks/<task>/<task>_env_cfg.py`) and the
evaluation file (`eval/<task>_eval.py`) differ in **both** the objects' nominal
positions and the randomization jitter around them. Widening the jitter alone
would not fix it: for most objects the two areas do not intersect at all.

Area = nominal position +- jitter, in metres, env-local frame.

| Task | Object | Collection area (x × y) | Graded area (x × y) | Overlap |
|---|---|---|---|---|
| Cup stacking | blue_cup | [8.90, 9.00] × [6.47, 6.57] | [8.80, 9.00] × [6.38, 6.58] | 25% |
| Cup stacking | pink_cup | [9.09, 9.12] × [6.45, 6.48] | [9.00, 9.20] × [6.38, 6.58] | 2.3% |
| Cutlery | knife | [6.75, 6.85] × [3.00, 3.10] | [6.90, 7.00] × [3.10, 3.20] | 0% |
| Cutlery | fork | [7.12, 7.15] × [3.02, 3.05] | [7.00, 7.10] × [3.00, 3.10] | 0% |
| Toy blocks | green_block | [3.20, 3.30] × [0.90, 1.00] | [3.42, 3.48] × [0.79, 0.85] | 0% |
| Toy blocks | blue_block | [3.35, 3.45] × [0.75, 0.85] | [3.30, 3.36] × [0.79, 0.85] | 17% |
| Toy blocks | red_block | [3.45, 3.55] × [0.85, 0.95] | [3.36, 3.42] × [0.69, 0.75] | 0% |

The other two axes are off in all three tasks by the same amounts:

| Factor | Collection | Evaluation |
|---|---|---|
| Light intensity | 4500 – 5500 | 2500 – 8000 |
| Light colour temperature | 5300 – 5900 K | 3000 – 6500 K |
| Reference-form weights | name 0.99 / colour 0.01 | name 0.5 / colour 0.5 |

Object rotations are identical between the two files in every task, so position
is the only pose factor that differs.

## Evidence

A 35-episode cup-stacking dataset recorded with the unmodified configuration
(`datasets/ethan_local/cup_v1`, 50 attempts, 70% success) lands exactly where the
table predicts: blue_cup in [8.906, 9.003] × [6.474, 6.565], pink_cup in
[9.095, 9.123] × [6.455, 6.483]. The prediction method is therefore sound.

Verified against the evaluation ranges with `scripts/store.py verify`:

| Axis | Covered |
|---|---|
| blue_cup position (4×4 grid over the graded area, ≥2 episodes/cell) | 5 / 16 cells |
| pink_cup position (same) | 3 / 16 cells |
| Lighting (3×3 grid over the graded ranges) | 1 / 9 cells |
| Colour references (≥10 episodes each) | 2 / 4 — both "<colour> object" forms unused |

## Interpretation (hypothesis, to be tested)

A policy trained on this data has never seen most of the states it is graded
on, so its success rate under evaluation should be far below its success rate
on the collection distribution. Closing the gap by aligning the collection
ranges should raise it. This is the before/after pair of report section 6.1.

## Action taken

`<task>_eval_aligned_env_cfg.py` added per task, registered as
`HCIS-<Task>-SingleArm-EvalAligned-v0`. Each one sets the nominal positions,
jitter, light ranges and reference weights to the evaluation file's values. The
randomization ranges in the original configurations were first lifted into
overridable class attributes; their default values are unchanged, so the
"before" dataset stays reproducible.
