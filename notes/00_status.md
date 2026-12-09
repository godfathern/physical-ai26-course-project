# Status

Last updated: 2026-12-04 15:40.

## Fixed decisions

- All coursework runs on **GPU 0** (`CUDA_VISIBLE_DEVICES=0`); GPUs 1 and 2 belong to the
  grasp research line.
- Three tasks, all of them. Cup stacking is the deep line (20 s episodes, fastest iteration).
- Collection: `scripts/datagen/generate.py` with `--num_envs 4` (~61 s per attempt;
  ~120 s with `--num_envs 1`). GPU utilisation during collection is ~2%, so a
  training run can share the GPU with it.
- Success rate of the scripted state machine: 70% on the default ranges, 75% on the
  eval-aligned ones (small sample).

## Measured costs (RTX A6000, 4 parallel envs, several sims sharing the machine)

| Step | Cost |
|---|---|
| Cup attempt | ~61 s (1 env: ~120 s) |
| Cutlery attempt | ~207 s |
| ACT training | 7.3 step/s → 100k steps ≈ 3.8 h |
| Cup rollout | ~91 s per round → 50 rounds ≈ 1.3 h |

State-machine success rate: cup 70% (default ranges) / 75% (eval-aligned), cutlery 100%.

## Pipeline check (done)

`outputs/train/act_pipecheck` — ACT, 20k steps, 35 episodes, final loss 0.061.
Rollout against `eval/cup_stacking_eval.py`: **0/5**. Expected, and consistent with
the coverage gap; it only proves train → checkpoint → rollout → success rate works.
Rollout log: `outputs/rollout/20261204-155540.jsonl`.

## Datasets

| Dataset | Task variant | Target episodes | Purpose |
|---|---|---|---|
| `cup_v1` | default | 35 → ~130 | before |
| `cup_aligned_v1` | `-EvalAligned-v0` | ~100 | after |
| `cutlery_v1` | default | 16 → ~80 | before |
| `toy_v1` | default | 16 (probe) → ~80 | before |

Backup of cup_v1's first 35 episodes: `<scratchpad>/cup_v1_backup_35ep`.

## Verified predictions

The collection/evaluation area table in `01_coverage_gap.md` is confirmed by recorded
data in two tasks: cup (blue_cup, pink_cup) and cutlery (knife [6.756,6.849]×[3.000,3.093]
vs graded [6.90,7.00]×[3.10,3.20]; fork [7.121,7.146]×[3.020,3.047] vs graded
[7.00,7.10]×[3.00,3.10]) — both cutlery objects land entirely outside the graded area.

## Next

1. Collect the eval-aligned datasets for cutlery and toy blocks once their before sets are done.
2. Train the real policies (ACT, 100k steps) per dataset; before/after must match in
   policy type, steps and episode count for the comparison to be fair.
3. Rollout 50 rounds each; ingest + verify + compare in the store.
4. Report: 15 pages, English, section order per spec §6.3.

Spec files: `my_specs/<task>/` (9 files, areas set to the evaluation ranges).

## generate.py --num_demos semantics (cost me one wasted run)

`episodes = list(range(num_demos))` -- `--num_demos` is the number of **attempts**,
not successful episodes. With `--resume`, the attempt index starts at the dataset's
current episode count, so

    actual attempts = num_demos - episodes already in the dataset

and `--num_demos` below that count exits immediately ("nothing to do"). Always pass
the *target total*, not the increment. Attempts are rounded up to whole rounds of
`--num_envs`.
