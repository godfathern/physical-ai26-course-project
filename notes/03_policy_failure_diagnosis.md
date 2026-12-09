# Why the trained policies score ~0%, and what it does (and does not) say about coverage

Both cup-stacking policies -- `act_cup_before` (105 episodes, default collection
ranges) and `act_cup_after` (79 episodes, evaluation-aligned ranges) -- score 0/50
in `eval/cup_stacking_eval.py`. This note records how that was diagnosed, because
the obvious reading ("the before policy fails because of the coverage gap") turns
out not to be supported.

## What was ruled out

| Hypothesis | Check | Result |
|---|---|---|
| Training did not converge | final loss | 0.026 (before), 0.030 (after) |
| Dataset unreadable / truncated | `LeRobotDataset` load | 79 ep / 47,005 frames, OK |
| State dim or joint order mismatch | collection vs. rollout both read the `joint_pos` obs term | identical 9-dim order |
| Action dim mismatch | 8-dim both sides, passed through unchanged | OK |
| Image channel order (RGB/BGR) | dumped a training frame | colours correct, not swapped |
| Camera pose differs between training and evaluation | compared `scene.front.offset` and `focal_length` | identical (7.80362, 6.78599, 1.1197), focal 18.14756 |
| Robot start pose / gripper effort differs | compared `init_state.joint_pos`, `dynamic_reset_gripper_effort_limit` | identical |
| Success criterion is unreachable | measured the final offset in all 79 successful demos | 79/79 satisfy it (see below) |

## The success criterion is tight, but correct

`eval/cup_stacking_eval.py` terminates with success when the blue cup's root is
within `xy_tolerance = 0.02` m of the pink cup's root in x and y, and
`z_range = (0.08, 0.10)` m above it.

Measured over the last frame of all 79 successful demos in `cup_aligned_v1`:

| quantity | demo value | graded window |
|---|---|---|
| z offset | 0.0912 -- 0.0925 m (mean 0.0921) | 0.08 -- 0.10 |
| max(abs(dx), abs(dy)) | 0.0015 -- 0.0197 m (mean 0.0090) | <= 0.02 |

So the criterion is satisfiable, and the scripted policy satisfies it every time.
But its own placement scatter already spans half the xy window, and its worst
demo clears the threshold by 0.0003 m. A learned policy has to reproduce the
demonstrator's precision, not merely perform the task.

## The policy does perform the task, just rarely

Rolled out in its *own* training environment (`EvalAligned`), `act_cup_after`
scores 1/20. Video of three episodes (`--save_video`, added to `scripts/rollout.py`)
shows the arm reaching, closing on the blue cup, lifting it and moving it over the
pink cup. The one success took 373 frames (6.2 s of a 20 s budget). The failures
are not flailing: they are the same motion, ending a few centimetres off.

## In-distribution control: the gap is not the cause

| checkpoint | rollout environment | horizon | success |
|---|---|---|---|
| act_cup_before | eval file | 100 | 0/50 |
| act_cup_after | eval file | 100 | 0/50 |
| act_cup_before | its own training env | 100 | 0/20 |
| act_cup_after | its own training env | 100 | 0/20 |
| act_cup_after | its own training env | 20 | 1/20 |
| act_cup_after | eval file | 20 | 0/20 |

Both policies fail *inside their own training distribution* at the same rate as
outside it. Whatever the coverage gap does, it is not what produces the 0% --
the policies have not learned the task to the precision the grader requires, and
that deficit dominates any distribution-shift effect. **The before/after success
rates cannot be used as evidence for the coverage argument.**

## Failure breakdown, graded environment (act_cup_after, horizon 20, n=20)

Final blue-pink offset logged per episode (added to `scripts/rollout.py`):

| class | count |
|---|---|
| cup never moved onto the target (dz ~ 0.25 cm, dxy 10--31 cm) | 15 |
| cup knocked off the table (dz ~ -6 cm) | 5 |
| near miss (correct height, xy outside tolerance) | 0 |

No near misses: when it fails, it fails early, not at the placement. This is
consistent with the video -- the one success completes cleanly, and a failed
grasp cannot be recovered within the episode.

## Open question, and the control that answers it

Is ~80 demonstrations simply too thin to cover a 20 cm x 20 cm x 20 cm x 20 cm
object-position space (two cups, each jittered +/- 10 cm)?

`HCIS-CupStacking-SingleArm-Fixed-v0` (`cup_stacking_fixed_env_cfg.py`) freezes
every randomized factor: both cups at a fixed pose, constant lighting, name-form
instruction only. A policy trained on it only has to reproduce one trajectory.

- If it reaches a high success rate, the before/after failures are about
  demonstration density over the factor space, and the coverage argument can be
  made quantitatively (success as a function of how densely the sampled region is
  covered) rather than through a 0%-vs-0% comparison.
- If it also fails, the fault is in the learning setup itself (ACT
  hyper-parameters, 60 Hz control rate, 595-frame episodes), and that has to be
  fixed before any coverage claim can be measured at all.

## Two fixes made to `scripts/rollout.py` along the way

1. Headless support: `omni.ui` and `omni.kit.viewport.utility` are imported
   conditionally, since the dual viewports are a human-facing convenience and the
   policy's observations come from Camera sensors. Headless rollout also needs
   `--enable_cameras`. Headless is several times faster than the GUI path.
2. Log filenames now include the PID. They were timestamped to the second, so two
   rollouts started in the same second wrote interleaved lines into one file and
   corrupted it (this destroyed the first in-distribution control run).
