# Throw task (branch `swing-toy`)

The robot picks each toy block like the course task, then **throws** it overhand into the storage box,
which is moved to about 0.97 m from the robot base (the course box is 0.54 m away).

| | |
|---|---|
| Task id | `HCIS-ToyBlocksThrow-SingleArm-v0` |
| Scene | [toy_blocks_throw_env_cfg.py](../packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_throw_env_cfg.py) |
| Scripted thrower | [toy_blocks_throw.py](../packages/simulator/src/simulator/datagen/state_machine/toy_blocks_throw.py) |
| Release physics | [throw_planning.py](../packages/simulator/src/simulator/datagen/state_machine/throw_planning.py) |
| Tests | `tests/test_toy_blocks_throw.py` (in `make test`) |

How it throws: after the lift, the arm moves to a wind-up pose (raised over its base, pointed at the box)
and swings forward in one vertical plane. During the swing it predicts, every step, where the held block
would land if released now, and opens the gripper when that point reaches the box.

**Not tested in Isaac Sim yet.** The swing was designed with the Franka's kinematics only. Do step 1
before recording anything.

## 1. Watch it and tune it (no recording)

On Brev, in tmux, with the sim environment active (`source scripts/sim_env.sh`):

```bash
python scripts/datagen/generate.py --task HCIS-ToyBlocksThrow-SingleArm-v0 \
  --num_demos 5 --num_envs 1 --device cuda --enable_cameras --headless
```

Every throw prints one line, for example:

```
[throw] green_block: in box 1/1 envs | env 0: released at swing step 14/33 (predicted), speed 2.10 m/s,
predicted landing 0.972 m vs box 0.970 m; landed 0.985 m (box 0.970 m, IN)
```

| What the log shows | Fix |
|---|---|
| Lands short, every time | `export G10_THROW_AIM_BIAS=0.05` (aim 5 cm deeper), try again |
| Lands long, every time | `export G10_THROW_AIM_BIAS=-0.05` |
| `fallback (prediction never reached the box)` | The swing is too slow: `export G10_THROW_SWING_S=0.45` |
| Lands near the box but bounces out | Lower the speed: `G10_THROW_SWING_S=0.65`, or try `G10_THROW_AIM_BIAS=-0.03` |
| Block drops before the swing | The grip slips: look at the wind-up in noVNC (run without `--headless`) |
| Released late every time | Increase the gripper look-ahead: `export G10_THROW_LEAD_S=0.05` |

Target: at least about half of the episodes with all 3 blocks in the box. The episode stops early when a
block misses, so failed tries are short.

To watch it, open noVNC (port 6080) and run the same command without `--headless`.

## 2. Record demos

Use the same environment variables as in step 1. Only successful episodes are saved:

```bash
python scripts/datagen/generate.py --task HCIS-ToyBlocksThrow-SingleArm-v0 \
  --num_demos 60 --num_envs 1 --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id <hf_user>/toy_throw_v1
```

## 3. Train and evaluate

Train ACT as in [lerobot_training.md](lerobot_training.md) on `<hf_user>/toy_throw_v1`. For the fast
swing, a shorter `--policy.n_action_steps` (for example 20) lets the policy react during the throw.
Then run `scripts/rollout.py` on `HCIS-ToyBlocksThrow-SingleArm-v0` with `--save_video` (see
[rollout.md](rollout.md)).
