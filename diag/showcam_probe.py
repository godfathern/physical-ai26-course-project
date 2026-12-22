"""G10 2026-12-20: save one frame of the `showcam` camera (and `front`) after reset, to place the demo camera.
Usage: .venv-sim/bin/python diag/showcam_probe.py --task diag/toy_blocks_showcam_eval.py --out DIR --headless --enable_cameras"""
import argparse
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(ap); args = ap.parse_args()
app = AppLauncher(vars(args)).app
import os, gymnasium as gym, numpy as np, torch, imageio.v2 as imageio
from isaaclab_tasks.utils import parse_env_cfg
import leisaac  # noqa: F401
import simulator.tasks  # noqa: F401
from simulator.tasks.external import resolve_task
tid = resolve_task(args.task); cfg = parse_env_cfg(tid, device=args.device, num_envs=1)
cfg.use_joint_position_actions(); cfg.seed = 42; cfg.recorders = None
env = gym.make(tid, cfg=cfg).unwrapped
for _ in range(10): app.update()
obs, _ = env.reset()
for _ in range(5): env.sim.render()
env.scene.update(dt=env.physics_dt)
os.makedirs(args.out, exist_ok=True)
for name in ("showcam", "front"):
    img = env.scene[name].data.output["rgb"][0].cpu().numpy().astype(np.uint8)
    imageio.imwrite(os.path.join(args.out, f"{name}.png"), img); print("saved", name, img.shape, flush=True)
env.close(); app.close()
