"""Render the scripted throw from a wide "showcase" camera, for watching only (G10, branch swing-toy).

The dataset's front camera is framed for pick-and-place at table height: during the wind-up and the
swing the hand and the block are above its picture. This script moves the env's front camera to a wide
viewpoint (nothing here is recorded into a dataset) and writes the rendered frames to an MP4.

Usage on Brev (simulator environment, from the repo root):

    # 1. Preview one viewpoint (one PNG); run once per --view to pick a framing
    python tools/throw_showcase_video.py --preview outputs/showcase_preview --view side --headless --enable_cameras

    # 2. Video: run episodes until all three blocks land in the box, one MP4 per episode
    python tools/throw_showcase_video.py --out outputs/showcase --view diag --headless --enable_cameras

Viewpoints are (camera position, point looked at, focal length in mm), world frame. The robot base is at
(3.3, 0.35), the box at (3.3, 1.32); the throw flies along +y at x = 3.3, up to z = 1.55.
"""

import argparse
import math
import os

from isaaclab.app import AppLauncher

VIEWS = {
    "side": ((5.2, 0.85, 1.0), (3.3, 0.85, 1.0), 26.0),
    "diag": ((4.9, 1.75, 1.3), (3.3, 0.85, 1.0), 16.0),
    "diag_far": ((4.9, 2.35, 1.55), (3.3, 0.85, 0.95), 16.0),
    "side_left": ((1.4, 0.85, 1.0), (3.3, 0.85, 0.98), 16.0),
}

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="HCIS-ToyBlocksThrow-SingleArm-v0")
parser.add_argument("--view", default="side", choices=sorted(VIEWS))
parser.add_argument("--preview", default="", help="folder: save one PNG per viewpoint after the reset and exit")
parser.add_argument("--out", default="outputs/showcase", help="folder for the MP4 files")
parser.add_argument("--max_episodes", type=int, default=4, help="stop after this many episodes")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--seed", type=int, default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(vars(args_cli)).app

import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import simulator.tasks  # noqa: E402,F401
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from simulator.datagen.state_machine.toy_blocks_throw import ToyBlocksThrowStateMachine  # noqa: E402


def look_at_quat_world(pos, target) -> tuple[float, float, float, float]:
    """(w, x, y, z) for the "world" camera convention (looks along +x, +z up) aimed from pos at target."""
    dx, dy, dz = (t - p for t, p in zip(target, pos))
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))  # rotation about +y; positive tilts the view down
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    # q_yaw(z) * q_pitch(y)
    return (cy * cp, -sy * sp, cy * sp, sy * cp)


def frame(env) -> np.ndarray:
    rgb = env.scene["front"].data.output["rgb"][0]
    return rgb[..., :3].cpu().numpy().astype(np.uint8)


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.use_teleop_device("keyboard")
    env_cfg.seed = args_cli.seed if args_cli.seed is not None else int.from_bytes(os.urandom(2), "little")
    env_cfg.recorders = None
    front = env_cfg.scene.front
    front.width, front.height = args_cli.width, args_cli.height
    front.spawn.focal_length = VIEWS[args_cli.view][2]
    front.offset.pos = VIEWS[args_cli.view][0]
    front.offset.rot = look_at_quat_world(*VIEWS[args_cli.view][:2])
    front.offset.convention = "world"

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    sm = ToyBlocksThrowStateMachine()
    sm.setup(env)
    env.reset()
    sm.reset()

    if args_cli.preview:
        os.makedirs(args_cli.preview, exist_ok=True)
        for _ in range(30):  # let the renderer settle
            env.step(sm.get_action(env))
            sm.advance()
        path = os.path.join(args_cli.preview, f"{args_cli.view}.png")
        imageio.imwrite(path, frame(env))
        print(f"[showcase] wrote {path}")
        env.close()
        return

    os.makedirs(args_cli.out, exist_ok=True)
    with torch.inference_mode():  # env.reset() too: its tensors were made in inference mode
        record_until_success(env, sm)
    env.close()


def record_until_success(env, sm) -> None:
    for episode in range(args_cli.max_episodes):
        path = os.path.join(args_cli.out, f"throw_{args_cli.view}_ep{episode}.mp4")
        writer = imageio.get_writer(path, fps=60, codec="libx264", quality=8, macro_block_size=8)
        while not sm.is_episode_done:
            sm.pre_step(env)
            env.step(sm.get_action(env))
            sm.advance()
            writer.append_data(frame(env))
        writer.close()
        success = bool(sm.success_mask(env).bool().all())
        print(f"[showcase] episode {episode}: {'SUCCESS' if success else 'fail'} -> {path}")
        if success:
            final = os.path.join(args_cli.out, f"throw_{args_cli.view}_success.mp4")
            os.replace(path, final)
            print(f"[showcase] success video: {final}")
            break
        env.reset()
        sm.reset()


if __name__ == "__main__":
    main()
    simulation_app.close()
