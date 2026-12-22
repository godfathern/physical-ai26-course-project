"""DIAGNOSTIC / PRESENTATION ONLY -- NOT the graded evaluation. G10, 2026-12-20.

Why this exists
  Our episode videos come from the policy's own `front` camera (640x480, close to the table), so they show
  only a corner of the scene. For the poster's demo video we want a wide, third-person view of the whole
  room (robot, table, box, window), like a teammate's side recording.

What changes vs the graded task
  ONE extra camera, `showcam`, is added to the scene. It is NOT part of any observation group, so the
  policy never sees it: the policy inputs (front + wrist cameras, joint states), the layouts, the lighting,
  the episode length and the success check are exactly those of the parent task.
  Two variants:
    Diag-ToyBlocks-Showcam-v0      graded task (official layout ranges)
    Diag-ToyBlocks-ShowcamWide-v0  dev-wide task (block positions over the wide region, Layout C excluded)
  Record with diag/rollout_showcam.py --video_camera showcam.
"""

import math
import sys
from pathlib import Path

import gymnasium as gym
import isaaclab.sim as sim_utils
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _heldout_common as hc  # noqa: E402

# Camera placement in world coordinates (metres). The robot base is at (3.3, 0.35), the table and box lie
# in front of it towards +y. The camera stands on the +x side and looks back towards -x, so the robot
# appears on the left and the box on the right.
SHOW_EYE = (5.6, 0.6, 1.2)
SHOW_TARGET = (3.4, 0.62, 0.8)
SHOW_SIZE = (1280, 720)
SHOW_FOCAL_MM = 24.0  # horizontal aperture 20.955 mm -> about 47 degrees; chosen from test frames on 12/20
# Optional overrides for placing the camera, e.g. G10_SHOW_EYE="6,0.7,1.2" G10_SHOW_TARGET="3.4,0.7,0.7" G10_SHOW_FOCAL=20
import os as _os
_f = lambda k, d: tuple(float(v) for v in _os.environ[k].split(",")) if k in _os.environ else d
SHOW_EYE, SHOW_TARGET = _f("G10_SHOW_EYE", SHOW_EYE), _f("G10_SHOW_TARGET", SHOW_TARGET)
SHOW_FOCAL_MM = float(_os.environ.get("G10_SHOW_FOCAL", SHOW_FOCAL_MM))


def _look_at_quat_world(eye, target):
    """Quaternion (w, x, y, z) for the 'world' camera convention (+x forward, +z up) looking eye -> target."""
    fx, fy, fz = (target[0] - eye[0], target[1] - eye[1], target[2] - eye[2])
    yaw = math.atan2(fy, fx)
    pitch = -math.atan2(fz, math.hypot(fx, fy))  # positive pitch about +y tilts +x downwards
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    # q = q_yaw(z) * q_pitch(y)
    return (cy * cp, -sy * sp, cy * sp, sy * cp)


def _add_showcam(cfg) -> None:
    w, h = SHOW_SIZE
    cfg.scene.showcam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/show_camera",
        offset=TiledCameraCfg.OffsetCfg(pos=SHOW_EYE, rot=_look_at_quat_world(SHOW_EYE, SHOW_TARGET), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=SHOW_FOCAL_MM, focus_distance=400.0, horizontal_aperture=20.955,
            clipping_range=(0.01, 50.0), lock_camera=True,
        ),
        width=w,
        height=h,
    )


@configclass
class ShowcamEnvCfg(hc.ta.ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _add_showcam(self)


@configclass
class ShowcamWideEnvCfg(hc.DevWideEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        _add_showcam(self)


TASK_ID = "Diag-ToyBlocks-Showcam-v0"
gym.register(id=TASK_ID, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
             kwargs={"env_cfg_entry_point": f"{__name__}:ShowcamEnvCfg"})
gym.register(id="Diag-ToyBlocks-ShowcamWide-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
             disable_env_checker=True, kwargs={"env_cfg_entry_point": f"{__name__}:ShowcamWideEnvCfg"})
