"""G10 extra (branch swing-toy): scripted Franka that THROWS each toy block into the storage box.

Task: ``HCIS-ToyBlocksThrow-SingleArm-v0`` (box moved ~0.97 m from the robot base, see
``tasks/toy_blocks_collection/toy_blocks_throw_env_cfg.py``).

Per block (9 phases, 60 Hz steps):

    0 hover      250  IK, gripper down, above the block          (course pick, unchanged)
    1 approach   100  IK, down to the grasp height               (course pick, unchanged)
    2 grasp       30  close the gripper                          (course pick, unchanged)
    3 lift       100  IK, lift 0.4 m                             (course pick, unchanged)
    4 wind-up    150  joint space, smooth move to the wind-up pose: arm raised over the base, pointed at the box
    5 settle      20  hold the wind-up pose (let the arm and the block stop swaying)
    6 swing       45  joint space, overhand swing towards the box; the gripper opens at the release moment,
                      and the arm stops once the fingers have had time to open (RELEASE_LEAD_S)
    7 flight      90  hold that stopped pose, gripper open, watch the block land; judge it
    8 return     120  joint space, smooth move back to the rest pose

The swing (phases 4-6) is a straight line in joint space, from WINDUP to FOLLOW for joints 2, 4 and 6, with
joint 1 turned to face the box and joints 3, 5 at 0, so the arm moves in one vertical plane through the box.
The poses were chosen offline with the Franka's kinematics (DH parameters, joint speed limits): commanded at
full speed, the predicted landing point passes the box early in the swing; at 70% of that speed (the arm
lagging its targets) it still reaches the box, later in the swing. Release point: 0.1-0.4 m in front of the
base, ~1.4-1.5 m above the floor, block speed ~1.5-2 m/s, fingers pointing ~40 deg from the block's velocity.

**When to let go is decided from physics, every step** (``throw_planning.release_decision``): take the held
block's real position, velocity and acceleration, look ahead by the time the fingers take to open (the block is
still being accelerated by the swing meanwhile), predict its ballistic landing point from there, and open the
gripper as soon as that point reaches the box. So the release adapts to however fast the arm really moved. If it never reaches the
box, the gripper opens at the end of the swing anyway (that throw will fall short; the log says "fallback").

Why the arm stops after the release: during the swing the hand travels on a curve that falls away at only
~5 m/s^2, slower than the released block falls (9.8 m/s^2). Swinging on, the hand stayed under the block and
carried it for ~0.5 s, and the block slid off the fingers sideways (Brev trace, 2026-12-19: landed 0.98 m
out, right distance, but 0.23 m to the side of the box). Stopped, the hand lets the block fly away from it.
The fingers open across the throw plane, which is the clean exit: the block leaves through the gripper's
open side, not through a finger.

Round 3 (Brev trace, 2026-12-20): the fingers let go ~2 steps after the command, but a stop target taken
from the swing's schedule lay AHEAD of the lagging arm, so the arm kept moving to reach it and pushed the
block for ~16 steps (1.1 -> 1.9 m/s, landing 0.2-0.5 m long), or caught up and hit it again. Now the stop
target is the arm's measured joint position minus G10_THROW_BRAKE of the swing: it brakes.

Missed grasps: the course pick misses the bridge about 1 time in 3-4 (the block squirts out as the fingers
close; position and grasp angle do not explain it). When the fingers close on nothing (every env), the
pick goes back to hovering above the block and tries again, up to MAX_GRASP_RETRIES times per block.

After each throw, a block that did not land in the box marks that env as failed; when every env has failed,
the episode ends early, so failed attempts cost less collection time.

Tuning on Brev, without recording (see docs/throw_task.md): each throw prints one ``[throw]`` line with the
release speed, the predicted and the actual landing distance. Environment variables adjust it without
editing code:

    G10_THROW_AIM_BIAS  metres added to the aim distance (default 0.0; + if throws land short, - if long)
    G10_THROW_LEAD_S    seconds the fingers take to let go (default 0.033 = 2 steps, measured on Brev;
                        larger = releases earlier = shorter throws)
    G10_THROW_BRAKE     after the fingers let go, the arm's target is set this fraction of the swing BEHIND
                        where the arm actually is, so it brakes away from the block (default 0.15)
    G10_THROW_SWING_S   swing duration in seconds (default 0.56; smaller = faster swing = longer throws)
    G10_THROW_TRACE     file path: append one JSON line per step of every swing and flight for env 0
                        (block position, velocity, acceleration, predicted landing, gripper state), to
                        calibrate the numbers above from what really happened
"""

from __future__ import annotations

import json
import math
import os

import torch
from isaaclab.utils.math import quat_apply, quat_inv

from . import toy_blocks_collection as base
from .throw_planning import aim_yaw, release_decision, smoothstep, throw_progress
from .toy_blocks_collection import ToyBlocksCollectionStateMachine

# Planar swing, joints (panda_joint2, panda_joint4, panda_joint6), radians. Within the Franka limits
# (j2 +-1.76, j4 -3.07..-0.07, j6 -0.02..3.75) with >= 0.1 rad margin.
# Round 2 (2026-12-20): the first design (-0.30, -0.25, 3.65) -> (0.60, -0.55, 3.05) had the fingers pointing
# ~78 deg away from the block's velocity at release, so the block left across the hand and hit it (Brev runs:
# block carried by the hand, or knocked onto the robot / the floor). This one is the best the kinematics allow
# while still reaching the box at 70% of the commanded speed (the speed the arm reached in those runs): fingers
# ~43 deg from the velocity at release (70% speed), ~36 deg at full speed.
WINDUP_J246 = (-0.75, -0.60, 2.30)
FOLLOW_J246 = (0.45, -0.90, 2.70)
THROW_J7 = math.pi / 4.0  # wrist roll during the swing (the rest pose's value)

SWING_S = float(os.environ.get("G10_THROW_SWING_S", "0.56"))
RELEASE_LEAD_S = float(os.environ.get("G10_THROW_LEAD_S", str(2.0 / 60.0)))
BRAKE_FRAC = float(os.environ.get("G10_THROW_BRAKE", "0.15"))
MAX_GRASP_RETRIES = 2
EMPTY_GRIPPER_M = 0.005  # each finger closer than this to 0 = closed on nothing
RETRY_HOVER_STEP = 150  # a retry re-enters the hover phase here (100 of its 250 steps left)
AIM_BIAS = float(os.environ.get("G10_THROW_AIM_BIAS", "0.0"))
TRACE_PATH = os.environ.get("G10_THROW_TRACE", "")
# Per-block aim correction (m, added to AIM_BIAS), measured on Brev in round 3 (25 throws): with no
# correction the green bridge landed at the box centre (0.97 m) but the blue cylinder ~0.07 m and the red
# triangle ~0.06 m short, still inside the box (it spans ~0.82-1.11 m) but close to the near wall.
AIM_BIAS_PER_OBJECT: dict[str, float] = {"green_block": 0.0, "blue_block": 0.05, "red_block": 0.04}
LAND_Z_ABOVE_BOX = 0.05  # predicted landing height: 5 cm above the box bottom (inside its 11 cm walls)
MIN_SWING_STEPS_BEFORE_RELEASE = 3

(
    PH_HOVER,
    PH_APPROACH,
    PH_GRASP,
    PH_LIFT,
    PH_WINDUP,
    PH_SETTLE,
    PH_SWING,
    PH_FLIGHT,
    PH_RETURN,
) = range(9)
PHASE_DURATIONS = (250, 100, 30, 100, 150, 20, 45, 90, 120)
PHASES_PER_OBJECT = len(PHASE_DURATIONS)
PHASE_NAMES = ("hover", "approach", "grasp", "lift", "windup", "settle", "swing", "flight", "return")


class ToyBlocksThrowStateMachine(ToyBlocksCollectionStateMachine):
    """Pick each block like the course state machine, then throw it into the box (see module docstring)."""

    MAX_STEPS: int = len(base._OBJECT_NAMES) * sum(PHASE_DURATIONS) + 100

    def __init__(self) -> None:
        super().__init__()
        self._events_dt = list(PHASE_DURATIONS) * len(base._OBJECT_NAMES)
        self._throw_count: int = 0  # throws so far in this run (not reset per episode), for the trace file
        self._clear_throw_state()

    def _clear_throw_state(self) -> None:
        self._q_phase_start: torch.Tensor | None = None  # (num_envs, 7) arm joints when a joint move began
        self._aim_j1: torch.Tensor | None = None  # (num_envs,)
        self._released: torch.Tensor | None = None  # (num_envs,) bool, gripper opened in this throw
        self._failed: torch.Tensor | None = None  # (num_envs,) bool, a block missed the box this episode
        self._release_note: str = ""
        self._prev_block_vel: torch.Tensor | None = None  # (num_envs, 3), for the held block's acceleration
        self._release_s: torch.Tensor | None = None  # (num_envs,) swing progress at release (inf = not yet)
        self._stop_pose: torch.Tensor | None = None  # (num_envs, 7) where the arm stops after the release
        self._stopped: torch.Tensor | None = None  # (num_envs,) bool, the arm is braking / stopped
        self._grasp_retries: int = 0  # retries used for the current block

    # ------------------------------------------------------------------
    # StateMachineBase interface
    # ------------------------------------------------------------------

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        n, device = env.num_envs, env.device
        obj_name = base._OBJECT_NAMES[self._current_object_idx]
        phase = self._event % PHASES_PER_OBJECT

        if self._step_count == 0 and self._event == 0:
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()
        if self._failed is None or self._failed.shape[0] != n:
            self._failed = torch.zeros(n, dtype=torch.bool, device=device)

        if phase not in (PH_SWING, PH_FLIGHT):  # those two log richer rows themselves
            self._trace_pose(env, obj_name, phase)

        if phase <= PH_LIFT:
            action = self._pick_action(env, phase, obj_name)
            if phase == PH_GRASP and self._step_count == self._events_dt[self._event] - 1:
                self._maybe_retry_grasp(env, obj_name)
            return action

        close = base._constant_gripper(n, device, base._GRIPPER_CLOSE)
        open_ = base._constant_gripper(n, device, base._GRIPPER_OPEN)

        if phase == PH_WINDUP:
            if self._step_count == 0:
                self._q_phase_start = self._arm_joint_pos(robot).clone()
                self._aim_j1 = self._aim_joint1(env)
                self._released = torch.zeros(n, dtype=torch.bool, device=device)
                self._release_note = ""
                self._prev_block_vel = None
                self._release_s = None
                self._stop_pose = None
                self._stopped = None
                self._throw_count += 1
            s = smoothstep(self._step_count / max(self._events_dt[self._event] - 1, 1)).to(device)
            windup = self._planar_pose(WINDUP_J246, n, device)
            target = self._q_phase_start + (windup - self._q_phase_start) * s
            gripper = close
        elif phase == PH_SETTLE:
            target = self._planar_pose(WINDUP_J246, n, device)
            gripper = close
        elif phase == PH_SWING:
            target, gripper = self._swing_step(env, obj_name, n, device)
        elif phase == PH_FLIGHT:
            target = self._stop_pose if self._stop_pose is not None else self._planar_pose(FOLLOW_J246, n, device)
            gripper = open_
            block = env.scene[obj_name].data
            box_pos = env.scene[base._STORAGE_BOX_NAME].data.root_pos_w[0]
            self._trace(
                "flight", obj_name, block.root_pos_w[0], block.root_lin_vel_w[0],
                box=[round(float(x), 4) for x in box_pos],
            )
            if self._step_count == self._events_dt[self._event] - 1:
                self._judge_throw(env, obj_name)
        else:  # PH_RETURN
            if self._step_count == 0:
                self._q_phase_start = self._arm_joint_pos(robot).clone()
            s = smoothstep(self._step_count / max(self._events_dt[self._event] - 1, 1)).to(device)
            rest = self._rest_joint_pos[:, self._arm_joint_ids]
            target = self._q_phase_start + (rest - self._q_phase_start) * s
            gripper = open_

        target = self._clamp_arm_joint_pos(robot, target)
        return torch.cat([target, gripper], dim=-1)

    def advance(self) -> None:
        if self._episode_done:
            return
        self._step_count += 1
        if self._step_count < self._events_dt[self._event]:
            return
        self._event += 1
        self._step_count = 0
        if self._event >= len(self._events_dt):
            self._episode_done = True
            return
        new_obj_idx = self._event // PHASES_PER_OBJECT
        if new_obj_idx != self._current_object_idx:
            self._current_object_idx = new_obj_idx
            self._grasp_retries = 0
            self._initial_ee_pos_w = None
            self._gripper_down_yaw_w = None
            self._gripper_down_yaw_offset_w = None

    def reset(self) -> None:
        super().reset()
        self._clear_throw_state()

    # ------------------------------------------------------------------
    # Phases
    # ------------------------------------------------------------------

    def _pick_action(self, env, phase: int, obj_name: str) -> torch.Tensor:
        """Phases 0-3: the course state machine's pick (same targets, same per-object grasp tuning)."""
        robot = env.scene["robot"]
        n, device = env.num_envs, env.device
        obj_pos_w = env.scene[obj_name].data.root_pos_w.clone()
        obj_quat_w = env.scene[obj_name].data.root_quat_w.clone()
        target_quat_w = self._gripper_down_quat_w(
            obj_quat_w, n, device, obj_quat_w.dtype, yaw_offset=base._GRASP_YAW_OFFSET_PER_OBJECT.get(obj_name, 0.0)
        )
        grasp_anchor_w = base._retreat_xy_toward(
            obj_pos_w, robot.data.root_pos_w.clone(), base._GRASP_RETREAT_PER_OBJECT.get(obj_name, 0.0)
        )
        dx, dy = base._GRASP_XY_OFFSET_PER_OBJECT.get(obj_name, (0.0, 0.0))
        grasp_anchor_w[:, 0] += dx
        grasp_anchor_w[:, 1] += dy

        if phase == PH_HOVER:
            target_pos_w, gripper = self._phase_move_above_object(obj_pos_w, n, device)
        elif phase == PH_APPROACH:
            target_pos_w, gripper = self._phase_approach_object(grasp_anchor_w, n, device)
        elif phase == PH_GRASP:
            target_pos_w, gripper = self._phase_grasp(
                grasp_anchor_w, n, device, z_offset=base._GRASP_Z_AT_CLOSE_PER_OBJECT.get(obj_name, 0.0)
            )
        else:
            target_pos_w, gripper = self._phase_lift(obj_pos_w, n, device)
        return self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper)

    def _swing_step(self, env, obj_name: str, n: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        dt = float(getattr(env, "step_dt", 1.0 / 60.0))
        swing_steps = min(max(int(round(SWING_S / dt)), 1), self._events_dt[self._event] - 5)
        s = min(self._step_count / swing_steps, 1.0)
        windup = self._planar_pose(WINDUP_J246, n, device)
        follow = self._planar_pose(FOLLOW_J246, n, device)
        if self._release_s is None or self._release_s.shape[0] != n:
            self._release_s = torch.full((n,), math.inf, device=device)

        block = env.scene[obj_name]
        box_pos = env.scene[base._STORAGE_BOX_NAME].data.root_pos_w
        vel = block.data.root_lin_vel_w
        acc = torch.zeros_like(vel) if self._prev_block_vel is None else (vel - self._prev_block_vel) / dt
        self._prev_block_vel = vel.clone()
        release, d_land, d_box = release_decision(
            block.data.root_pos_w,
            vel,
            env.scene["robot"].data.root_pos_w[:, :2],
            box_pos[:, :2],
            box_pos[:, 2] + LAND_Z_ABOVE_BOX,
            lead_s=RELEASE_LEAD_S,
            aim_bias=AIM_BIAS + AIM_BIAS_PER_OBJECT.get(obj_name, 0.0),
            block_acc=acc,
        )
        last_step = self._step_count >= self._events_dt[self._event] - 1
        if self._step_count < MIN_SWING_STEPS_BEFORE_RELEASE:
            release = torch.zeros_like(release)
        if last_step:
            release = torch.ones_like(release)  # fallback: never carry the block into the follow-through

        newly = release & ~self._released
        if bool(newly[0].item()):
            speed = float(torch.linalg.norm(block.data.root_lin_vel_w[0]).item())
            how = "fallback (prediction never reached the box)" if last_step else "predicted"
            self._release_note = (
                f"released at swing step {self._step_count}/{swing_steps} ({how}), speed {speed:.2f} m/s, "
                f"predicted landing {float(d_land[0]):.3f} m vs box {float(d_box[0]):.3f} m"
            )
        self._released = self._released | release
        self._release_s = torch.where(newly, torch.full_like(self._release_s, s), self._release_s)
        # Keep swinging while the fingers open (the release prediction assumed it), then brake: the target
        # goes BEHIND the arm's measured position, so the lagging arm slows down instead of catching up
        # with the block.
        lead_frac = RELEASE_LEAD_S / dt / swing_steps
        if self._stopped is None or self._stopped.shape[0] != n:
            self._stopped = torch.zeros(n, dtype=torch.bool, device=device)
            self._stop_pose = torch.zeros(n, 7, device=device)
        start_braking = (s >= self._release_s + lead_frac) & ~self._stopped
        if bool(start_braking.any()):
            brake = self._arm_joint_pos(env.scene["robot"]) - (follow - windup) * BRAKE_FRAC
            self._stop_pose = torch.where(start_braking.unsqueeze(-1), brake, self._stop_pose)
            self._stopped = self._stopped | start_braking
        swing_target = windup + (follow - windup) * s
        target = torch.where(self._stopped.unsqueeze(-1), self._stop_pose, swing_target)
        self._trace(
            "swing", obj_name, block.data.root_pos_w[0], vel[0], acc[0],
            d_land=float(d_land[0]), d_box=float(d_box[0]), released=bool(self._released[0]),
        )
        gripper = torch.where(
            self._released.unsqueeze(-1),
            base._constant_gripper(n, device, base._GRIPPER_OPEN),
            base._constant_gripper(n, device, base._GRIPPER_CLOSE),
        )
        return target, gripper

    def _maybe_retry_grasp(self, env, obj_name: str) -> None:
        """Last grasp step: if every env's fingers closed on nothing, hover above the block again and retry."""
        robot = env.scene["robot"]
        names = list(getattr(robot.data, "joint_names", []) or [])
        fingers = [i for i, nm in enumerate(names) if "finger" in nm]
        if not fingers or self._grasp_retries >= MAX_GRASP_RETRIES:
            return
        empty = (robot.data.joint_pos[:, fingers] < EMPTY_GRIPPER_M).all(dim=-1)
        if not bool(empty.all()):
            return
        self._grasp_retries += 1
        print(f"[throw] {obj_name}: grasp closed on nothing, retry {self._grasp_retries}/{MAX_GRASP_RETRIES}")
        self._event = self._current_object_idx * PHASES_PER_OBJECT + PH_HOVER
        self._step_count = RETRY_HOVER_STEP - 1  # advance() adds 1
        self._initial_ee_pos_w = None  # hover straight above the block's new position
        self._gripper_down_yaw_w = None  # new grasp angle draw
        self._gripper_down_yaw_offset_w = None

    def _judge_throw(self, env, obj_name: str) -> None:
        """End of the flight phase: did this block land in the box? Mark misses; end the episode if all missed."""
        origins = env.scene.env_origins
        box = env.scene[base._STORAGE_BOX_NAME].data.root_pos_w - origins
        p = env.scene[obj_name].data.root_pos_w - origins
        inside = (
            (p[:, 0] > box[:, 0] + base._SUCCESS_X_RANGE[0])
            & (p[:, 0] < box[:, 0] + base._SUCCESS_X_RANGE[1])
            & (p[:, 1] > box[:, 1] + base._SUCCESS_Y_RANGE[0])
            & (p[:, 1] < box[:, 1] + base._SUCCESS_Y_RANGE[1])
            & (p[:, 2] > box[:, 2] + base._SUCCESS_Z_RANGE[0])
            & (p[:, 2] < box[:, 2] + base._SUCCESS_Z_RANGE[1])
        )
        self._failed = self._failed | ~inside
        base_xy = env.scene["robot"].data.root_pos_w[:, :2] - origins[:, :2]
        d_actual, d_box = throw_progress(p[:, :2], base_xy, box[:, :2])
        print(
            f"[throw] {obj_name}: in box {int(inside.sum())}/{env.num_envs} envs | env 0: {self._release_note}; "
            f"landed {float(d_actual[0]):.3f} m (box {float(d_box[0]):.3f} m, "
            f"{'IN' if bool(inside[0]) else 'MISS'})"
        )
        if bool(self._failed.all()):
            print("[throw] every env has missed a block: ending this episode early.")
            self._episode_done = True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _trace_pose(self, env, obj_name: str, phase: int) -> None:
        """Trace row for the pick / wind-up / return phases: block, hand (panda_hand) and finger opening."""
        if not TRACE_PATH:
            return
        robot = env.scene["robot"]
        block = env.scene[obj_name].data
        names = list(getattr(robot.data, "joint_names", []) or [])
        fingers = [i for i, nm in enumerate(names) if "finger" in nm]
        extra = {"hand": [round(float(x), 4) for x in self._ee_pos_w(robot)[0]]} if hasattr(robot.data, "body_pos_w") else {}
        if fingers:
            extra["fingers"] = [round(float(robot.data.joint_pos[0, i]), 4) for i in fingers]
        if phase in (PH_APPROACH, PH_GRASP):
            if self._gripper_down_yaw_offset_w is not None:
                extra["grasp_yaw_jitter"] = round(float(self._gripper_down_yaw_offset_w[0]), 4)
            if hasattr(block, "root_quat_w"):
                extra["block_yaw"] = round(float(base._yaw_from_quat_wxyz(block.root_quat_w[:1])[0]), 4)
        # The wind-up's first step counts the throw after this row is written; the pick phases come before
        # it. Label both with the coming throw.
        coming = phase < PH_WINDUP or (phase == PH_WINDUP and self._step_count == 0)
        self._trace(
            PHASE_NAMES[phase], obj_name, block.root_pos_w[0], block.root_lin_vel_w[0],
            throw=self._throw_count + (1 if coming else 0), **extra,
        )

    def _trace(self, phase: str, obj_name: str, pos, vel, acc=None, **extra) -> None:
        """Append one JSON line for env 0 to G10_THROW_TRACE (no-op when the variable is unset)."""
        if not TRACE_PATH:
            return
        row = {
            "throw": self._throw_count,
            "block": obj_name,
            "phase": phase,
            "step": self._step_count,
            "pos": [round(float(x), 4) for x in pos],
            "vel": [round(float(x), 4) for x in vel],
            "lead_s": RELEASE_LEAD_S,
            "aim_bias": AIM_BIAS,
            "swing_s": SWING_S,
        }
        if acc is not None:
            row["acc"] = [round(float(x), 3) for x in acc]
        row.update(extra)
        with open(TRACE_PATH, "a") as f:
            f.write(json.dumps(row) + "\n")

    def _planar_pose(self, j246: tuple[float, float, float], n: int, device) -> torch.Tensor:
        """Full 7-joint arm target: joint 1 aimed at the box, joints 2/4/6 from ``j246``, 3 and 5 at 0."""
        aim = self._aim_j1 if self._aim_j1 is not None else torch.zeros(n, device=device)
        q = torch.zeros(n, 7, device=device)
        q[:, 0] = aim
        q[:, 1] = j246[0]
        q[:, 3] = j246[1]
        q[:, 5] = j246[2]
        q[:, 6] = THROW_J7
        return q

    def _aim_joint1(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        box_w = env.scene[base._STORAGE_BOX_NAME].data.root_pos_w
        box_root = quat_apply(quat_inv(robot.data.root_quat_w), box_w - robot.data.root_pos_w)
        return aim_yaw(box_root)
