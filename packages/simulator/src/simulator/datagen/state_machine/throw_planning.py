"""Pure-torch helpers for the toy-blocks THROW state machine (no Isaac imports, so they unit-test on a laptop).

The thrower decides *when to open the gripper* from physics, not from a fixed time step: during the swing,
every step it takes the held block's current position and velocity, predicts where the block would land
if released now (a ballistic arc, no air drag), and opens the gripper as soon as that landing point
reaches the box. The swing itself only has to be fast enough for the predicted landing point to pass the
box at some moment; how much the arm lags its joint targets does not matter, because the decision reads
the block's real velocity.

All positions are world-frame metres, velocities m/s, shapes (num_envs, 3) unless stated otherwise.
"""

from __future__ import annotations

import math

import torch

GRAVITY = 9.81


def smoothstep(s: torch.Tensor | float) -> torch.Tensor:
    """0 -> 1 with zero slope at both ends (used for the slow, non-throwing joint moves)."""
    s = torch.as_tensor(s, dtype=torch.float32).clamp(0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def advance_ballistic(
    pos: torch.Tensor, vel: torch.Tensor, dt: float, g: float = GRAVITY
) -> tuple[torch.Tensor, torch.Tensor]:
    """Free-flight state ``dt`` seconds later.

    Note: predicting the landing point from a later point of the same free flight gives the same landing
    point, so this is NOT a way to account for the gripper delay; ``extrapolate_held`` is.
    """
    gvec = torch.zeros_like(vel)
    gvec[:, 2] = -g
    return pos + vel * dt + 0.5 * gvec * dt * dt, vel + gvec * dt


def extrapolate_held(
    pos: torch.Tensor, vel: torch.Tensor, acc: torch.Tensor, dt: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """State ``dt`` seconds later while the block is still IN THE HAND, moving with the hand's acceleration.

    After the gripper is told to open, the fingers take a few steps to let go; meanwhile the swing keeps
    accelerating the block. Predicting from this extrapolated state, instead of the current one, makes the
    block leave with the speed the prediction used (otherwise throws land long).
    """
    return pos + vel * dt + 0.5 * acc * dt * dt, vel + acc * dt


def ballistic_landing_xy(
    pos: torch.Tensor, vel: torch.Tensor, z_target: torch.Tensor | float, g: float = GRAVITY
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Where a block released at ``pos`` with ``vel`` crosses height ``z_target`` on the way down.

    Returns ``(land_xy (N, 2), flight_time (N,), valid (N,) bool)``. ``valid`` is False when the arc
    never reaches ``z_target`` (the block is already below it and moving up too slowly, or the time
    would be negative).
    """
    z_target = torch.as_tensor(z_target, dtype=pos.dtype, device=pos.device)
    a = -0.5 * g
    b = vel[:, 2]
    c = pos[:, 2] - z_target
    disc = b * b - 4.0 * a * c
    valid = disc >= 0.0
    # a < 0, so (-b - sqrt(disc)) / (2a) = (b + sqrt(disc)) / g is the later (descending) root.
    t = (-b - torch.sqrt(disc.clamp_min(0.0))) / (2.0 * a)
    valid = valid & (t > 0.0)
    land_xy = pos[:, :2] + vel[:, :2] * t.unsqueeze(-1)
    return land_xy, t, valid


def throw_progress(
    land_xy: torch.Tensor, base_xy: torch.Tensor, box_xy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance of the predicted landing point and of the box from the robot base, along base -> box.

    Returns ``(d_land (N,), d_box (N,))``. Measuring along the throw direction keeps the release
    decision one-dimensional: sideways aim comes from joint 1, which points the arm at the box.
    """
    to_box = box_xy - base_xy
    d_box = torch.linalg.norm(to_box, dim=-1)
    u = to_box / d_box.clamp_min(1e-6).unsqueeze(-1)
    d_land = ((land_xy - base_xy) * u).sum(dim=-1)
    return d_land, d_box


def release_decision(
    block_pos: torch.Tensor,
    block_vel: torch.Tensor,
    base_xy: torch.Tensor,
    box_xy: torch.Tensor,
    z_target: torch.Tensor | float,
    lead_s: float = 0.0,
    aim_bias: float = 0.0,
    block_acc: torch.Tensor | None = None,
    g: float = GRAVITY,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Should the gripper open now? Per env.

    ``lead_s`` is the time the fingers take to let go. The block is still held during that time, so the
    prediction starts from ``extrapolate_held(pos, vel, block_acc, lead_s)`` (``block_acc`` = the held
    block's current acceleration, e.g. from the velocity change over the last step; zeros if None).
    ``aim_bias`` shifts the aim point along the throw direction (positive = deeper into the box; tune it
    if throws land consistently short or long).

    Returns ``(release (N,) bool, d_land (N,), d_box (N,))``; ``d_land`` is NaN where there is no
    valid landing.
    """
    acc = torch.zeros_like(block_vel) if block_acc is None else block_acc
    pos, vel = extrapolate_held(block_pos, block_vel, acc, lead_s) if lead_s > 0.0 else (block_pos, block_vel)
    land_xy, _, valid = ballistic_landing_xy(pos, vel, z_target, g)
    d_land, d_box = throw_progress(land_xy, base_xy, box_xy)
    release = valid & (d_land >= d_box + aim_bias)
    d_land = torch.where(valid, d_land, torch.full_like(d_land, math.nan))
    return release, d_land, d_box


def aim_yaw(box_pos_root: torch.Tensor) -> torch.Tensor:
    """Joint-1 angle that points the arm's vertical plane at the box (box given in the robot root frame)."""
    return torch.atan2(box_pos_root[:, 1], box_pos_root[:, 0])
