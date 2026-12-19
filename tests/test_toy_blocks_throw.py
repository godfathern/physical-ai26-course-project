"""Throw task (branch swing-toy): release physics, swing design and the state machine's throw phases.

No simulator: the release helpers are pure torch; the state machine is imported with IsaacLab and LeIsaac
stubbed and driven through its throw phases (wind-up, swing, flight) by a fake env. The pick phases (0-3)
are the course state machine's and need the real IK, so they are not run here.
"""

from __future__ import annotations

import ast
import importlib
import math
import re
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SIM_SRC = ROOT / "packages" / "simulator" / "src"
SM_DIR = SIM_SRC / "simulator" / "datagen" / "state_machine"
TOY_DIR = SIM_SRC / "simulator" / "tasks" / "toy_blocks_collection"


def _module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def _quat_inv(q):
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def _quat_apply(q, v):
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def _unused(*_a, **_k):
    raise AssertionError("not used by the throw phases")


@pytest.fixture()
def planning():
    import importlib.util

    spec = importlib.util.spec_from_file_location("throw_planning_under_test", SM_DIR / "throw_planning.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def throw_sm(monkeypatch):
    stubs = {
        "isaaclab": _module("isaaclab"),
        "isaaclab.utils": _module("isaaclab.utils"),
        "isaaclab.utils.math": _module(
            "isaaclab.utils.math",
            quat_apply=_quat_apply,
            quat_inv=_quat_inv,
            axis_angle_from_quat=_unused,
            matrix_from_quat=_unused,
            quat_from_euler_xyz=_unused,
            quat_mul=_unused,
        ),
        "leisaac": _module("leisaac"),
        "leisaac.datagen": _module("leisaac.datagen"),
        "leisaac.datagen.state_machine": _module("leisaac.datagen.state_machine"),
        "leisaac.datagen.state_machine.base": _module("leisaac.datagen.state_machine.base", StateMachineBase=object),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    for name in list(sys.modules):
        if name.startswith("simulator.datagen"):
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(SIM_SRC))
    return importlib.import_module("simulator.datagen.state_machine.toy_blocks_throw")


# --------------------------------------------------------------------------------------------------
# Fake env
# --------------------------------------------------------------------------------------------------

ROBOT_POS = (3.3, 0.35, 0.28)
ROBOT_QUAT = (0.7071068, 0.0, 0.0, 0.7071068)  # yaw +90 deg: the robot faces world +y
REST = (0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4, 0.04, 0.04)
LIMITS = ((-2.9, 2.9), (-1.76, 1.76), (-2.9, 2.9), (-3.07, -0.07), (-2.9, 2.9), (-0.02, 3.75), (-2.9, 2.9),
          (0.0, 0.04), (0.0, 0.04))


class _Scene(dict):
    pass


def _env(n: int, box_xy=(3.3, 1.32)):
    rows = lambda v: torch.tensor([list(v)] * n, dtype=torch.float32)  # noqa: E731
    robot = types.SimpleNamespace(
        data=types.SimpleNamespace(
            joint_names=[f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"],
            joint_pos=rows(REST),
            root_pos_w=rows(ROBOT_POS),
            root_quat_w=rows(ROBOT_QUAT),
            soft_joint_pos_limits=torch.tensor([list(LIMITS)] * n, dtype=torch.float32),
        )
    )
    scene = _Scene(robot=robot)
    for name in ("green_block", "blue_block", "red_block"):
        scene[name] = types.SimpleNamespace(
            data=types.SimpleNamespace(root_pos_w=rows((3.3, 0.35, 1.55)), root_lin_vel_w=torch.zeros(n, 3))
        )
    scene["storage_box"] = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=rows((*box_xy, 0.36348))))
    scene.env_origins = torch.zeros(n, 3)
    return types.SimpleNamespace(num_envs=n, device="cpu", step_dt=1.0 / 60.0, scene=scene)


def _sm(mod, env, event: int):
    sm = mod.ToyBlocksThrowStateMachine()
    sm._arm_joint_ids = list(range(7))
    sm._rest_joint_pos = torch.tensor([list(REST)] * env.num_envs)
    sm._event = event
    sm._step_count = 0
    return sm


def _run(sm, env, steps: int):
    out = []
    for _ in range(steps):
        out.append(sm.get_action(env))
        sm.advance()
    return out


# --------------------------------------------------------------------------------------------------
# Release physics
# --------------------------------------------------------------------------------------------------


def test_horizontal_throw_lands_where_the_textbook_says(planning) -> None:
    h, vx = 0.8, 2.0
    land, t, valid = planning.ballistic_landing_xy(
        torch.tensor([[0.0, 0.0, h]]), torch.tensor([[vx, 0.0, 0.0]]), 0.0
    )
    t_expected = math.sqrt(2 * h / planning.GRAVITY)
    assert bool(valid[0])
    assert float(t[0]) == pytest.approx(t_expected, rel=1e-5)
    assert float(land[0, 0]) == pytest.approx(vx * t_expected, rel=1e-5)


def test_no_landing_when_the_arc_never_reaches_the_target_height(planning) -> None:
    _, _, valid = planning.ballistic_landing_xy(torch.tensor([[0.0, 0.0, 0.1]]), torch.tensor([[1.0, 0.0, 0.5]]), 0.5)
    assert not bool(valid[0])
    release, d_land, _ = planning.release_decision(
        torch.tensor([[0.0, 0.0, 0.1]]), torch.tensor([[1.0, 0.0, 0.5]]),
        torch.zeros(1, 2), torch.tensor([[1.0, 0.0]]), 0.5,
    )
    assert not bool(release[0]) and math.isnan(float(d_land[0]))


def test_release_happens_once_the_predicted_landing_reaches_the_box(planning) -> None:
    pos = torch.tensor([[0.0, 0.0, 1.0]] * 3)
    vel = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])  # lands at 0.45, 0.90, 1.35 m
    release, d_land, d_box = planning.release_decision(pos, vel, torch.zeros(3, 2), torch.tensor([[0.9, 0.0]] * 3), 0.0)
    assert release.tolist() == [False, True, True]
    assert d_box.tolist() == pytest.approx([0.9] * 3)
    # aim_bias pushes the aim point deeper: now only the fastest throw qualifies.
    release, _, _ = planning.release_decision(
        pos, vel, torch.zeros(3, 2), torch.tensor([[0.9, 0.0]] * 3), 0.0, aim_bias=0.1
    )
    assert release.tolist() == [False, False, True]


def test_lead_time_predicts_from_the_state_after_the_gripper_delay(planning) -> None:
    pos, vel = torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([[2.0, 0.0, 1.0]])
    p2, v2 = planning.advance_ballistic(pos, vel, 0.1)
    assert p2[0].tolist() == pytest.approx([0.2, 0.0, 1.0 + 0.1 - 0.5 * planning.GRAVITY * 0.01], abs=1e-6)
    assert v2[0].tolist() == pytest.approx([2.0, 0.0, 1.0 - planning.GRAVITY * 0.1], abs=1e-6)
    # Same free flight, so the landing point does not move when predicted from a later point of the arc.
    a, _, _ = planning.ballistic_landing_xy(pos, vel, 0.0)
    b, _, _ = planning.ballistic_landing_xy(p2, v2, 0.0)
    assert a[0].tolist() == pytest.approx(b[0].tolist(), abs=1e-5)


def test_gripper_delay_accounts_for_the_swing_still_accelerating_the_block(planning) -> None:
    """While the fingers open, the hand keeps accelerating the block; ignoring that makes throws land long."""
    pos, vel = torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([[1.8, 0.0, 0.0]])  # lands at ~0.81 m now
    acc = torch.tensor([[6.0, 0.0, 0.0]])  # the swing is still speeding up
    box = torch.tensor([[0.9, 0.0]])
    p2, v2 = planning.extrapolate_held(pos, vel, acc, 0.1)
    assert p2[0].tolist() == pytest.approx([0.18 + 0.03, 0.0, 1.0], abs=1e-6)  # no gravity while held
    assert v2[0].tolist() == pytest.approx([2.4, 0.0, 0.0], abs=1e-6)
    no_delay, _, _ = planning.release_decision(pos, vel, torch.zeros(1, 2), box, 0.0)
    with_delay, d_land, _ = planning.release_decision(
        pos, vel, torch.zeros(1, 2), box, 0.0, lead_s=0.1, block_acc=acc
    )
    assert not bool(no_delay[0])  # judged on the current speed: too short, keep holding
    assert bool(with_delay[0]) and float(d_land[0]) > 0.9  # it will leave faster: let go now


def test_progress_is_measured_along_the_base_to_box_direction(planning) -> None:
    d_land, d_box = planning.throw_progress(
        torch.tensor([[1.0, 1.0]]), torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 2.0]])
    )
    assert float(d_land[0]) == pytest.approx(1.0) and float(d_box[0]) == pytest.approx(2.0)
    assert float(planning.aim_yaw(torch.tensor([[1.0, 1.0, 0.0]]))[0]) == pytest.approx(math.pi / 4)


# --------------------------------------------------------------------------------------------------
# Swing design: the constants must give a throw the real arm can make (Franka DH kinematics)
# --------------------------------------------------------------------------------------------------

_DH_A = (0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088, 0.0)
_DH_D = (0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0, 0.107)
_DH_ALPHA = (0.0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2, 0.0)
_VEL_LIMIT = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)
_FINGERTIP = 0.1034  # panda_hand -> between the fingertips, where the block is held


def _dh(a, d, alpha, theta):
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
    return torch.tensor(
        [[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]],
        dtype=torch.float64,
    )


def _flange(q):
    m = torch.eye(4, dtype=torch.float64)
    for i in range(7):
        m = m @ _dh(_DH_A[i], _DH_D[i], _DH_ALPHA[i], float(q[i]))
    return m @ _dh(_DH_A[7], _DH_D[7], _DH_ALPHA[7], 0.0)


def _tip(q):
    return (_flange(q) @ torch.tensor([0.0, 0.0, _FINGERTIP, 1.0], dtype=torch.float64))[:3]


def _finger_direction(q):
    """Unit vector the fingers point along (panda_hand z = flange z; the hand is only yawed about it)."""
    return _flange(q)[:3, 2]


def _box_and_base():
    cfg = (TOY_DIR / "toy_blocks_throw_env_cfg.py").read_text()
    box = next(
        ast.literal_eval(node.value)
        for node in ast.walk(ast.parse(cfg))
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "THROW_BOX_POS"
    )
    base_cfg = (TOY_DIR / "toy_blocks_collection_env_cfg.py").read_text()
    base = ast.literal_eval(re.search(r"self\.scene\.robot\.init_state\.pos = (\([^)]*\))", base_cfg).group(1))
    return box, base


@pytest.mark.parametrize("speed_fraction", [1.0, 0.7])
def test_swing_reaches_the_box_even_if_the_arm_lags_30_percent(throw_sm, planning, speed_fraction) -> None:
    box, base = _box_and_base()
    # Robot frame: x points at the box (joint 1 aims the arm there), z up from the robot base.
    d_box = math.hypot(box[0] - base[0], box[1] - base[1])
    z_target = box[2] + throw_sm.LAND_Z_ABOVE_BOX - base[2]
    w = throw_sm.WINDUP_J246
    f = throw_sm.FOLLOW_J246
    q_w = torch.tensor([0.0, w[0], 0.0, w[1], 0.0, w[2], throw_sm.THROW_J7], dtype=torch.float64)
    q_f = torch.tensor([0.0, f[0], 0.0, f[1], 0.0, f[2], throw_sm.THROW_J7], dtype=torch.float64)
    qd = (q_f - q_w) / throw_sm.SWING_S
    assert all(abs(float(v)) <= lim for v, lim in zip(qd, _VEL_LIMIT)), "commanded swing exceeds joint speed limits"

    released_at = None
    for i in range(41):
        s = i / 40
        q = q_w + (q_f - q_w) * s
        p = _tip(q)
        jac = torch.stack([(_tip(q + e * 1e-6) - p) / 1e-6 for e in torch.eye(7, dtype=torch.float64)], dim=1)
        v = jac @ (qd * speed_fraction)
        assert float(p[2]) > 0.3, f"hand dips to {float(p[2]):.2f} m above the base during the swing"
        assert abs(float(p[1])) < 1e-6, "swing leaves the vertical plane through the box"
        release, _, _ = planning.release_decision(
            p[None].float(), v[None].float(), torch.zeros(1, 2), torch.tensor([[d_box, 0.0]]), z_target
        )
        if bool(release[0]):
            released_at = s
            # The block must leave through the fingertips, not across the hand (round 1 had ~78 deg and the
            # block hit the hand after the release).
            angle = math.degrees(math.acos(float(_finger_direction(q) @ v / torch.linalg.norm(v))))
            assert angle < 50, f"fingers point {angle:.0f} deg away from the block's velocity at release"
            break
    assert released_at is not None, f"at {speed_fraction:.0%} speed the throw never reaches the box"
    assert released_at <= 0.8


def test_swing_poses_keep_a_margin_from_the_joint_limits(throw_sm) -> None:
    lim = {0: LIMITS[1], 1: LIMITS[3], 2: LIMITS[5]}  # j2, j4, j6
    for pose in (throw_sm.WINDUP_J246, throw_sm.FOLLOW_J246):
        for i, value in enumerate(pose):
            assert lim[i][0] + 0.1 <= value <= lim[i][1] - 0.1


# --------------------------------------------------------------------------------------------------
# State machine throw phases
# --------------------------------------------------------------------------------------------------


def test_windup_moves_smoothly_to_the_windup_pose_aimed_at_the_box(throw_sm) -> None:
    env = _env(1, box_xy=(3.1, 1.32))  # box 0.2 m to the robot's right of straight ahead
    sm = _sm(throw_sm, env, throw_sm.PH_WINDUP)
    actions = _run(sm, env, throw_sm.PHASE_DURATIONS[throw_sm.PH_WINDUP])
    aim = math.atan2(0.2, 0.97)
    assert actions[0][0, :7].tolist() == pytest.approx(list(REST[:7]), abs=1e-6)  # starts where the arm is
    w = throw_sm.WINDUP_J246
    assert actions[-1][0, :7].tolist() == pytest.approx([aim, w[0], 0.0, w[1], 0.0, w[2], math.pi / 4], abs=1e-4)
    assert all(float(a[0, 7]) == -1.0 for a in actions)  # gripper closed throughout
    assert sm._event == throw_sm.PH_SETTLE and sm._step_count == 0


def test_gripper_opens_when_the_block_would_land_in_the_box_else_at_the_end(throw_sm) -> None:
    env = _env(2)
    sm = _sm(throw_sm, env, throw_sm.PH_WINDUP)
    _run(sm, env, throw_sm.PHASE_DURATIONS[throw_sm.PH_WINDUP] + throw_sm.PHASE_DURATIONS[throw_sm.PH_SETTLE])
    assert sm._event == throw_sm.PH_SWING

    block = env.scene["green_block"].data
    swing = []
    for step in range(throw_sm.PHASE_DURATIONS[throw_sm.PH_SWING]):
        # env 0: block flies towards the box (lands ~1.1 m out) from swing step 10 on; env 1 never does.
        block.root_lin_vel_w = torch.tensor([[0.0, 2.0, 0.3] if step >= 10 else [0.0, 0.0, 0.0], [0.0, 0.2, 0.0]])
        swing.append(sm.get_action(env))
        sm.advance()
    grip0 = [float(a[0, 7]) for a in swing]
    grip1 = [float(a[1, 7]) for a in swing]
    assert grip0[:10] == [-1.0] * 10 and grip0[10:] == [1.0] * (len(swing) - 10)  # opens at step 10, stays open
    assert grip1[:-1] == [-1.0] * (len(swing) - 1) and grip1[-1] == 1.0  # fallback on the last swing step
    assert "predicted" in sm._release_note and "swing step 10/" in sm._release_note
    # The swing target runs from the wind-up pose towards the follow-through pose...
    w, f = throw_sm.WINDUP_J246, throw_sm.FOLLOW_J246
    assert float(swing[0][0, 1]) == pytest.approx(w[0], abs=1e-6)
    assert float(swing[-1][1, 1]) == pytest.approx(f[0], abs=1e-6)  # env 1 swung all the way
    # ...but env 0 brakes once the fingers have had RELEASE_LEAD_S to open (2 steps after step 10): its target
    # jumps BEHIND the arm's measured joints (here the fake arm sits at REST), so the hand cannot catch up
    # with the block.
    swing_steps = round(throw_sm.SWING_S * 60)
    lead_steps = round(throw_sm.RELEASE_LEAD_S * 60)
    stop = 10 + lead_steps
    j2 = [float(a[0, 1]) for a in swing]
    assert j2[stop - 1] == pytest.approx(w[0] + (f[0] - w[0]) * (stop - 1) / swing_steps, abs=1e-5)
    brake_j2 = REST[1] - (f[0] - w[0]) * throw_sm.BRAKE_FRAC
    assert j2[stop:] == pytest.approx([brake_j2] * (len(j2) - stop), abs=1e-6)
    # The flight phase holds the stopped pose.
    flight = sm.get_action(env)
    assert flight[0, :7].tolist() == pytest.approx(swing[-1][0, :7].tolist(), abs=1e-6)
    assert float(flight[0, 7]) == 1.0


def test_a_miss_marks_the_env_and_all_misses_end_the_episode(throw_sm, capsys) -> None:
    env = _env(2)
    sm = _sm(throw_sm, env, throw_sm.PH_FLIGHT)
    sm._failed = torch.zeros(2, dtype=torch.bool)
    block = env.scene["green_block"].data
    block.root_pos_w = torch.tensor([[3.3, 1.33, 0.40], [3.3, 1.70, 0.36]])  # env 0 in the box, env 1 past it
    sm._judge_throw(env, "green_block")
    assert sm._failed.tolist() == [False, True] and not sm.is_episode_done
    assert "in box 1/2" in capsys.readouterr().out

    block.root_pos_w = torch.tensor([[3.3, 0.90, 0.40], [3.3, 1.33, 0.40]])  # env 0 now short
    sm._judge_throw(env, "green_block")
    assert sm._failed.tolist() == [True, True] and sm.is_episode_done


def test_timeline_has_nine_phases_per_block_and_three_blocks(throw_sm) -> None:
    sm = throw_sm.ToyBlocksThrowStateMachine()
    steps, objects = 0, []
    while not sm.is_episode_done:
        objects.append(sm._current_object_idx)
        sm.advance()
        steps += 1
    per_block = sum(throw_sm.PHASE_DURATIONS)
    assert steps == 3 * per_block
    assert objects[0] == 0 and objects[per_block] == 1 and objects[2 * per_block] == 2
    assert throw_sm.ToyBlocksThrowStateMachine.MAX_STEPS >= steps
    # A 60 s episode at 60 Hz (the task's episode length) fits the whole timeline.
    assert steps <= 60 * 60


def test_trace_file_records_each_swing_and_flight_step(throw_sm, tmp_path, monkeypatch) -> None:
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setattr(throw_sm, "TRACE_PATH", str(trace))
    env = _env(1)
    sm = _sm(throw_sm, env, throw_sm.PH_WINDUP)
    d = throw_sm.PHASE_DURATIONS
    _run(sm, env, d[throw_sm.PH_WINDUP] + d[throw_sm.PH_SETTLE] + d[throw_sm.PH_SWING] + d[throw_sm.PH_FLIGHT])
    import json

    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    phases = [r["phase"] for r in rows]
    assert phases.count("swing") == d[throw_sm.PH_SWING] and phases.count("flight") == d[throw_sm.PH_FLIGHT]
    assert phases.count("windup") == d[throw_sm.PH_WINDUP] and phases.count("settle") == d[throw_sm.PH_SETTLE]
    assert {r["throw"] for r in rows} == {1}  # the wind-up's first row too (it counts the throw)
    first_swing = next(r for r in rows if r["phase"] == "swing")
    assert first_swing["throw"] == 1 and first_swing["block"] == "green_block"
    assert "acc" in first_swing and "d_land" in first_swing
    assert [r for r in rows if r["phase"] == "swing"][-1]["released"]  # fallback release at the latest

    import importlib.util

    spec = importlib.util.spec_from_file_location("throw_trace_summary", ROOT / "tools" / "throw_trace_summary.py")
    summary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summary)
    text = "\n".join(summary.summarize(rows))
    assert "throw 1 (green_block)" in text and "never released" not in text and "came to rest" in text


def test_a_grasp_that_closes_on_nothing_is_retried_from_the_hover(throw_sm, capsys) -> None:
    env = _env(1)
    sm = _sm(throw_sm, env, throw_sm.PH_GRASP)
    sm._pick_action = lambda env, phase, obj: torch.zeros(env.num_envs, 8)  # IK is not under test here
    sm._initial_ee_pos_w = torch.zeros(1, 3)
    env.scene["robot"].data.joint_pos[:, 7:9] = 0.0001  # fingers closed on nothing
    _run(sm, env, throw_sm.PHASE_DURATIONS[throw_sm.PH_GRASP])
    assert sm._event == throw_sm.PH_HOVER and sm._step_count == throw_sm.RETRY_HOVER_STEP
    assert sm._initial_ee_pos_w is None and sm._grasp_retries == 1
    assert "retry 1/2" in capsys.readouterr().out

    # Second miss: retry 2. Third miss: no more retries, the pick goes on (and the throw will miss).
    for expected_event in (throw_sm.PH_HOVER, throw_sm.PH_LIFT):
        sm._event, sm._step_count = throw_sm.PH_GRASP, 0
        _run(sm, env, throw_sm.PHASE_DURATIONS[throw_sm.PH_GRASP])
        assert sm._event == expected_event
    assert sm._grasp_retries == throw_sm.MAX_GRASP_RETRIES


def test_a_grasp_that_holds_the_block_goes_on_to_the_lift(throw_sm) -> None:
    env = _env(1)
    sm = _sm(throw_sm, env, throw_sm.PH_GRASP)
    sm._pick_action = lambda env, phase, obj: torch.zeros(env.num_envs, 8)
    env.scene["robot"].data.joint_pos[:, 7:9] = 0.016  # fingers stopped by the block
    _run(sm, env, throw_sm.PHASE_DURATIONS[throw_sm.PH_GRASP])
    assert sm._event == throw_sm.PH_LIFT and sm._grasp_retries == 0


@pytest.mark.parametrize("object_idx, expect_release", [(0, True), (1, False)])
def test_per_block_aim_correction(throw_sm, object_idx, expect_release) -> None:
    """A throw predicted to land 2 cm past the box centre is good for green (no correction) but too short
    for blue, which lands short in practice and is aimed AIM_BIAS_PER_OBJECT['blue_block'] deeper."""
    assert throw_sm.AIM_BIAS_PER_OBJECT["blue_block"] > 0.02
    env = _env(1)
    sm = _sm(throw_sm, env, object_idx * throw_sm.PHASES_PER_OBJECT + throw_sm.PH_SWING)
    sm._current_object_idx = object_idx
    sm._released = torch.zeros(1, dtype=torch.bool)
    name = ("green_block", "blue_block")[object_idx]
    # From 1.55 m to the landing height (box bottom + 5 cm) takes 0.4815 s; with the 2-step look-ahead the
    # block travels vy * (0.0333 + 0.4815) = 0.99 m: 2 cm past the box at 0.97 m.
    env.scene[name].data.root_lin_vel_w = torch.tensor([[0.0, 0.99 / (2 / 60 + 0.4815), 0.0]])
    out = _run(sm, env, 6)
    assert (float(out[-1][0, 7]) == 1.0) is expect_release
