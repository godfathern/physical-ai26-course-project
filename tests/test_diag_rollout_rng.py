"""The DevWide block layout and the held-out two-band light follow scripts/rollout.py's contract:

* an explicit round reset draws from (seed, counted episode id) only, so every policy evaluated
  with the same --seed sees the same scenes, whatever the global torch RNG has done;
* an IsaacLab auto-reset inside step() restores the episode's values and consumes no randomness.

IsaacLab is stubbed (no simulator, no GPU), as in the other tests here.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SIM_SRC = ROOT / "packages" / "simulator" / "src"


def _module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


class _SceneEntityCfg:
    def __init__(self, name: str):
        self.name = name


class _ManagerTermBase:
    def __init__(self, cfg, env):
        self.cfg = cfg


@pytest.fixture()
def modules(monkeypatch):
    """Import the wide env cfg and diag/_heldout_common with IsaacLab and the scene stubbed."""
    toy_pkg = SIM_SRC / "simulator" / "tasks" / "toy_blocks_collection"
    stubs = {
        "isaaclab": _module("isaaclab"),
        "isaaclab.utils": _module("isaaclab.utils", configclass=lambda cls: cls),
        "isaaclab.utils.math": _module("isaaclab.utils.math"),
        "isaaclab.utils.assets": _module("isaaclab.utils.assets", NVIDIA_NUCLEUS_DIR="nucleus"),
        "isaaclab.managers": _module(
            "isaaclab.managers",
            EventTermCfg=object,
            ManagerTermBase=_ManagerTermBase,
            SceneEntityCfg=_SceneEntityCfg,
        ),
        # Package shells so the real __init__ files (gym registration, every task) are not run.
        "simulator.tasks": _module("simulator.tasks", __path__=[str(toy_pkg.parent)]),
        "simulator.tasks.toy_blocks_collection": _module(
            "simulator.tasks.toy_blocks_collection", __path__=[str(toy_pkg)]
        ),
        "simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg": _module(
            "simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg",
            ToyBlocksCollectionEnvCfg=object,
        ),
        "_ta_eval": _module("_ta_eval", ta=_module("ta", ToyBlocksCollectionEvalEnvCfg=object)),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    for name in (
        "simulator.utils.domain_randomization",
        "simulator.tasks.toy_blocks_collection.toy_blocks_collection_wide_env_cfg",
        "_heldout_common",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(SIM_SRC))
    monkeypatch.syspath_prepend(str(ROOT / "diag"))
    wide = importlib.import_module(
        "simulator.tasks.toy_blocks_collection.toy_blocks_collection_wide_env_cfg"
    )
    common = importlib.import_module("_heldout_common")
    dr = importlib.import_module("simulator.utils.domain_randomization")
    return wide, common, dr


class _Asset:
    def __init__(self, num_envs: int):
        state = torch.zeros(num_envs, 13)
        state[:, 2] = 0.45
        state[:, 3] = 1.0
        self.data = types.SimpleNamespace(default_root_state=state)
        self.pose = torch.zeros(num_envs, 7)

    def write_root_pose_to_sim(self, pose, env_ids):
        self.pose[env_ids] = pose

    def write_root_velocity_to_sim(self, vel, env_ids):
        pass


class _Scene(dict):
    """env.scene: assets by name, plus env_origins."""


class _Env:
    def __init__(self, num_envs: int = 2, seed: int = 7000):
        self.num_envs = num_envs
        self.device = "cpu"
        self.cfg = types.SimpleNamespace(seed=seed)
        self.scene = _Scene({n: _Asset(num_envs) for n in ("green_block", "blue_block", "red_block")})
        self.scene.env_origins = torch.zeros(num_envs, 3)

    def layout(self):
        return torch.stack([self.scene[n].pose[:, :2] for n in ("green_block", "blue_block", "red_block")], 1)


def _round(wide, env, episode_start):
    env._rollout_episode_ids = [episode_start + i for i in range(env.num_envs)]
    env._rollout_explicit_reset = True
    wide.reset_blocks_wide(env, torch.arange(env.num_envs))
    env._rollout_explicit_reset = False
    return env.layout().clone()


def test_layout_depends_only_on_seed_and_episode(modules):
    wide, _, _ = modules
    a, b = _Env(), _Env()
    torch.manual_seed(0)
    first_a = _round(wide, a, 0)
    torch.manual_seed(123)  # e.g. Diffusion Policy noise advanced the global stream
    torch.rand(1000)
    first_b = _round(wide, b, 0)
    assert torch.equal(first_a, first_b)
    assert torch.equal(_round(wide, a, 2), _round(wide, b, 2))
    assert not torch.equal(first_a[0], first_a[1])  # episodes 0 and 1 differ


def test_auto_reset_restores_layout_and_consumes_no_rng(modules):
    wide, _, _ = modules
    env = _Env()
    first = _round(wide, env, 0)
    env.scene["green_block"].pose.zero_()
    state = torch.get_rng_state()
    wide.reset_blocks_wide(env, torch.tensor([1]))  # IsaacLab auto-reset of env 1 inside step()
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(env.layout()[1], first[1])


def test_seeded_layout_obeys_rules(modules):
    wide, _, _ = modules
    env = _Env(num_envs=16)
    xy = _round(wide, env, 0)
    lo = torch.tensor([wide.REGION_X[0], wide.REGION_Y[0]])
    hi = torch.tensor([wide.REGION_X[1], wide.REGION_Y[1]])
    assert ((xy >= lo) & (xy <= hi)).all()
    d = torch.cdist(xy, xy) + torch.eye(3) * 10
    assert (d >= wide.MIN_PAIR_DIST).all()
    assert ((xy - torch.tensor(wide.BOX_XY)).norm(dim=-1) >= wide.MIN_BOX_DIST).all()


def test_collection_path_still_uses_global_rng(modules):
    wide, _, _ = modules
    env = _Env()
    torch.manual_seed(5)
    wide.reset_blocks_wide(env, torch.arange(2))
    one = env.layout().clone()
    torch.manual_seed(5)
    wide.reset_blocks_wide(env, torch.arange(2))
    assert torch.equal(one, env.layout())


def test_light_band_keyed_by_episode(modules, monkeypatch):
    _, common, dr = modules
    calls = []
    monkeypatch.setattr(
        dr.randomize_light, "__call__",
        lambda self, env, env_ids, band, *a, **k: calls.append((int(env_ids[0]), tuple(band))),
    )
    cfg = types.SimpleNamespace(params={"asset_cfg": _SceneEntityCfg("rect_light")})

    def bands(n_auto_resets_before):
        env = _Env(num_envs=4)
        term = common.randomize_light_two_bands(cfg, env)
        for _ in range(n_auto_resets_before):  # unseeded resets, e.g. before the first round
            term(env, torch.tensor([0]), common.HELDOUT_INTENSITY_BANDS, 0.0, [], None,
                 _SceneEntityCfg("rect_light"))
        calls.clear()
        env._rollout_episode_ids = [0, 1, 2, 3]
        term(env, torch.arange(4), common.HELDOUT_INTENSITY_BANDS, 0.0, [], None,
             _SceneEntityCfg("rect_light"))
        return list(calls)

    first = bands(0)
    assert [c[0] for c in first] == [0, 1, 2, 3]  # one band per env, not one per call
    assert first == bands(3)
    assert all(c[1] in common.HELDOUT_INTENSITY_BANDS for c in first)


def test_seeded_layout_keeps_layout_c_out(modules):
    wide, _, _ = modules
    env = _Env(num_envs=64)
    xy = _round(wide, env, 0)
    excl = torch.tensor([wide.LAYOUT_C[b] for b in wide.BLOCKS])
    inside = ((xy - excl).abs() <= wide.LAYOUT_C_EXCLUDE_HALF).all(dim=-1)
    assert not inside.any()


def test_next_round_redraws_and_auto_reset_uses_current_round(modules):
    wide, _, _ = modules
    env = _Env()
    first = _round(wide, env, 0)
    second = _round(wide, env, 2)
    assert not torch.equal(first, second)
    wide.reset_blocks_wide(env, torch.tensor([0]))  # auto-reset during round 2
    assert torch.equal(env.layout()[0], second[0])


def test_light_auto_reset_consumes_no_private_rng_and_bands_are_balanced(modules, monkeypatch):
    _, common, dr = modules
    seen = []
    monkeypatch.setattr(dr.randomize_light, "__call__",
                        lambda self, env, env_ids, band, *a, **k: seen.append(tuple(band)))
    cfg = types.SimpleNamespace(params={"asset_cfg": _SceneEntityCfg("rect_light")})
    env = _Env(num_envs=1)
    term = common.randomize_light_two_bands(cfg, env)
    state = term._rng.getstate()
    env._rollout_episode_ids = [0]
    term(env, torch.tensor([0]), common.HELDOUT_INTENSITY_BANDS, 0.0, [], None,
         _SceneEntityCfg("rect_light"))  # auto-reset (not explicit)
    assert term._rng.getstate() == state
    seen.clear()
    for ep in range(400):
        env._rollout_episode_ids = [ep]
        term(env, torch.tensor([0]), common.HELDOUT_INTENSITY_BANDS, 0.0, [], None,
             _SceneEntityCfg("rect_light"))
    low = sum(b == common.HELDOUT_INTENSITY_BANDS[0] for b in seen)
    assert 150 < low < 250  # about half dark, half bright
