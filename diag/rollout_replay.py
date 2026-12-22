# Synchronous LeRobot rollout script for LeIsaac.
# Derived partially from upstream LeIsaac
# `scripts/evaluation/policy_inference.py`
# (https://github.com/LightwheelAI/leisaac/blob/main/scripts/evaluation/policy_inference.py
# @ SHA 6b933e80786a69eb27d47503d11725c9c846566e), trimmed to local LeRobot
# inference and extended with a dual-viewport setup, a debug shape printer,
# and an in-process LeRobotSyncPolicy.
#
# -----------------------------------------------------------------------------
# Group 10 (G10) changes relative to the course version (HCIS-lab upstream 99327bf)
# -----------------------------------------------------------------------------
# Read this first if you are a teammate. None of these changes alter what the
# policy sees or how success is judged on the graded task with default flags;
# the graded numbers in the report were taken with exactly these defaults.
#
# Always on (do not change results):
#   * Headless fix -- setup_dual_viewports() returns immediately with --headless.
#     The viewport docking it does blocks forever when there is no window system;
#     on 2026-12-11 that hung 4 of 5 evaluation runs.
#   * flush=True on the per-round progress prints, so log files show progress
#     live instead of tens of minutes late (a watchdog once killed a healthy run).
#   * Per-block final placement in the rollout log (factors.final_placement):
#     each block's offset from the box in the box frame and whether it is inside
#     the success ranges, taken on the last step before the episode ended. The
#     graded success flag is all-or-nothing; this shows "got 2 of 3 in" vs "none".
#   * Execution fingerprint in the rollout log header (header.run): hashes of this
#     file and of the policy weights, the n_action_steps actually used, step_dt
#     and the flags below. Added after the same checkpoint scored 0/20 on 12/09 and
#     20/20 on 12/12 -- the 12/09 run had overridden n_action_steps to 10.
#   * num_rerenders_on_reset = 5 -- the course's fix from 2026-12-09 (the first camera
#     frames after a reset still showed the previous episode). Since the 2026-12-13
#     upstream fix it is set in use_joint_position_actions(), not in this file.
#
# Opt-in flags (all OFF by default; none was used for the graded numbers):
#   --save_video DIR            one MP4 per episode from the front camera (what the
#                               policy sees); recording does not change the rollout.
#   --temporal_ensemble_coeff   ACT's temporal ensembling (infer every step, average
#                               overlapping chunks).
#   --ablate_images MODE        diagnostic: hide the live camera image from the policy.
#   --reset_joint_targets       also reset the arm's PD targets between rounds.
#   --isolate_policy_rng        run policy inference on its own torch RNG stream so a
#                               stochastic policy (Diffusion) does not shift the reset
#                               randomization; makes rounds comparable across policies.
#
# Diagnostic task variants (not graded) live in diag/ and are passed with --task.
# -----------------------------------------------------------------------------

"""Run local LeRobot policy inference in the same process as Isaac Sim."""

"""Launch Isaac Sim Simulator first."""
import json as _json
import multiprocessing
from pathlib import Path as _Path


# Fields that newer LeRobot adds at training time but the inference-side
# LeRobot installed in the worker image doesn't accept. They're all
# training-only (LoRA, torch.compile, image-preproc) and safe to strip
# from the checkpoint's config.json before from_pretrained() reads it.
# Extend whenever draccus.utils.DecodingError surfaces a new field.
_LEROBOT_INCOMPAT_CONFIG_FIELDS: tuple[str, ...] = (
    "use_peft",
    "resize_shape",
    "crop_ratio",
    "compile_model",
    "compile_mode",
)


def _patch_lerobot_config(checkpoint_dir: str) -> None:
    """Strip known-incompatible fields from <checkpoint>/config.json.

    Idempotent — running twice is fine. Errors are swallowed; if config.json
    is missing or unreadable the original from_pretrained call will still
    surface a helpful message.
    """
    cfg_path = _Path(checkpoint_dir) / "config.json"
    if not cfg_path.is_file():
        return
    try:
        with cfg_path.open("r") as f:
            cfg = _json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[rollout] config.json read skipped: {exc}", flush=True)
        return
    stripped = [k for k in _LEROBOT_INCOMPAT_CONFIG_FIELDS if k in cfg]
    if not stripped:
        return
    for k in stripped:
        cfg.pop(k, None)
    try:
        with cfg_path.open("w") as f:
            _json.dump(cfg, f, indent=2)
        print(
            f"[rollout] stripped LeRobot-incompatible config fields: {stripped}",
            flush=True,
        )
    except OSError as exc:
        print(f"[rollout] config.json patch skipped: {exc}", flush=True)




if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse

from isaaclab.app import AppLauncher

POLICY_TYPES = [
    "lerobot-diffusion",
    "lerobot-act",
    "lerobot-smolvla",
    "lerobot-pi0",
    "lerobot-pi05",
    "lerobot-vqbet",
    "lerobot-tdmpc",
    "lerobot-sac",
    "lerobot-groot",
    "lerobot-xvla",
]

parser = argparse.ArgumentParser(
    description="Evaluate a local LeRobot checkpoint in the Isaac Lab simulation."
)
parser.add_argument(
    "--task",
    type=str,
    default=None,
    help="Task Gym id, evaluation .py file, or module:Class reference.",
)
parser.add_argument(
    "--step_hz", type=int, default=60, help="Environment stepping rate in Hz."
)
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Seed of the global object-position, lighting, and instruction/reference sequence; keep fixed to replicate results.",
)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=None,
    help="Episode timeout in seconds. Defaults to the task's episode_length_s (the graded value for eval files).",
)
parser.add_argument(
    "--eval_rounds",
    type=int,
    default=0,
    help=(
        "Number of evaluation rounds. 0 means don't add time out termination, policy will run until success or manual"
        " reset."
    ),
)
parser.add_argument(
    "--policy_type",
    type=str,
    required=True,
    choices=POLICY_TYPES,
    help="Local LeRobot policy type: lerobot-<type>, where <type> is the --policy.type used in training.",
)
parser.add_argument(
    "--policy_action_horizon",
    type=int,
    default=None,
    help=(
        "Number of actions executed per policy inference. Overrides n_action_steps of the checkpoint;"
        " defaults to the checkpoint value."
    ),
)
parser.add_argument(
    "--policy_language_instruction",
    type=str,
    default=None,
    help="Language instruction of the policy.",
)
parser.add_argument(
    "--policy_checkpoint_path",
    type=str,
    required=True,
    help="Path to the local LeRobot checkpoint.",
)
parser.add_argument(
    "--debug_policy_shapes",
    action="store_true",
    help="Print observation and action tensor shapes around each local LeRobot inference call.",
)
parser.add_argument(
    "--save_video",
    type=str,
    default=None,
    help=(
        "Directory to write one MP4 per episode from the `front` camera (env 0 only)."
        " Diagnostic aid: lets you see what the policy actually does when it fails."
    ),
)
parser.add_argument(
    "--temporal_ensemble_coeff",
    type=float,
    default=None,
    help=(
        "Enable ACT temporal ensembling with this coefficient and infer every step."
        " The original ACT work uses 0.01. Forces --policy_action_horizon to 1."
    ),
)
parser.add_argument(
    "--ablate_images",
    type=str,
    default="none",
    choices=["none", "constant", "frozen"],
    help=(
        "Diagnostic: replace camera images so the policy cannot see the current scene."
        " constant = one frame for the whole run; frozen = each episode's own first frame."
    ),
)
parser.add_argument(
    "--reset_joint_targets",
    action="store_true",
    help=(
        "Also reset the articulation's PD targets between rounds. IsaacLab's"
        " reset_scene_to_default defaults this to False, so a round starts pulled toward"
        " wherever the previous one ended, making consecutive rounds dependent."
    ),
)
parser.add_argument(
    "--isolate_policy_rng",
    action="store_true",
    help=(
        "Run each policy inference on its own torch RNG stream (CPU and CUDA), restoring the"
        " simulator's stream afterwards. Diffusion Policy draws denoising noise from the global"
        " torch RNG that the reset randomization also uses, so without this its rounds start"
        " from different block positions than a deterministic policy's rounds under the same"
        " --seed. Off by default, matching the course rollout."
    ),
)
parser.add_argument(
    "--episode_ids",
    type=str,
    default=None,
    help=(
        "DIAG ONLY (not in the TA rollout): comma-separated counted-episode ids to replay,"
        " e.g. 7,13. Round k resets with the factors of episode ids[k] instead of k, so a"
        " failing episode can be re-run without replaying every earlier one. Needs num_envs=1."
    ),
)
parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
    help=(
        "Number of environments to simulate in parallel. Each round evaluates this many"
        " episodes concurrently; the policy is batched across envs and reset between rounds."
    ),
)


AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import inspect
import os
import time
import traceback
from typing import Any

import omni.kit.app

# The dual viewports are a human-facing convenience; the policy's observations
# come from IsaacLab Camera sensors, not from a viewport. Importing the UI
# extensions can still succeed in a headless run (--enable_cameras loads them),
# so a successful import does NOT mean there is a window system to dock into.
try:
    import omni.ui as ui
    import omni.kit.viewport.utility as vp_util

    _HAS_UI = True
except ModuleNotFoundError:
    ui = None
    vp_util = None
    _HAS_UI = False

import carb
import gymnasium as gym
import numpy as np
import omni
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import Camera
from isaaclab.utils.math import quat_apply_inverse
from isaaclab_tasks.utils import parse_env_cfg
from lerobot.async_inference.helpers import raw_observation_to_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import populate_queues
from lerobot.utils.constants import ACTION, OBS_IMAGES


import leisaac  # noqa: F401
import simulator.tasks  # noqa: F401
from simulator.tasks.external import resolve_task
from simulator import FRANKA_JOINT_NAMES
from simulator.utils.rollout_log import RolloutLogWriter, asset_pose, file_sha256, start_factors


def setup_dual_viewports():
    """Setup dual viewports: wrist camera view and front camera view.

    Purely cosmetic: the policy's images come from IsaacLab Camera sensors, so
    skipping this changes no measured result. It must be skipped when headless.
    omni.ui imports fine under --enable_cameras, so _HAS_UI alone let the docking
    path run with no window system behind it, where it blocks forever -- on
    2026-12-11 that hung 4 of 5 evaluation runs right after the policy loaded,
    costing about 5 hours before the watchdog gave up.
    """
    if args_cli.headless or not _HAS_UI:
        print("[rollout] headless: skipping dual-viewport setup", flush=True)
        return
    perspective_path = "/World/envs/env_0/Robot/panda_hand/wrist"

    # Get main viewport window
    v1_window = ui.Workspace.get_window("Viewport")
    if not v1_window:
        print("Error: Main viewport window not found")
        return

    v1_api = vp_util.get_viewport_from_window_name("Viewport")
    if v1_api:
        v1_api.camera_path = perspective_path

    # Get or create secondary viewport window
    v2_window = ui.Workspace.get_window("Viewport 2")
    if not v2_window:
        v2_window = vp_util.create_viewport_window("Viewport 2")
        # Important: Wait for UI to register the new window
        omni.kit.app.get_app().update()  # Synchronous frame update

    v2_api = vp_util.get_viewport_from_window_name("Viewport 2")
    if v2_api:
        v2_api.camera_path = "/World/envs/env_0/front_camera"

    # Ensure both windows exist before docking
    if v1_window and v2_window:
        # Wait for UI to stabilize before docking
        omni.kit.app.get_app().update()

        # Attempt docking with error handling
        try:
            v2_window.dock_in(v1_window, ui.DockPosition.RIGHT)
            print("Viewports docked: [Viewport (Persp)] | [Viewport 2 (Camera)]")
        except Exception as e:
            print(f"Docking failed: {str(e)}")
            # Alternative docking approach if direct docking fails
            try:
                # Try docking after another frame
                omni.kit.app.get_app().update()
                v2_window.dock_in(v1_window, ui.DockPosition.RIGHT)
                print("Viewports docked on second attempt")
            except Exception as e2:
                print(f"Second docking attempt failed: {str(e2)}")
    else:
        print("Error: Could not find one or both viewport windows for docking.")


class RateLimiter:
    """Convenience class for enforcing rates in loops."""

    def __init__(self, hz):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.0166, self.sleep_duration)

    def sleep(self, env):
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


class Controller:
    def __init__(self):
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            self._on_keyboard_event,
        )
        self.reset_state = False

    def __del__(self):
        if (
            hasattr(self, "_input")
            and hasattr(self, "_keyboard")
            and hasattr(self, "_keyboard_sub")
        ):
            self._input.unsubscribe_from_keyboard_events(
                self._keyboard, self._keyboard_sub
            )
            self._keyboard_sub = None

    def reset(self):
        self.reset_state = False

    def _on_keyboard_event(self, event, *args, **kwargs):
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name == "R":
                self.reset_state = True
        return True


def _shape_summary(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device})"
    if isinstance(value, np.ndarray):
        return f"ndarray(shape={value.shape}, dtype={value.dtype})"
    return type(value).__name__


def _print_mapping_shapes(title: str, values: dict[str, Any]) -> None:
    print(title)
    for key in sorted(values):
        print(f"  {key}: {_shape_summary(values[key])}")


class LeRobotSyncPolicy:
    """Local LeRobot inference path matching the async server pipeline."""

    def __init__(
        self,
        policy_type: str,
        pretrained_name_or_path: str,
        camera_infos: dict[str, tuple[int, int]],
        actions_per_chunk: int | None,
        temporal_ensemble_coeff: float | None,
        device: str,
        debug_policy_shapes: bool = False,
        isolate_rng_seed: int | None = None,
    ):
        self.device = device
        self.debug_policy_shapes = debug_policy_shapes
        # (cpu_state, cuda_states) of the policy's private RNG stream, or None when the
        # policy shares the global stream with the simulator (the course default).
        self._policy_rng = None
        if isolate_rng_seed is not None:
            cpu = torch.get_rng_state()
            cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            torch.manual_seed(isolate_rng_seed)
            self._policy_rng = (
                torch.get_rng_state(),
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            )
            torch.set_rng_state(cpu)
            if cuda is not None:
                torch.cuda.set_rng_state_all(cuda)
        self.state_joint_names = FRANKA_JOINT_NAMES
        self.action_dim = 8

        self.lerobot_features = self._build_lerobot_features(camera_infos)
        self.camera_keys = list(camera_infos.keys())

        print(
            f"Loading local LeRobot policy '{policy_type}' from {pretrained_name_or_path}...",
            flush=True,
        )
        # Strip training-only fields that newer LeRobot adds but the
        # inference-side LeRobot doesn't accept. Safe because these flags
        # never affect inference. See _patch_lerobot_config above.
        _patch_lerobot_config(pretrained_name_or_path)
        policy_class = get_policy_class(policy_type)
        self.policy = policy_class.from_pretrained(pretrained_name_or_path, local_files_only=True)
        self.policy.to(device)
        self.policy.eval()
        if temporal_ensemble_coeff is not None:
            self._enable_temporal_ensembling(temporal_ensemble_coeff)
        if actions_per_chunk is not None:
            self._override_n_action_steps(actions_per_chunk)
        print(f"[SyncPolicy] {self._config_horizon_summary()}", flush=True)

        device_override = {"device": device}
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=pretrained_name_or_path,
            preprocessor_overrides={
                "device_processor": device_override,
                "rename_observations_processor": {"rename_map": {}},
            },
            postprocessor_overrides={"device_processor": device_override},
        )
        print("Local LeRobot policy is ready.", flush=True)

    def _enable_temporal_ensembling(self, coeff: float) -> None:
        """Turn on ACT's temporal ensembling on an already-loaded checkpoint.

        ACTPolicy builds its ensembler in __init__ when config.temporal_ensemble_coeff
        is set (modeling_act.py), so setting the field on a loaded policy is not
        enough -- the ensembler has to be constructed here as well. With it on, the
        policy infers at every step and averages the overlapping predictions with
        weights exp(-coeff * i), instead of running a chunk open loop; n_action_steps
        must be 1 for that path.
        """
        from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

        config = self.policy.config
        if getattr(config, "type", None) != "act":
            raise ValueError(
                f"--temporal_ensemble_coeff only applies to ACT, got '{getattr(config, 'type', '?')}'."
            )
        config.temporal_ensemble_coeff = coeff
        config.n_action_steps = 1
        self.policy.temporal_ensembler = ACTTemporalEnsembler(coeff, config.chunk_size)
        print(
            f"[SyncPolicy] temporal ensembling on, coeff={coeff}, chunk_size={config.chunk_size}",
            flush=True,
        )
        self.reset()

    def _override_n_action_steps(self, n_action_steps: int) -> None:
        """Replace n_action_steps of the loaded checkpoint, within the limits the policy supports."""
        config = self.policy.config
        if not hasattr(config, "n_action_steps"):
            raise ValueError(
                f"--policy_action_horizon is not supported by '{config.type}': its config has no n_action_steps."
            )
        if n_action_steps <= 0:
            raise ValueError(f"--policy_action_horizon must be positive, got {n_action_steps}.")
        if getattr(config, "temporal_ensemble_coeff", None) is not None and n_action_steps != 1:
            raise ValueError("--policy_action_horizon must be 1 for ACT with temporal ensembling.")
        if hasattr(config, "horizon") and hasattr(config, "n_obs_steps"):
            # Diffusion Policy keeps actions[n_obs_steps - 1 : n_obs_steps - 1 + n_action_steps] of the horizon.
            max_steps = config.horizon - config.n_obs_steps + 1
        else:
            max_steps = getattr(config, "chunk_size", None)
        if max_steps is not None and n_action_steps > max_steps:
            raise ValueError(
                f"--policy_action_horizon={n_action_steps} exceeds the {max_steps} actions that one inference of"
                f" this checkpoint predicts."
            )
        print(
            f"[SyncPolicy] n_action_steps: checkpoint {config.n_action_steps} -> override {n_action_steps}",
            flush=True,
        )
        config.n_action_steps = n_action_steps
        # The action queues are sized from n_action_steps, so rebuild them.
        self.reset()

    def reset(self):
        policy_reset = getattr(self.policy, "reset", None)
        if callable(policy_reset):
            policy_reset()

    def _build_lerobot_features(
        self, camera_infos: dict[str, tuple[int, int]]
    ) -> dict[str, dict]:
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (len(self.state_joint_names),),
                "names": [f"{joint_name}.pos" for joint_name in self.state_joint_names],
            }
        }
        for camera_key, camera_image_shape in camera_infos.items():
            features[f"observation.images.{camera_key}"] = {
                "dtype": "image",
                "shape": (camera_image_shape[0], camera_image_shape[1], 3),
                "names": ["height", "width", "channels"],
            }
        return features

    def _build_raw_observation(
        self, observation_dict: dict, env_index: int
    ) -> dict[str, Any]:
        raw_observation = {
            key: observation_dict[key].cpu().numpy().astype(np.uint8)[env_index]
            for key in self.camera_keys
        }
        task = observation_dict["task_description"]
        # One text for every env, or one per env (the colors named in the text differ between envs).
        raw_observation["task"] = task[env_index] if isinstance(task, list) else task

        joint_pos = observation_dict["joint_pos"].cpu().numpy()

        for joint_index, joint_name in enumerate(self.state_joint_names):
            raw_observation[f"{joint_name}.pos"] = joint_pos[env_index, joint_index].item()

        return raw_observation

    def _collate_observations(self, obs_list: list[dict[str, Any]]) -> dict[str, Any]:
        """Stack per-env prepared observations into a single batched observation.

        Each entry in ``obs_list`` carries a leading batch dim of 1 (one env),
        so tensors concatenate along dim 0 into a (num_envs, ...) batch that the
        policy's ``select_action`` consumes in one call. GROOT's per-env
        language encoding can produce different token lengths, so tensor
        dimensions after the batch dimension are padded before concatenation.
        """
        if len(obs_list) == 1:
            return obs_list[0]
        collated: dict[str, Any] = {}
        for key in obs_list[0]:
            values = [obs[key] for obs in obs_list]
            first = values[0]
            if isinstance(first, torch.Tensor):
                if any(value.shape[1:] != first.shape[1:] for value in values[1:]):
                    max_shape = tuple(max(value.shape[dim] for value in values) for dim in range(1, first.ndim))
                    pad_value = self._tensor_batch_pad_value(key)
                    padded = []
                    for value in values:
                        target = value.new_full((value.shape[0], *max_shape), pad_value)
                        # Eagle's tokenizer is configured for left padding;
                        # preserve that convention for token ids and masks.
                        left_pad = "input_ids" in key or "attention_mask" in key
                        starts = [0] * (value.ndim - 1)
                        if left_pad:
                            starts[-1] = max_shape[-1] - value.shape[-1]
                        slices = (slice(None),) + tuple(
                            slice(start, start + size) for start, size in zip(starts, value.shape[1:])
                        )
                        target[slices] = value
                        padded.append(target)
                    values = padded
                collated[key] = torch.cat(values, dim=0)
            elif isinstance(first, list):
                collated[key] = [item for value in values for item in value]
            else:
                collated[key] = values
        return collated

    def _tensor_batch_pad_value(self, key: str) -> float | int:
        """Return the correct padding value for a variable-length processor tensor."""
        if "mask" in key:
            return 0
        if "input_ids" in key:
            # GROOT's processor owns the tokenizer used for Eagle inputs. Read
            # its pad id instead of assuming that the tokenizer uses zero.
            for step in getattr(self.preprocessor, "steps", []):
                processor = getattr(step, "_proc", None)
                tokenizer = getattr(processor, "tokenizer", None)
                pad_id = getattr(tokenizer, "pad_token_id", None)
                if pad_id is not None:
                    return pad_id
            return 0
        return 0

    def _config_horizon_summary(self) -> str:
        names = ["chunk_size", "n_action_steps", "action_chunk_size", "action_horizon"]
        values = []
        for name in names:
            if hasattr(self.policy.config, name):
                values.append(f"{name}={getattr(self.policy.config, name)}")
        return ", ".join(values) if values else "no known horizon fields found"

    def _prepare_observation(self, raw_observation: dict[str, Any]) -> dict[str, Any]:
        observation = raw_observation_to_observation(
            raw_observation,
            self.lerobot_features,
            self.policy.config.image_features,
        )
        if self.debug_policy_shapes:
            _print_mapping_shapes("[SyncPolicy] Prepared observation:", observation)

        observation = self.preprocessor(observation)
        if self.debug_policy_shapes:
            _print_mapping_shapes("[SyncPolicy] Preprocessed observation:", observation)
        return observation

    def _predict_lerobot_actions(self, observation: dict[str, Any]) -> torch.Tensor:
        with torch.inference_mode():
            action = self.policy.select_action(observation)
        return self.postprocessor(action)

    def _convert_actions_to_leisaac(self, action_tensor: torch.Tensor) -> np.ndarray:
        actions = action_tensor.to("cpu").numpy()
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"Expected {self.action_dim} action values, got {actions.shape[-1]}.")
        return actions

    def get_action(self, observation_dict: dict) -> torch.Tensor:
        num_envs = observation_dict["joint_pos"].shape[0]
        obs_batch = []
        for env_index in range(num_envs):
            raw_observation = self._build_raw_observation(observation_dict, env_index)
            if self.debug_policy_shapes and env_index == 0:
                _print_mapping_shapes("[SyncPolicy] Raw observation (env 0):", raw_observation)
            obs_batch.append(self._prepare_observation(raw_observation))

        observation = self._collate_observations(obs_batch)
        if self._policy_rng is None:
            # Course default: the policy shares torch's global RNG with the simulator.
            action_tensor = self._predict_lerobot_actions(observation)
        else:
            # --isolate_policy_rng: swap in the policy's own RNG state, run inference,
            # save where the policy's stream got to, then put the simulator's state back.
            # Diffusion Policy samples denoising noise with torch.randn; without this swap
            # every inference would advance the same stream the reset randomization draws
            # block positions from, so a Diffusion run and an ACT run with the same --seed
            # would start their rounds 2, 3, ... from different positions.
            sim_cpu = torch.get_rng_state()
            sim_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            torch.set_rng_state(self._policy_rng[0])
            if self._policy_rng[1] is not None:
                torch.cuda.set_rng_state_all(self._policy_rng[1])
            try:
                action_tensor = self._predict_lerobot_actions(observation)
            finally:
                self._policy_rng = (
                    torch.get_rng_state(),
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                )
                torch.set_rng_state(sim_cpu)
                if sim_cuda is not None:
                    torch.cuda.set_rng_state_all(sim_cuda)
        actions = self._convert_actions_to_leisaac(action_tensor)
        # actions: (num_envs, action_dim) — one action per env for this step.
        return torch.from_numpy(actions)


def preprocess_obs_dict(obs_dict: dict, language_instruction: str):
    obs_dict["task_description"] = language_instruction
    return obs_dict


_IMAGE_ABLATION_CACHE: dict = {}


def apply_image_ablation(obs_dict: dict, camera_keys, mode: str) -> dict:
    """Replace the camera images so the policy cannot see the current scene.

    Diagnostic for one question: does this policy actually condition on vision?
    `constant` caches the very first frame of the whole run and feeds it to every
    step of every episode -- the objects are then almost always somewhere other
    than where that image shows them, so a policy that reads the image to decide
    where to reach must fail. `frozen` caches each episode's own first frame,
    which still reveals the starting layout but removes all visual feedback
    during the episode, separating "needs vision at all" from "needs closed-loop
    vision". Unchanged success under `constant` means the image is being ignored.
    """
    if mode == "none":
        return obs_dict
    for key in camera_keys:
        if key not in obs_dict:
            continue
        if key not in _IMAGE_ABLATION_CACHE:
            _IMAGE_ABLATION_CACHE[key] = obs_dict[key].clone()
        obs_dict[key] = _IMAGE_ABLATION_CACHE[key].clone()
    return obs_dict


def get_policy_type(policy_type_arg: str) -> str:
    if not policy_type_arg.startswith("lerobot-"):
        raise ValueError(
            f"rollout.py only supports local LeRobot policies, got '{policy_type_arg}'. "
            "Use --policy_type=lerobot-<type>."
        )
    return policy_type_arg.split("lerobot-", 1)[1]


def get_camera_infos(
    env: ManagerBasedRLEnv, policy_obs_dict: dict
) -> dict[str, tuple[int, int]]:
    camera_infos = {}
    for key, sensor in env.scene.sensors.items():
        if isinstance(sensor, Camera) and key in policy_obs_dict:
            camera_infos[key] = sensor.image_shape
    return camera_infos


def _repo_relative(path: str) -> str:
    relative = os.path.relpath(path)
    return path if relative.startswith("..") else relative


def _sha256_stream(path: str) -> str:
    """SHA-256 read in 16 MB chunks: checkpoints can be gigabytes."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def run_fingerprint(env) -> dict:
    """What actually ran: code and weight hashes, and the action horizon in effect."""
    ckpt = args_cli.policy_checkpoint_path
    cfg_path = os.path.join(ckpt, "config.json")
    cfg = _json.load(open(cfg_path)) if os.path.isfile(cfg_path) else {}
    weights = os.path.join(ckpt, "model.safetensors")
    if args_cli.temporal_ensemble_coeff is not None:
        effective_k = 1
    elif args_cli.policy_action_horizon is not None:
        effective_k = args_cli.policy_action_horizon
    else:
        effective_k = cfg.get("n_action_steps")
    try:
        from importlib.metadata import version as _pkg_version
        lerobot_version = _pkg_version("lerobot")
    except Exception:  # noqa: BLE001
        lerobot_version = None
    return {
        "rollout_sha256": file_sha256(os.path.abspath(__file__)),
        "weights_sha256": _sha256_stream(weights) if os.path.isfile(weights) else None,
        "policy_type": cfg.get("type"),
        "chunk_size": cfg.get("chunk_size"),
        "horizon": cfg.get("horizon"),
        "n_obs_steps": cfg.get("n_obs_steps"),
        "checkpoint_n_action_steps": cfg.get("n_action_steps"),
        "effective_n_action_steps": effective_k,
        "temporal_ensemble_coeff": args_cli.temporal_ensemble_coeff,
        "ablate_images": args_cli.ablate_images,
        "reset_joint_targets": args_cli.reset_joint_targets,
        "isolate_policy_rng": args_cli.isolate_policy_rng,
        "step_dt": float(env.step_dt),
        "lerobot_version": lerobot_version,
    }


def open_rollout_log(env_cfg, task_id: str, env) -> RolloutLogWriter:
    """Start the per-episode log outputs/rollout/<timestamp>.jsonl, read by `store.py compare --rollout-log`.

    Call after the first reset: the header records the robot base and fixed object poses, which never change.
    It also records the eval file path and its SHA-256, so a log can be traced back to the exact eval settings.
    """
    eval_file = _repo_relative(inspect.getsourcefile(type(env_cfg)))
    eval_sha = file_sha256(eval_file)
    # The PID keeps two rollouts started in the same second from writing to the
    # same file and interleaving each other's lines into unparseable JSON.
    # Kept on one line: tests/test_rollout_comparison.py checks for this exact source text.
    path = os.path.join("outputs", "rollout", f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.jsonl")
    header = {
        "eval_file": eval_file,
        "eval_sha256": eval_sha,
        "task": task_id,
        "seed": args_cli.seed,
        "checkpoint": args_cli.policy_checkpoint_path,
        "num_envs": args_cli.num_envs,
        "episode_length_s": env_cfg.episode_length_s,
        "robot_base": asset_pose(env.scene, "robot"),
        "fixed_objects": {name: asset_pose(env.scene, name) for name in getattr(env_cfg, "fixed_object_names", [])},
    }
    # Execution fingerprint. On 2026-12-09 the same checkpoint path scored 0/20 and on
    # 2026-12-12 20/20, and the log could not say why: it turned out the first run had
    # overridden n_action_steps to 10. Record what actually ran. Never let this fail a run.
    try:
        header["run"] = run_fingerprint(env)
    except Exception as exc:  # noqa: BLE001
        header["run"] = {"error": repr(exc)}
    writer = RolloutLogWriter(path, header)
    print(f"[rollout] per-episode log: {writer.path}", flush=True)

    return writer


_REPLAY_IDS = None  # DIAG: set in main() from --episode_ids


def _replay_id(k: int) -> int:
    """DIAG: counted round k -> episode id whose factors it replays."""
    return k if _REPLAY_IDS is None else _REPLAY_IDS[k]


def reset_rollout_round(env, episode_start: int):
    """Reset a round with factors keyed by counted episode id.

    IsaacLab may auto-reset an env that finishes early.  The reset events use
    this context to restore that env's current factors during an auto-reset,
    so policy completion time cannot consume later counted episodes.  The
    episode ids are global, so ``num_envs`` only interleaves one fixed episode
    sequence across environment slots.
    """
    env._rollout_episode_ids = [episode_start + env_id for env_id in range(env.num_envs)]
    env._rollout_explicit_reset = True
    try:
        return env.reset()
    finally:
        env._rollout_explicit_reset = False


def main():
    task_id = resolve_task(args_cli.task)
    args_cli.task = task_id
    env_cfg = parse_env_cfg(task_id, device=args_cli.device, num_envs=args_cli.num_envs)
    robot_name = getattr(env_cfg, "robot_name", None)
    if robot_name != "franka_panda":
        raise ValueError(f"rollout.py supports Franka Panda tasks only, got robot_name={robot_name!r}.")
    # Same action space and robot settings as data collection.
    env_cfg.use_joint_position_actions()
    env_cfg.seed = args_cli.seed
    global _REPLAY_IDS
    if args_cli.episode_ids:
        _REPLAY_IDS = [int(x) for x in args_cli.episode_ids.split(",")]
        assert args_cli.num_envs == 1 and args_cli.eval_rounds == len(_REPLAY_IDS), "replay needs num_envs=1, eval_rounds=len(ids)"
        print(f"[rollout] DIAG replay episode ids = {_REPLAY_IDS}", flush=True)
    print(f"[rollout] seed = {env_cfg.seed}", flush=True)
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    print(f"[rollout] episode_length_s = {env_cfg.episode_length_s}", flush=True)

    if args_cli.eval_rounds <= 0:
        if hasattr(env_cfg.terminations, "time_out"):
            env_cfg.terminations.time_out = None
    max_episode_count = args_cli.eval_rounds
    env_cfg.recorders = None

    if args_cli.reset_joint_targets:
        reset_all = getattr(env_cfg.events, "reset_all", None)
        if reset_all is None:
            raise ValueError("--reset_joint_targets: this task has no 'reset_all' event term.")
        reset_all.params = {**(reset_all.params or {}), "reset_joint_targets": True}
        print("[rollout] reset_all: reset_joint_targets = True", flush=True)

    env: ManagerBasedRLEnv = gym.make(task_id, cfg=env_cfg).unwrapped

    # Warm up the renderer before the first reset. Headless Isaac Sim with
    # camera observations otherwise hangs the first env.reset() while the
    # Vulkan / DLSS / shader pipeline compiles — the worker sees no output
    # for several minutes and the eval looks dead. A handful of app updates
    # forces shader compilation and material warm-up to happen here, where
    # we can attribute it.
    print("[rollout] warming up renderer (20 app updates)...", flush=True)
    for _ in range(20):
        simulation_app.update()
    print("[rollout] resetting environment...", flush=True)
    # Every env interaction -- reset included -- must run under inference_mode.
    # IsaacLab's asset data buffers (e.g. RigidObjectData.root_link_pose_w) are
    # lazily refilled from PhysX on first access after a sim step, so whichever
    # mode the *step* runs in decides whether those cached tensors are inference
    # tensors. A reset outside inference_mode then does an in-place write
    # (`self._data.root_link_pose_w[env_ids] = ...`) on an inference tensor and
    # raises "Inplace update to inference tensor outside InferenceMode".
    with torch.inference_mode():
        # DIAG 12/22: the wide-layout reset (dev-wide tests) does not key positions by episode id; it draws them in
        # order from the global torch RNG, twice per episode (auto-reset at episode end + our explicit reset). So
        # episode i uses draw 2*i. Skip the draws of the earlier episodes to get exactly the same positions.
        if any(getattr(getattr(env_cfg.events, n, None), "func", None).__class__ is not type(None)
               and getattr(getattr(env_cfg.events, n).func, "__name__", "") == "reset_blocks_wide"
               for n in dir(env_cfg.events) if not n.startswith("__")):
            from simulator.tasks.toy_blocks_collection.toy_blocks_collection_wide_env_cfg import sample_wide_layout

            ids = _REPLAY_IDS or [0]
            assert ids == list(range(ids[0], ids[0] + len(ids))), "wide layout replay needs consecutive ids"
            for _ in range(2 * ids[0]):
                sample_wide_layout(1, env.device)
            print(f"[rollout] DIAG skipped {2 * ids[0]} wide-layout draws", flush=True)
        obs_dict, _ = reset_rollout_round(env, _replay_id(0))
        rollout_log = open_rollout_log(env_cfg, task_id, env)
    print("[rollout] env.reset() returned", flush=True)

    def instructions():
        """The task text per env after a reset: --policy_language_instruction for all, or each env's own text."""
        if args_cli.policy_language_instruction is not None:
            return args_cli.policy_language_instruction
        if hasattr(env_cfg, "task_text"):
            return [env_cfg.task_text(env, e) for e in range(env.num_envs)]
        return getattr(env_cfg, "task_description", None)

    language_instruction = instructions()
    policy_obs_dict = preprocess_obs_dict(obs_dict["policy"], language_instruction)
    camera_infos = get_camera_infos(env, policy_obs_dict)
    policy_obs_dict = apply_image_ablation(
        policy_obs_dict, camera_infos.keys(), args_cli.ablate_images
    )
    print(
        f"[rollout] camera_infos = {camera_infos}; loading policy...",
        flush=True,
    )

    policy = LeRobotSyncPolicy(
        policy_type=get_policy_type(args_cli.policy_type),
        pretrained_name_or_path=args_cli.policy_checkpoint_path,
        camera_infos=camera_infos,
        actions_per_chunk=args_cli.policy_action_horizon,
        temporal_ensemble_coeff=args_cli.temporal_ensemble_coeff,
        device=args_cli.device,
        debug_policy_shapes=args_cli.debug_policy_shapes,
        isolate_rng_seed=(args_cli.seed + 1_000_003) if args_cli.isolate_policy_rng else None,
    )

    # The success DoneTerm compares two assets' root positions; log that same
    # offset so failures are measurable. Names come from the term's own params,
    # so this follows whatever the task's success criterion uses.
    offset_assets = None
    placement_cfg = None
    success_term = getattr(env_cfg.terminations, "success", None)
    if success_term is not None:
        params = getattr(success_term, "params", {})
        cfgs = [v for v in params.values() if hasattr(v, "name")]
        if len(cfgs) == 2:
            offset_assets = (cfgs[0].name, cfgs[1].name)
            print(f"[rollout] logging final offset: {offset_assets[0]} - {offset_assets[1]}", flush=True)
        elif len(cfgs) > 2:
            # Tasks that put several objects into one container (toy blocks: three blocks
            # + storage_box). The container is the last SceneEntityCfg, which is how these
            # terms are written. The success flag is all-or-nothing, so on its own it cannot
            # separate "never picks anything up" from "gets two of three in" -- both read 0.
            # Logging each object's final offset in the container frame (the same frame the
            # success term measures in) recovers that, and it is what the failure breakdown
            # in the report is built from.
            placement_cfg = {
                "objects": [c.name for c in cfgs[:-1]],
                "container": cfgs[-1].name,
                "ranges": {k: params[k] for k in ("x_range", "y_range", "z_range") if k in params},
            }
            print(
                f"[rollout] logging final placement: {placement_cfg['objects']} "
                f"in the {placement_cfg['container']} frame",
                flush=True,
            )

    rate_limiter = RateLimiter(args_cli.step_hz)
    controller = Controller()
    controller.reset()

    setup_dual_viewports()


    # Parallel evaluation runs `num_envs` episodes per synchronized round. All
    # envs reset together, step in lockstep on a batched policy call, and the
    # policy is reset at each round boundary so its internal queues never mix
    # state across episodes. IsaacLab may auto-reset an env once it terminates;
    # reset events restore its current round factors, and we latch each env's
    # FIRST outcome (success vs. time out) via `done_mask`.
    num_envs = env.num_envs
    success_count, episodes_done = 0, 0
    # The first round starts from the reset above, which already produced obs_dict.
    needs_reset = False
    while simulation_app.is_running():
        if max_episode_count > 0 and episodes_done >= max_episode_count:
            break
        # Last round may need fewer than num_envs episodes; only count those.
        batch = (
            num_envs
            if max_episode_count <= 0
            else min(num_envs, max_episode_count - episodes_done)
        )
        # flush: stdout is block-buffered when redirected to a file, so without
        # this the round-by-round progress sits in the buffer for tens of minutes
        # and the run looks hung to anything watching the log (a watchdog killed
        # a healthy evaluation this way on 2026-12-11).
        print(
            f"[Evaluation] Evaluating episodes {episodes_done + 1}-{episodes_done + batch} "
            f"across {num_envs} parallel env(s)...",
            flush=True,
        )

        if needs_reset:
            with torch.inference_mode():
                obs_dict, _ = reset_rollout_round(env, _replay_id(episodes_done))
        needs_reset = True
        # Initial positions, lighting, and instructions of this round's episodes, right after reset.
        with torch.inference_mode():
            round_factors = start_factors(env.scene, env_cfg, range(batch))
        print(f"[rollout] DIAG start ep{_replay_id(episodes_done)} {round_factors[0]}", flush=True)
        language_instruction = instructions()
        if args_cli.ablate_images == "frozen":
            _IMAGE_ABLATION_CACHE.clear()
        for offset, factors in enumerate(round_factors):
            episode_index = episodes_done + offset
            instruction = (
                language_instruction[offset]
                if isinstance(language_instruction, (list, tuple))
                else language_instruction
            )
        policy.reset()
        controller.reset()
        done_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        success_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        video_frames: list[np.ndarray] = []
        # Last pre-step pose offset per env, so a failed episode can say HOW it
        # failed (near miss vs. never picked up) instead of only "failed".
        # Read before env.step(), because IsaacLab auto-resets a terminated env
        # inside step() and the post-step pose is already the next episode's.
        last_offset: list[dict | None] = [None] * num_envs
        last_placement: list[dict | None] = [None] * num_envs
        # Values a diag/ eval file computed inside its termination term (env._diag_info), copied
        # when the episode ends, i.e. before they are overwritten by the next episode.
        last_diag: list[dict | None] = [None] * num_envs
        # A final partial round still has a full simulator batch, but only the
        # first ``batch`` envs are counted.  Mark the remainder inactive so a
        # slow/failed extra env cannot keep the round alive or affect results.
        done_mask[batch:] = True

        while simulation_app.is_running():
            with torch.inference_mode():
                if controller.reset_state:
                    controller.reset()
                    break

                policy_obs_dict = apply_image_ablation(
                    preprocess_obs_dict(obs_dict["policy"], language_instruction),
                    camera_infos.keys(),
                    args_cli.ablate_images,
                )
                if args_cli.save_video and not bool(done_mask[0]):
                    frame = policy_obs_dict.get("front")
                    if frame is not None:
                        video_frames.append(
                            frame[0].detach().cpu().numpy().astype(np.uint8)
                        )

                if offset_assets is not None:
                    for e in range(batch):
                        if not bool(done_mask[e]):
                            a = env.scene[offset_assets[0]].data.root_pos_w[e]
                            b = env.scene[offset_assets[1]].data.root_pos_w[e]
                            d = (a - b).detach().cpu().numpy()
                            last_offset[e] = {
                                "dx": float(d[0]),
                                "dy": float(d[1]),
                                "dz": float(d[2]),
                            }

                if placement_cfg is not None:
                    try:
                        container = env.scene[placement_cfg["container"]]
                        c_pos = container.data.root_pos_w
                        c_quat = container.data.root_quat_w
                        ranges = placement_cfg["ranges"]
                        for e in range(batch):
                            if bool(done_mask[e]):
                                continue
                            objs = {}
                            for name in placement_cfg["objects"]:
                                off = quat_apply_inverse(
                                    c_quat, env.scene[name].data.root_pos_w - c_pos
                                )[e]
                                off = off.detach().cpu().numpy()
                                entry = {
                                    "dx": float(off[0]),
                                    "dy": float(off[1]),
                                    "dz": float(off[2]),
                                }
                                if len(ranges) == 3:
                                    entry["inside"] = bool(
                                        ranges["x_range"][0] < off[0] < ranges["x_range"][1]
                                        and ranges["y_range"][0] < off[1] < ranges["y_range"][1]
                                        and ranges["z_range"][0] < off[2] < ranges["z_range"][1]
                                    )
                                objs[name] = entry
                            rec: dict = {"objects": objs}
                            if len(ranges) == 3:
                                rec["num_inside"] = sum(1 for v in objs.values() if v["inside"])
                                rec["num_objects"] = len(objs)
                            last_placement[e] = rec
                    except Exception as exc:  # logging must never break an evaluation
                        print(f"[rollout] final-placement logging disabled: {exc}", flush=True)
                        placement_cfg = None

                actions = policy.get_action(policy_obs_dict).to(env.device)
                obs_dict, _, reset_terminated, reset_time_outs, _ = env.step(actions)

                newly_done = (reset_terminated | reset_time_outs) & ~done_mask
                diag_info = getattr(env, "_diag_info", None)
                if diag_info is not None:
                    try:  # logging must never break an evaluation
                        for e in range(batch):
                            if bool(newly_done[e]):
                                last_diag[e] = {k: v[e].tolist() for k, v in diag_info.items()}
                    except Exception as exc:
                        print(f"[rollout] diag-info logging failed: {exc}", flush=True)
                # A success DoneTerm reports via `terminated`; time out via `truncated`.
                success_mask |= reset_terminated & newly_done
                done_mask |= reset_terminated | reset_time_outs
                if bool(done_mask.all()):
                    break
                if rate_limiter:
                    rate_limiter.sleep(env)

        for e in range(batch):
            status = "succeeded" if success_mask[e] else "failed" if done_mask[e] else "aborted"
            instruction = language_instruction[e] if isinstance(language_instruction, list) else language_instruction
            factors = dict(round_factors[e])
            if last_offset[e] is not None:
                factors["final_offset"] = last_offset[e]
            if last_placement[e] is not None:
                factors["final_placement"] = last_placement[e]
            if last_diag[e] is not None:
                factors["diag"] = last_diag[e]
            rollout_log.write_episode(episodes_done + e, status, factors, instruction)
        rollout_log.flush()

        if args_cli.save_video and video_frames:
            import imageio.v2 as imageio

            os.makedirs(args_cli.save_video, exist_ok=True)
            # H.264 so the clip plays anywhere, including Notion and browsers.
            out = os.path.join(
                args_cli.save_video,
                f"ep{_replay_id(episodes_done):03d}_{'succeeded' if bool(success_mask[0]) else 'failed'}.mp4",
            )
            # One frame is appended per env.step(), i.e. at the 60 Hz control rate, so
            # the clip must play back at 60 fps to be real time. The cameras run at
            # update_period=1/30, so every second frame repeats the one before it;
            # dropping the duplicates halves the file and removes the stutter that
            # made the arm look like it was twitching.
            deduped = [f for i, f in enumerate(video_frames)
                       if i == 0 or not np.array_equal(f, video_frames[i - 1])]
            fps = 60 if len(deduped) == len(video_frames) else 30
            imageio.mimwrite(out, deduped, fps=fps, codec="libx264", quality=6)
            print(
                f"[rollout] video: {out} ({len(deduped)} frames @ {fps} fps,"
                f" {len(video_frames) - len(deduped)} duplicates dropped)",
                flush=True,
            )

        round_success = int(success_mask[:batch].sum().item())
        success_count += round_success
        episodes_done += batch
        print(
            f"[Evaluation] round done: {round_success}/{batch} succeeded; "
            f"cumulative success rate: {success_count / episodes_done:.3f} "
            f"[{success_count}/{episodes_done}]",
            flush=True,
        )

    if max_episode_count > 0:
        print(
            f"[Evaluation] Final success rate: {success_count / max_episode_count:.3f} "
            f" [{success_count}/{max_episode_count}]"
        )

    rollout_log.close()
    print(
        f"[rollout] per-episode log written to {rollout_log.path}; compare it with your dataset's store:"
        f" uv run python scripts/store.py compare --store stores/<repo_name> --spec <your spec>.ttl --rollout-log {rollout_log.path}",
        flush=True,
    )

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        # Isaac Sim can hang on shutdown after an error; exit hard so the shell sees the failure.
        os._exit(1)
