import gymnasium as gym


gym.register(
    id="HCIS-CupStacking-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_env_cfg:CupStackingEnvCfg",
    },
)

gym.register(
    id="HCIS-CupStacking-SingleArm-EvalAligned-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_eval_aligned_env_cfg:CupStackingEvalAlignedEnvCfg",
    },
)

gym.register(
    id="HCIS-CupStacking-SingleArm-GapFill-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_gapfill_env_cfg:CupStackingGapFillEnvCfg",
    },
)

gym.register(
    id="HCIS-CupStacking-SingleArm-Fixed-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_fixed_env_cfg:CupStackingFixedEnvCfg",
    },
)
