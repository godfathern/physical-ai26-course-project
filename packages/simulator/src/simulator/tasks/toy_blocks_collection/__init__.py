import gymnasium as gym


# Course default collection task. Our dataset toy_v1 (54 demos) was collected with it.
# Its block start positions and lighting do NOT match the graded evaluation
# (eval/toy_blocks_collection_eval.py) -- see the EvalAligned task below.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_env_cfg:ToyBlocksCollectionEnvCfg",
    },
)

# G10 addition: same task with every randomized factor (block start positions and
# jitter, light intensity and colour temperature, instruction wording weights) copied
# from the graded evaluation file. Our dataset toy_aligned_v1 (60 demos) was collected
# with it. scripts/datagen/generate.py finds the scripted state machine for this id by
# stripping "-EvalAligned" (see main() there), so no new state machine is needed.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-EvalAligned-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_eval_aligned_env_cfg:ToyBlocksCollectionEvalAlignedEnvCfg",
    },
)

gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-Fixed-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_fixed_env_cfg:ToyBlocksCollectionFixedEnvCfg",
    },
)

# G10 addition (2026-12-12): wide randomization for the dataset toy_wide_v1 -- each block placed
# independently over a region covering the default and the graded layouts (held-out "Layout C"
# excluded), wider lighting, 0.5/0.5 wording. See toy_blocks_collection_wide_env_cfg.py.
# scripts/datagen/generate.py maps this id to the customized state machine
# (datagen/state_machine/toy_blocks_collection_wide.py), not the course one.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-Wide-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_wide_env_cfg:ToyBlocksCollectionWideEnvCfg",
    },
)

# G10 extra (branch swing-toy): the robot THROWS each block into a box moved ~1 m away.
# scripts/datagen/generate.py maps this id to the throw state machine
# (datagen/state_machine/toy_blocks_throw.py). See toy_blocks_throw_env_cfg.py.
gym.register(
    id="HCIS-ToyBlocksThrow-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_throw_env_cfg:ToyBlocksThrowEnvCfg",
    },
)

# G10 addition (2026-12-13): held-out Layout C, ONLY to check that the course state machine can
# solve it (generate.py strips "-LayoutCCheck" and uses the course state machine). Never training data.
gym.register(
    id="HCIS-ToyBlocksCollection-SingleArm-LayoutCCheck-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.toy_blocks_collection_wide_env_cfg:ToyBlocksCollectionLayoutCCheckEnvCfg",
    },
)
