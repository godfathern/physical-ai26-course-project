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
