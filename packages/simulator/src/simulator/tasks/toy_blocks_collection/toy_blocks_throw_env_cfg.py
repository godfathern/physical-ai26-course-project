"""G10 extra (branch swing-toy): Toy Blocks task where the robot THROWS each block into the box.

Same scene, robot, cameras, blocks, block randomization, lighting and success check as the course task
(``ToyBlocksCollectionEnvCfg``). Only two things change:

1. The storage box moves from (3.0, 0.8) to THROW_BOX_POS, straight ahead of the robot and about 0.97 m
   from its base (the course box is 0.54 m away). That is past where the gripper can comfortably reach
   above the box, so the block has to be thrown, not placed. The box keeps the course yaw, so its long
   side (0.30 m) lies along the throw direction, which is where throws scatter most.
   Fits on the table: the table (table_0000) is 1.23 m across, centred at (3.3, 1.1); the box footprint
   here spans world x 3.20-3.41, y 1.17-1.46, at most 0.38 m from the table centre, and leaves 0.17 m
   between the box and the nearest block start position.
2. The box is kinematic: blocks collide with it, but nothing can move it. As a 0.1 kg rigid body, a block
   landing near its far wall shoved it 2-4 cm and the next throw missed the moved box (Brev, round 3,
   2026-12-20). Raising only its mass to 2 kg made it worse (round 4: moved up to 26 cm, likely because
   the USD's inertia was not scaled with the mass). A storage box on a table does not slide when a toy
   drops into it.
3. The instruction says "throw" instead of "pick up ... and place".

The scripted thrower is ``simulator/datagen/state_machine/toy_blocks_throw.py``.
"""

from isaaclab.sim.schemas import RigidBodyPropertiesCfg
from isaaclab.utils import configclass

from .toy_blocks_collection_env_cfg import ToyBlocksCollectionEnvCfg

# World x, y, z of the box root (z = the course value: the box bottom resting on the table top).
THROW_BOX_POS: tuple[float, float, float] = (3.3, 1.32, 0.36348)


@configclass
class ToyBlocksThrowEnvCfg(ToyBlocksCollectionEnvCfg):
    task_description: str = "throw the bridge, the cylinder and the triangle into the storage box."
    task_description_template: str = "throw the {green_block}, the {blue_block} and the {red_block} into the storage box."

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.storage_box.init_state.pos = THROW_BOX_POS
        self.scene.storage_box.spawn = self.scene.storage_box.spawn.replace(
            rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True)
        )
