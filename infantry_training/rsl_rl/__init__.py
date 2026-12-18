"""Infantry tasks. Import after starting Isaac Sim."""
import gymnasium as gym

from infantry_training.version import ROBOT_ID

TASK_ID = f"{ROBOT_ID}-Flat-v0"
STAIRS_TASK_ID = f"{ROBOT_ID}-Stairs-v0"
RECOVER_TASK_ID = f"{ROBOT_ID}-Recover-v0"

gym.register(
    id=TASK_ID,
    entry_point="infantry_training.rsl_rl.flat:InfantryFlatEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "infantry_training.rsl_rl.flat:InfantryFlatCfg",
            "rsl_rl_cfg_entry_point": "infantry_training.rsl_rl.agents.rsl_rl_ppo_cfg:InfantryFlatPPORunnerCfg"},
)

gym.register(
    id=STAIRS_TASK_ID,
    entry_point="infantry_training.rsl_rl.stairs:InfantryStairsEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "infantry_training.rsl_rl.stairs:InfantryStairsCfg",
            "rsl_rl_cfg_entry_point": "infantry_training.rsl_rl.agents.rsl_rl_ppo_cfg:InfantryFlatPPORunnerCfg"},
)

gym.register(
    id=RECOVER_TASK_ID,
    entry_point="infantry_training.rsl_rl.recover:InfantryRecoverEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "infantry_training.rsl_rl.recover:InfantryRecoverCfg",
            "rsl_rl_cfg_entry_point": "infantry_training.rsl_rl.agents.rsl_rl_ppo_cfg:InfantryFlatPPORunnerCfg"},
)
