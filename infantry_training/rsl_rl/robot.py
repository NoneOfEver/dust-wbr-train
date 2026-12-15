"""Infantry articulation with explicit joint PD and physical spring effort targets."""
from os import environ
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg

from infantry_training.version import ROBOT_ID

LEG_JOINTS = ("left_rear_drive", "left_front_drive", "right_rear_drive", "right_front_drive")
WHEEL_JOINTS = ("left_wheel_spin", "right_wheel_spin")
SPRING_JOINTS = ("left_spring_slide", "right_spring_slide")
SPRING_FORCE_N = 300.0

_ASSET = (
    Path(__file__).resolve().parents[2]
    / "resources" / "robots" / ROBOT_ID / f"{ROBOT_ID}.usd"
)


class InfantryArticulation(Articulation):
    def write_data_to_sim(self):
        # Keep the passive assist active even after a task resets its commands.
        spring_ids = self.actuators["springs"].joint_indices
        self.data.joint_effort_target[:, spring_ids] = SPRING_FORCE_N
        super().write_data_to_sim()


INFANTRY_CFG = ArticulationCfg(
    class_type=InfantryArticulation,
    spawn=sim_utils.UsdFileCfg(usd_path=environ.get("INFANTRY_USD", str(_ASSET)), copy_from_source=True),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.25308562),
        rot=(0.0, 0.0, 0.0, 1.0),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    actuators={
        "legs": IdealPDActuatorCfg(
            joint_names_expr=list(LEG_JOINTS),
            stiffness=60.0,
            damping=2.0,
            effort_limit=40.0,
            effort_limit_sim=40.0,
        ),
        "wheels": IdealPDActuatorCfg(
            joint_names_expr=list(WHEEL_JOINTS),
            stiffness=0.0,
            damping=0.0,
            effort_limit=4.748985507246377,
            effort_limit_sim=4.748985507246377,
        ),
        "springs": IdealPDActuatorCfg(
            joint_names_expr=list(SPRING_JOINTS),
            stiffness=0.0,
            damping=0.0,
            effort_limit=SPRING_FORCE_N,
            effort_limit_sim=SPRING_FORCE_N,
        ),
    },
)
