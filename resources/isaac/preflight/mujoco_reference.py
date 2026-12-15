"""Capture the source Chassis3 mass properties, axes and nominal pose."""
import argparse
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np


def collect(repo):
    sys.path.insert(0, str(repo.resolve()))
    from chassis3 import ACTUATORS, JOINTS, load_chassis3

    model = load_chassis3(controlled=True, arena="flat")
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    names = [model.body(i).name for i in range(1, model.nbody)]
    bodies = {}
    for i, name in enumerate(names, 1):
        frame = data.xmat[i].reshape(3, 3)
        principal = frame.T @ data.ximat[i].reshape(3, 3)
        bodies[name] = {
            "mass_kg": float(model.body_mass[i]),
            "com_local_m": model.body_ipos[i].tolist(),
            "inertia_local_kgm2": (principal @ np.diag(model.body_inertia[i]) @ principal.T).tolist(),
            "world_position_m": data.xpos[i].tolist(),
        }

    joints = {}
    for i in range(model.njnt):
        name = model.joint(i).name
        joints[name] = {
            "type": int(model.jnt_type[i]),
            "axis_world": data.xaxis[i].tolist(),
            "anchor_world_m": data.xanchor[i].tolist(),
        }
    model.opt.gravity[:] = 0.
    model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
    pulses = {}
    for name in JOINTS:
        joint = model.joint(name)
        adr = joint.dofadr[0]
        actuator, = np.flatnonzero(model.actuator_trnid[:, 0] == joint.id)
        responses = []
        for sign in (-1, 1):
            mj.mj_resetDataKeyframe(model, data, 0)
            for i in range(model.neq):
                if model.equality(i).name.startswith("startup_fixture_"):
                    data.eq_active[i] = False
            data.ctrl[actuator] = sign * .5
            max_mimic_error = 0.
            for _ in range(8):
                mj.mj_step(model, data)
                for side in ("left", "right"):
                    for pivot, drive in (("thigh_pivot", "front_drive"), ("first_pivot", "rear_drive")):
                        a = data.joint(f"{side}_{pivot}").qpos[0]
                        b = data.joint(f"{side}_{drive}").qpos[0]
                        max_mimic_error = max(max_mimic_error, abs(a - b))
            responses.append(dict(dq_rad_s=float(data.qvel[adr]), max_mimic_error_rad=max_mimic_error))
        pulses[name] = responses
    mj.mj_resetDataKeyframe(model, data, 0)
    return {
        "pulses": pulses,
        "mujoco_version": mj.__version__,
        "dt_s": float(model.opt.timestep),
        "root_pose": data.qpos[:7].tolist(),
        "bodies": bodies,
        "joints": joints,
        "drives": list(JOINTS),
        "actuator_limits_nm": {joint: model.actuator_ctrlrange[model.actuator(actuator).id].tolist()
                               for joint, actuator in zip(JOINTS, ACTUATORS)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args.repo), indent=2, allow_nan=False) + "\n")
