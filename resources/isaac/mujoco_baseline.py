"""Record chassis3's half-second open-loop MuJoCo trials as JSON."""

import json
from pathlib import Path

import mujoco
import numpy as np


def main():
    scene = Path(__file__).resolve().parents[1] / "chassis3_mujoco_scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    actuator_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index)
        for index in range(model.nu)
    ]
    drive_addresses = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    trials = {"drop": np.zeros(model.nu)}
    trials.update({f"motor_{index}": effort for index, effort in enumerate(np.eye(model.nu))})
    trials["forward"] = [0, 0, 0, 0, -1, 1]

    steps = 250
    results = {}
    for name, effort in trials.items():
        mujoco.mj_resetData(model, data)
        peak = 0.0
        for _ in range(steps):
            data.ctrl[:] = effort
            mujoco.mj_step(model, data)
            equality = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
            peak = max(peak, np.max(np.abs(data.efc_pos[equality]), initial=0.0))
        results[name] = {
            "effort_nm": np.asarray(effort).tolist(),
            "root_pos_m": data.qpos[:3].tolist(),
            "drive_pos_rad": data.qpos[drive_addresses].tolist(),
            "peak_equality_residual": float(peak),
        }

    print(json.dumps({
        "mujoco_version": mujoco.__version__,
        "dt_s": model.opt.timestep,
        "steps": steps,
        "actuators": actuator_names,
        "results": results,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
