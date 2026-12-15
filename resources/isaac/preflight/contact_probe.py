"""Generate a matched initial state and run a controller-free MuJoCo contact probe."""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


def run(repo, output, mode):
    sys.path.insert(0, str(repo.resolve()))
    from adapter import load_simulation
    from chassis3 import JOINTS

    edge = mode == "edge"
    sim = load_simulation("chassis3", arena="step" if edge else "flat",
                          step_depth=1. if edge else None)
    sim.release_fixture()
    model, data = sim.model, sim.data
    if edge:
        data.qpos[0] = 1.30
    data.qpos[2] += .04 if mode == "drop" else .001
    data.qvel[0] = 0. if mode == "drop" else .5
    drive_velocity = np.zeros(6)
    if mode == "roll":
        drive_velocity[:2] = [.5 / .058, -.5 / .058]
    data.qvel[sim.vadr] = drive_velocity
    root = data.qpos[:7].tolist()
    root_velocity = data.qvel[:6].tolist()
    effect = {"effort": [0.] * 6}
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{mode}_input.json").write_text(json.dumps(dict(
        contact_probe=mode, dt=model.opt.timestep, initial=root, root_velocity=root_velocity,
        initial_drive_velocity=drive_velocity.tolist(), joints=JOINTS,
        springs=sim.spring_force_n.tolist(), rows=[effect] * 220)))
    data.ctrl[:] = 0.
    data.qfrc_applied[sim.spring_dofs] = sim.spring_force_n
    wheels = [model.body(f"{side}_wheel").id for side in ("left", "right")]
    samples = []
    for _ in range(220):
        mujoco.mj_step(model, data)
        loads = np.zeros((2, 2))
        for i in range(data.ncon):
            contact = data.contact[i]
            a, b = map(int, contact.geom)
            if model.geom_bodyid[b] == 0:
                a, b = b, a
            if model.geom_bodyid[a] != 0 or model.geom_bodyid[b] not in wheels:
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, wrench)
            world_force = contact.frame.reshape(3, 3).T @ wrench[:3]
            loads[int(model.geom(a).name == "step_20cm"), wheels.index(model.geom_bodyid[b])] += abs(world_force[2])
        samples.append(dict(root=data.qpos[:7].tolist(), joints=data.qpos[sim.qadr].tolist(),
                            wheel_vertical_force_n=loads.tolist()))
    (output / f"{mode}_mj.json").write_text(json.dumps({"dt": model.opt.timestep, "rows": samples}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("drop", "slide", "roll", "edge"))
    args = parser.parse_args()
    run(args.repo, args.output, args.mode)
