from pathlib import Path
import argparse
from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np
from chassis3_traction import (
    DT, FIELDS, TRIALS, add_ground, add_tpu, empty_contacts, row,
)

def run(root, out, trials=TRIALS):
    from chassis3_balance import STEP_EDGE_M

    scene = root / "chassis3_mujoco_scene.xml"
    stop_names = [node.get("geom1") for node in ET.parse(scene).findall("./contact/pair")]
    out.mkdir(exist_ok=True, parents=True)
    for name, trial in trials.items():
        if trial.tpu == "soft":
            continue
        challenge = hasattr(trial, "height_m")
        if trial.tpu == "off" or challenge:
            definition = ET.parse(scene)
            definition.find("compiler").set("meshdir", str(root / "meshes"))
            contact = definition.find("contact")
            if trial.tpu == "off":
                for node in contact.findall("pair"):
                    contact.remove(node)
            if challenge:
                worldbody = definition.find("worldbody")
                obstacle = worldbody.find("geom[@name='step_20cm']")
                height = trial.height_m
                if height:
                    obstacle.set("pos", f"{STEP_EDGE_M + 0.30} -0.137 {height / 2}")
                    obstacle.set("size", f"0.30 0.55 {height / 2}")
                else:
                    worldbody.remove(obstacle)
            m = mj.MjModel.from_xml_string(ET.tostring(definition.getroot(), encoding="unicode"))
        else:
            m = mj.MjModel.from_xml_path(str(scene))
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        joints = m.actuator_trnid[:,0]
        qadr = m.jnt_qposadr[joints]
        qvel = m.jnt_dofadr[joints]
        base_id = m.body("base").id
        wheel_ids = [m.body(s+"_wheel").id for s in ("left","right")]
        floor = m.geom("floor").id
        step_geom = m.geom("step_20cm").id if challenge and trial.height_m else -1
        wheel_geom = {i: wheel_ids.index(b) for i, b in enumerate(m.geom_bodyid) if b in wheel_ids and m.geom_type[i] == mj.mjtGeom.mjGEOM_CYLINDER}
        stops = {m.geom(s).id: i for i, s in enumerate(stop_names)}
        rows = []
        control = trial.controller()
        for step in range(trial.steps):
            omega = d.xmat[base_id].reshape(3,3) @ d.qvel[3:6]
            axle_x = float(d.xpos[wheel_ids, 0].mean())
            effort, support = control(step, d.qpos[qadr[:4]], d.qvel[qvel[:4]], d.qpos[3:7], omega, axle_x)
            d.ctrl[:] = effort
            d.xfrc_applied[base_id,4] = support
            if challenge:
                d.xfrc_applied[base_id, 0] = trial.push(step)
            mj.mj_step(m, d)
            contacts = empty_contacts()
            step_impulse = shin_step_impulse = 0.0
            for i, c in enumerate(d.contact):
                a, b = c.geom
                if floor not in (a,b) and step_geom not in (a,b) and a not in stops and b not in stops:
                    continue
                frc = np.empty(6)
                mj.mj_contactForce(m, d, i, frc)
                if floor in (a,b):
                    robot_geom = b if a == floor else a
                    impulse = c.frame.reshape(3,3).T @ frc[:3] * (DT if a == floor else -DT)
                    shin = m.body(int(m.geom_bodyid[robot_geom])).name.endswith("_shin")
                    add_ground(contacts,wheel_geom.get(robot_geom),impulse,shin=shin)
                elif step_geom in (a,b):
                    robot_geom = b if a == step_geom else a
                    step_impulse += abs(frc[0]) * DT
                    if m.body(int(m.geom_bodyid[robot_geom])).name.endswith("_shin"):
                        shin_step_impulse += abs(frc[0]) * DT
                elif a in stops or b in stops:
                    add_tpu(contacts,stops[a] if a in stops else stops[b],frc[0]*DT,c.dist)
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_comVel(m, d)
            speeds = []
            for body in wheel_ids:
                velocity = np.empty(6)
                mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, body, velocity, 0)
                speeds.append(velocity[1])
            rows.append(row(step,d.qpos[:3],d.qpos[3:7],d.xpos[wheel_ids],speeds,d.qpos[qadr],d.qvel[qvel],effort,support,contacts,d.subtree_com[base_id]))
            if challenge:
                rows[-1].extend([step_impulse, shin_step_impulse])
        fields = FIELDS + (["step_normal_ns", "shin_step_normal_ns"] if challenge else [])
        np.savetxt(out / f"mj_{name}.csv", rows, delimiter=",", header=",".join(fields),comments="")
        samples = np.asarray(rows)
        print(name, "end", samples[-1, 1:5], flush=True)

if __name__ == "__main__":
    from chassis3_balance import BALANCE_TRIALS, CHALLENGES

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--challenge", action="store_true")
    args = parser.parse_args()
    run(args.root.resolve(), args.output.resolve(), CHALLENGES if args.challenge else BALANCE_TRIALS if args.balance else TRIALS)
