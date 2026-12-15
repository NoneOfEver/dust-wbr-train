"""Run chassis3's named torque trials in Isaac Sim and record constraint errors."""

import argparse
import json
from pathlib import Path
import traceback
from xml.etree import ElementTree

from isaacsim import SimulationApp


def main(args):
    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from isaacsim.core.utils.stage import add_reference_to_stage
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema, PhysicsSchemaTools, UsdGeom, UsdPhysics, UsdShade

    model = ElementTree.parse(args.mjcf)
    baseline = json.loads(args.baseline.read_text())
    world = World(physics_dt=baseline["dt_s"], rendering_dt=baseline["dt_s"], stage_units_in_meters=1)
    prim = add_reference_to_stage(str(args.asset.resolve()), "/World/Robot")
    spawn = (0.0, 0.0, 0.2535856213547)
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(*spawn))
    stage = omni.usd.get_context().get_stage()
    PhysicsSchemaTools.addGroundPlane(stage, "/World/Ground", "Z", 50.0, Gf.Vec3f(0), Gf.Vec3f(.5))
    material = UsdShade.Material.Define(stage, "/World/GroundMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(1.0)
    physics.CreateDynamicFrictionAttr(1.0)
    physics.CreateRestitutionAttr(0.0)
    for p in stage.Traverse():
        if p.GetPath().HasPrefix("/World/Ground") and p.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose="physics")
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert len(roots) == 1, [p.GetPath() for p in roots]
    robot = world.scene.add(Articulation(str(roots[0].GetPath()), name="chassis3"))

    site_specs = {
        site.get("name"): (body.get("name"), [float(v) for v in site.get("pos").split()])
        for body in model.iter("body") for site in body.findall("site")
    }
    equality = model.find("equality")
    pairs = [[site_specs[node.get(key)] for key in ("site1", "site2")] for node in equality.findall("connect")]

    contacts = set()

    def report(headers, _):
        for header in headers:
            a, b = [str(PhysicsSchemaTools.intToSdfPath(h)) for h in (header.collider0, header.collider1)]
            contacts.add(tuple(sorted((a, b))))

    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
    report_handle = get_physx_simulation_interface().subscribe_contact_report_events(report)
    output = {}
    for name, trial in baseline["results"].items():
        if args.trials and name not in args.trials:
            continue
        contacts.clear()
        world.reset()
        initial_position = robot.get_world_poses()[0][0].copy()
        joint_names = {name: i for i, name in enumerate(robot.dof_names)}
        drive_indices = np.asarray([joint_names[node.get("joint")] for node in model.findall("./actuator/motor")])
        coupling_indices = np.asarray([
            [joint_names[node.get("joint1")], joint_names[node.get("joint2")]]
            for node in equality.findall("joint")
        ])
        body_names = {name: i for i, name in enumerate(robot.body_names)}
        body_indices = np.asarray([[body_names[body] for body, _ in pair] for pair in pairs])
        offsets = np.asarray([[pos for _, pos in pair] for pair in pairs])
        effort = np.asarray([trial["effort_nm"]], dtype=np.float32)
        peak_anchor = 0.0
        peak_transmission = 0.0
        peak_speed = 0.0
        first_speed = None
        first_contacts = None
        for step in range(baseline["steps"]):
            robot.set_joint_efforts(effort, joint_indices=drive_indices)
            world.step(render=False)
            joint_pos = robot.get_joint_positions()[0]
            joint_vel = robot.get_joint_velocities()[0]
            if step == 0:
                first_speed = joint_vel[drive_indices].tolist()
                first_contacts = sorted(contacts)
            peak_speed = max(peak_speed, float(np.max(np.abs(joint_vel))))
            links = robot._physics_view.get_link_transforms()[0][body_indices]
            assert np.isfinite(links).all() and np.isfinite(joint_vel).all() and peak_speed < 1e5, (name, step, peak_speed)
            vector_part = links[..., 3:6]
            twice_cross = 2 * np.cross(vector_part, offsets)
            world_points = links[..., :3] + offsets + links[..., 6:] * twice_cross + np.cross(vector_part, twice_cross)
            peak_anchor = max(peak_anchor, float(np.max(np.linalg.norm(world_points[:, 0] - world_points[:, 1], axis=-1))))
            delta = joint_pos[coupling_indices[:, 0]] - joint_pos[coupling_indices[:, 1]]
            peak_transmission = max(peak_transmission, float(np.max(np.abs(delta))))

        self_contacts = sorted(pair for pair in contacts if all(path.startswith("/World/Robot/") for path in pair))
        contacted_wheels = sorted({
            Path(path).name
            for pair in contacts if any(path.startswith("/World/Ground/") for path in pair)
            for path in pair if path.endswith("_wheel_tire_collision")
        })
        output[name] = {
            "initial_root_pos_m": initial_position.tolist(),
            "root_pos_m": robot.get_world_poses()[0][0].tolist(),
            "drive_pos_rad": joint_pos[drive_indices].tolist(),
            "peak_closure_anchor_distance_m": peak_anchor,
            "peak_transmission_difference_rad": peak_transmission,
            "peak_joint_speed": peak_speed,
            "first_step_drive_speed": first_speed,
            "first_step_contacts": first_contacts,
            "self_contact_pairs": self_contacts,
            "wheels_with_ground_contact": contacted_wheels,
        }
        print("RESULT", name, json.dumps(output[name], allow_nan=False), flush=True)
    del report_handle
    report = {
        "asset": args.asset.name,
        "dt_s": baseline["dt_s"],
        "steps": baseline["steps"],
        "actuators": baseline["actuators"],
        "results": output,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", type=Path)
    parser.add_argument("mjcf", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", nargs="+")
    args = parser.parse_args()
    app = SimulationApp({"headless": True, "disable_viewport_updates": True})
    try:
        main(args)
    except Exception:
        traceback.print_exc()
        app.close()
        raise SystemExit(1)
    else:
        app.close()
