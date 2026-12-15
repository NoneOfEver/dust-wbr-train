from pathlib import Path
import argparse
import traceback
from isaacsim import SimulationApp

def run(root, out, *, balance=False, challenge=False):
    import numpy as np
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim
    from isaacsim.core.utils.stage import add_reference_to_stage
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics, UsdShade
    from chassis3_traction import (
        DT, SPAWN, TRIALS, FIELDS, empty_contacts, add_ground, add_tpu, row,
    )
    from xml.etree import ElementTree
    from chassis3_balance import BALANCE_TRIALS, CHALLENGES, STEP_EDGE_M

    out.mkdir(exist_ok=True, parents=True)
    model = ElementTree.parse(root / "chassis3_robot.xml")
    motor_names = [motor.get("joint") for motor in model.findall("./actuator/motor")]
    geoms = {g.get("name"):g.get("mesh") for g in model.iter("geom")}
    stop_meshes = {geoms[pair.get("geom1")]: i for i,pair in enumerate(model.findall("./contact/pair"))}
    world = World(physics_dt=DT, rendering_dt=DT, stage_units_in_meters=1)
    prim = add_reference_to_stage(str(root / "isaac/chassis3_candidate.usd"), "/World/Robot")
    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(0,0,SPAWN))
    stage = omni.usd.get_context().get_stage()
    PhysicsSchemaTools.addGroundPlane(stage, "/World/Ground", "Z", 50.0, Gf.Vec3f(0), Gf.Vec3f(.5))

    def material(path):
        mat = UsdShade.Material.Define(stage, path)
        physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        physics.CreateStaticFrictionAttr(1.0)
        physics.CreateDynamicFrictionAttr(1.0)
        physics.CreateRestitutionAttr(0.0)
        return mat

    ground = material("/World/GroundMaterial")
    tpu = material("/World/TPUMaterial")
    compliance = PhysxSchema.PhysxMaterialAPI.Apply(tpu.GetPrim())
    compliance.CreateCompliantContactStiffnessAttr(50000.0)
    compliance.CreateCompliantContactDampingAttr(120.0)
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert len(roots) == 1
    base = roots[0]
    articulation = PhysxSchema.PhysxArticulationAPI(base)
    robot = world.scene.add(Articulation(str(base.GetPath()), name="chassis3"))
    base_view = None if balance else world.scene.add(RigidPrim(str(base.GetPath()), name="base_torque_view"))
    soft_pads = []
    for p in stage.Traverse(Usd.TraverseInstanceProxies()):
        if p.GetPath().HasPrefix("/World/Ground") and p.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(ground, materialPurpose="physics")
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
        if p.GetName() in stop_meshes and p.HasAPI(UsdPhysics.CollisionAPI):
            soft_pads.append(p.GetPath())
    assert len(soft_pads) == 2, soft_pads

    path_cache = {}
    step_impulse = shin_step_impulse = 0.0
    sample = empty_contacts()
    def path_for(identity):
        if identity not in path_cache:
            path_cache[identity] = str(PhysicsSchemaTools.intToSdfPath(identity))
        return path_cache[identity]

    def contact_report(headers, data, anchors):
        nonlocal step_impulse, shin_step_impulse
        for h in headers:
            if not h.num_contact_data:
                continue
            a,b = path_for(h.collider0),path_for(h.collider1)
            a_floor, b_floor = a.startswith("/World/Ground/"), b.startswith("/World/Ground/")
            begin = h.contact_data_offset
            points = [data[i] for i in range(begin,begin+h.num_contact_data)]
            if a_floor or b_floor:
                collider = b if a_floor else a
                wheel = 0 if "left_wheel_tire_collision" in collider else (1 if "right_wheel_tire_collision" in collider else None)
                normal = sum((np.asarray(c.impulse) for c in points),np.zeros(3))
                # Normalize the report to the force on the robot rather than the plane.
                sign = 1 if normal[2] >= 0 else -1
                begin_f = h.friction_anchors_offset
                friction = sum((np.asarray(anchors[i].impulse) for i in range(begin_f,begin_f+h.num_friction_anchors_data)),np.zeros(3))
                add_ground(sample,wheel,sign*(normal+friction),shin="_shin/collisions" in collider)
            elif "/World/TestStep" in (a, b):
                collider = b if a == "/World/TestStep" else a
                impulse = sum(float(np.linalg.norm(point.impulse)) for point in points)
                step_impulse += impulse
                if "_shin/collisions" in collider:
                    shin_step_impulse += impulse
            else:
                names = (a.rsplit("/",1)[-1],b.rsplit("/",1)[-1])
                for path in names:
                    if path in stop_meshes:
                        for point in points:
                            add_tpu(sample,stop_meshes[path],float(np.linalg.norm(point.impulse)),point.separation)
                        break

    sub = get_physx_simulation_interface().subscribe_full_contact_report_events(contact_report)
    trials = CHALLENGES if challenge else BALANCE_TRIALS if balance else TRIALS
    for name, trial in trials.items():
        world.stop()
        if challenge:
            stage.RemovePrim("/World/TestStep")
            height = trial.height_m
            if height:
                box = UsdGeom.Cube.Define(stage, "/World/TestStep")
                box.CreateSizeAttr(1.0)
                box.AddTranslateOp().Set(Gf.Vec3d(STEP_EDGE_M + 0.30, -0.137, height / 2))
                box.AddScaleOp().Set(Gf.Vec3f(0.60, 1.10, height))
                UsdPhysics.CollisionAPI.Apply(box.GetPrim())
                step_material = material("/World/StepMaterial")
                physics = UsdPhysics.MaterialAPI(step_material.GetPrim())
                physics.GetStaticFrictionAttr().Set(1.2)
                physics.GetDynamicFrictionAttr().Set(1.2)
                UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(step_material, materialPurpose="physics")
        articulation.CreateEnabledSelfCollisionsAttr(trial.tpu != "off").Set(trial.tpu != "off")
        if name == "supported_soft_tpu":
            for path in soft_pads:
                pad = stage.GetPrimAtPath(path)
                while pad.IsInstanceProxy():
                    owner = pad.GetParent()
                    while owner.IsInstanceProxy():
                        owner = owner.GetParent()
                    owner.SetInstanceable(False)
                    pad = stage.GetPrimAtPath(path)
                UsdShade.MaterialBindingAPI.Apply(pad).Bind(tpu,materialPurpose="physics")
        world.reset()
        joint_idx = np.asarray([robot.get_dof_index(n) for n in motor_names])
        body_idx = [robot.body_names.index(side+"_wheel") for side in ("left", "right")]
        robot.set_world_poses(np.array([[0,0,SPAWN]], dtype=np.float32),np.array([[1,0,0,0]],dtype=np.float32))
        robot.set_velocities(np.zeros((1,6),dtype=np.float32))
        robot.set_joint_positions(np.zeros((1,len(robot.dof_names)),dtype=np.float32))
        robot.set_joint_velocities(np.zeros((1,len(robot.dof_names)),dtype=np.float32))
        rows = []
        control = trial.controller()
        links = robot._physics_view.get_link_transforms()[0]
        masses = robot._physics_view.get_masses()[0]
        local_com = robot._physics_view.get_coms()[0, :, :3]
        for step in range(trial.steps):
            _, quat = robot.get_world_poses()
            vel = robot.get_velocities()
            q = robot.get_joint_positions()[0,joint_idx]
            dq = robot.get_joint_velocities()[0,joint_idx]
            axle_x = float(links[body_idx, 0].mean())
            effort, support = control(step, q[:4], dq[:4], quat[0], vel[0, 3:], axle_x)
            robot.set_joint_efforts(effort[None,:].astype(np.float32),joint_indices=joint_idx)
            if support:
                base_view.apply_forces_and_torques_at_pos(torques=np.array([[0,support,0]],dtype=np.float32))
            if challenge and trial.push(step):
                base_view.apply_forces_and_torques_at_pos(forces=np.array([[trial.push(step), 0, 0]], dtype=np.float32))
            step_impulse = shin_step_impulse = 0.0
            sample = empty_contacts()
            world.step(render=False)
            pos, quat = robot.get_world_poses()
            q = robot.get_joint_positions()[0,joint_idx]
            dq = robot.get_joint_velocities()[0,joint_idx]
            links = robot._physics_view.get_link_transforms()[0]
            link_vel = robot._physics_view.get_link_velocities()[0]
            if not np.isfinite(links).all() or np.max(np.abs(dq)) > 1e5:
                raise RuntimeError(f"{name}: unstable at step {step}")
            axis = links[:,3:6]
            cross = 2*np.cross(axis,local_com)
            centers = links[:,:3] + local_com + links[:,6:]*cross + np.cross(axis,cross)
            com = np.average(centers,axis=0,weights=masses)
            rows.append(row(step,pos[0],quat[0],links[body_idx,:3],link_vel[body_idx,4],q,dq,effort,support,sample,com))
            if challenge:
                rows[-1].extend([step_impulse, shin_step_impulse])
        fields = FIELDS + (["step_normal_ns", "shin_step_normal_ns"] if challenge else [])
        np.savetxt(out / f"isaac_{name}.csv",rows,delimiter=",",header=",".join(fields),comments="")
        a = np.asarray(rows)
        print(name, "end", a[-1, 1:5], flush=True)
    del sub


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--challenge", action="store_true")
    args = parser.parse_args()
    app = SimulationApp({"headless":True,"disable_viewport_updates":True})
    try:
        run(args.root.resolve(), args.output.resolve(), balance=args.balance, challenge=args.challenge)
    except Exception:
        traceback.print_exc()
        app.close()
        raise SystemExit(1)
    else:
        app.close()
