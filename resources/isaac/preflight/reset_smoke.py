"""Exercise batched state resets on the closed-chain Chassis3 USD."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from isaacsim import SimulationApp


def run(args):
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
    from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Sdf, UsdGeom, UsdPhysics

    world = World(physics_dt=.001, rendering_dt=.001, stage_units_in_meters=1,
                  sim_params={"use_fabric": True, "worker_thread_count": 4})
    if args.gpu:
        world.get_physics_context().enable_gpu_dynamics(True)
        world.get_physics_context().set_broadphase_type("GPU")
        world.get_physics_context().set_gpu_found_lost_aggregate_pairs_capacity(262144)
    if world.get_physics_context().is_gpu_dynamics_enabled() != args.gpu:
        raise RuntimeError("The PhysX device mode did not match the requested mode")
    stage = get_current_stage()
    if args.pulse_reference:
        reference = json.loads(args.pulse_reference.read_text())
        world.get_physics_context().set_gravity(0.)
    else:
        PhysicsSchemaTools.addGroundPlane(stage, "/World/Ground", "Z", 120., Gf.Vec3f(0), Gf.Vec3f(.5))
    pattern = None
    width = math.ceil(math.sqrt(args.envs))
    for i in range(args.envs):
        env = f"/World/envs/env_{i}"
        frame = UsdGeom.Xform.Define(stage, env)
        UsdGeom.XformCommonAPI(frame).SetTranslate(Gf.Vec3d(3 * (i % width), 3 * (i // width), 0))
        robot = add_reference_to_stage(str(args.asset.resolve()), env + "/Robot")
        if i == 0:
            from pxr import Usd
            root = next(p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
            pattern = str(root.GetPath()).replace("env_0", "env_.*")
    if args.controller_repo:
        from pxr import Usd, UsdShade

        tire = UsdShade.Material.Define(stage, "/World/MainTireMaterial")
        material = UsdPhysics.MaterialAPI.Apply(tire.GetPrim())
        material.CreateStaticFrictionAttr(1.2)
        material.CreateDynamicFrictionAttr(1.2)
        PhysxSchema.PhysxMaterialAPI.Apply(tire.GetPrim()).CreateFrictionCombineModeAttr("max")
        tires = [p.GetPath() for p in stage.Traverse(Usd.TraverseInstanceProxies())
                 if p.GetName().endswith("_wheel_tire_collision") and p.HasAPI(UsdPhysics.CollisionAPI)]
        if len(tires) != 2 * args.envs:
            raise RuntimeError("Expected two tire colliders per environment")
        for path in tires:
            prim = stage.GetPrimAtPath(path)
            while prim.IsInstanceProxy():
                owner = prim.GetParent()
                while owner.IsInstanceProxy():
                    owner = owner.GetParent()
                owner.SetInstanceable(False)
                prim = stage.GetPrimAtPath(path)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(tire, materialPurpose="physics")
        for prim in stage.Traverse():
            if prim.GetName().endswith(("_rear_drive", "_front_drive")):
                drive = UsdPhysics.DriveAPI.Get(prim, "angular")
                if drive:
                    drive.GetDampingAttr().Set(0.)
    if args.pulse_reference:
        from pxr import Usd
        collision_paths = [prim.GetPath() for prim in stage.Traverse(Usd.TraverseInstanceProxies())
                           if prim.HasAPI(UsdPhysics.CollisionAPI)]
        for path in collision_paths:
            prim = stage.GetPrimAtPath(path)
            while prim.IsInstanceProxy():
                owner = prim.GetParent()
                while owner.IsInstanceProxy():
                    owner = owner.GetParent()
                owner.SetInstanceable(False)
                prim = stage.GetPrimAtPath(path)
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
        for prim in stage.Traverse():
            if args.fit_leg_armature and prim.GetName().endswith(("_rear_drive", "_front_drive")):
                added_inertia = .033 if prim.GetName().endswith("_rear_drive") else .047
                PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr(added_inertia)
            for api in prim.GetAppliedSchemas():
                if args.mimic_frequency is not None and api.startswith("PhysxMimicJointAPI:"):
                    namespace = "physxMimicJoint:" + api.split(":")[1]
                    prim.CreateAttribute(namespace + ":naturalFrequency", Sdf.ValueTypeNames.Float).Set(args.mimic_frequency)
                    prim.CreateAttribute(namespace + ":dampingRatio", Sdf.ValueTypeNames.Float).Set(1.)
                if api.startswith("PhysicsDriveAPI:"):
                    drive = UsdPhysics.DriveAPI(prim, api.split(":")[1])
                    drive.GetDampingAttr().Set(0.)
                    drive.GetStiffnessAttr().Set(0.)
    view = world.scene.add(Articulation(pattern, name="chassis3"))
    print("SCENE_READY", args.envs, flush=True)
    world.reset()
    print("WORLD_READY", flush=True)
    positions, orientations = (np.asarray(x).copy() for x in view.get_world_poses())
    joint_positions = np.asarray(view.get_joint_positions()).copy()
    if args.controller_repo:
        from gpu_closed_loop import run as run_closed_loop

        report = run_closed_loop(view, world, args, positions)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    if args.pulse_reference:
        positions[:] = reference["root_pose"][:3]
        orientations[:] = reference["root_pose"][3:]
        joint_positions.fill(0.)
        indices = np.array([view.get_dof_index(n) for n in reference["drives"]])
        pairs = [(view.get_dof_index(f"{side}_{pivot}"), view.get_dof_index(f"{side}_{drive}"))
                 for side in ("left", "right")
                 for pivot, drive in (("thigh_pivot", "front_drive"), ("first_pivot", "rear_drive"))]
        results = {}
        for i, name in enumerate(reference["drives"]):
            responses = []
            for sign in (-1, 1):
                view.set_world_poses(positions, orientations)
                view.set_velocities(np.zeros((1, 6), dtype=np.float32))
                view.set_joint_positions(joint_positions)
                view.set_joint_velocities(np.zeros_like(joint_positions))
                command = np.zeros((1, len(indices)), dtype=np.float32)
                command[0, i] = sign * .5
                mimic_error = 0.
                for _ in range(8):
                    view.set_joint_efforts(command, joint_indices=indices)
                    world.step(render=False)
                    q = view.get_joint_positions()[0]
                    mimic_error = max(mimic_error, *(abs(float(q[a] - q[b])) for a, b in pairs))
                responses.append({"dq_rad_s": float(view.get_joint_velocities()[0, indices[i]]),
                                  "max_mimic_error_rad": mimic_error})
            results[name] = responses
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        return
    invalid = 0
    max_reset_error = 0.
    start = perf_counter()
    for _ in range(20):
        view.set_world_poses(positions, orientations)
        view.set_velocities(np.zeros((args.envs, 6), dtype=np.float32))
        view.set_joint_positions(joint_positions)
        view.set_joint_velocities(np.zeros_like(joint_positions))
        observed, _ = view.get_world_poses()
        max_reset_error = max(max_reset_error, float(np.max(np.abs(observed - positions))))
        for _ in range(8):
            world.step(render=False)
        observed, rotations = view.get_world_poses()
        valid = np.isfinite(observed).all(axis=1) & np.isfinite(rotations).all(axis=1)
        valid &= np.isfinite(view.get_joint_positions()).all(axis=1)
        valid &= np.linalg.norm(observed - positions, axis=1) < .05
        invalid += int(np.count_nonzero(~valid))
    elapsed = perf_counter() - start
    hwm = next(row for row in Path("/proc/self/status").read_text().splitlines()
               if row.startswith("VmHWM:"))
    report = dict(envs=args.envs, gpu=args.gpu, resets=20 * args.envs, invalid_resets=invalid,
                  physics_steps_per_env=160, env_steps_per_s=160 * args.envs / elapsed,
                  peak_rss_mib=int(hwm.split()[1]) / 1024, max_reset_error_m=max_reset_error)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("envs", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--fit-leg-armature", action="store_true", help="pulse trial with leg drive inertia estimated from the baseline")
    parser.add_argument("--mimic-frequency", type=float, help="optional compliant mimic trial in rad/s")
    parser.add_argument("--pulse-reference", type=Path, help="run isolated zero-gravity actuator pulses instead of resets")
    parser.add_argument("--asset", type=Path,
                        default=Path(__file__).resolve().parents[1] / "dust_sim" / "dust_controlled.usd")
    parser.add_argument("--controller-repo", type=Path)
    parser.add_argument("--closed-loop-steps", type=int, default=4000)
    args = parser.parse_args()
    if args.controller_repo and (args.pulse_reference or args.closed_loop_steps <= 3000):
        parser.error("closed-loop mode requires more than 3000 steps and no pulse reference")
    if args.pulse_reference and args.envs != 1:
        parser.error("pulse test requires a single environment")
    app = SimulationApp({"headless": True, "disable_viewport_updates": True})
    try:
        run(args)
    finally:
        app.close()
