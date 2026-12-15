"""Capture the actual dust-wbr-sim control stream or replay it in PhysX."""
import argparse
import os
import json
from pathlib import Path
import sys
import subprocess
from time import perf_counter

import numpy as np


def capture(repo, steps, output):
    sys.path.insert(0, str(repo))
    import mujoco
    import adapter
    import chassis3

    sim = adapter.load_simulation("chassis3", arena="flat")
    sim.release_fixture()
    sim.ground_settle_ticks = 30
    sim.allow_output = True
    d = sim.data
    initial = d.qpos[:7].tolist()
    rows = []
    for tick in range(steps):
        sim.forward = 0.25 if tick >= 3000 else 0.0
        state = sim.step()
        rows.append({
            "effort": d.ctrl[sim.actuators].tolist(),
            "root": d.qpos[:7].tolist(),
            "joints": d.qpos[sim.qadr].tolist(),
            "state": state["state"],
        })
    output.write_text(json.dumps({
        "dt": sim.model.opt.timestep, "mujoco": mujoco.__version__, "initial": initial, "joints": chassis3.JOINTS,
        "springs": sim.spring_force_n.tolist(), "rows": rows,
    }, allow_nan=False))


def replay(asset, capture_file, output, *, matched_contacts=False, damping_only=False,
           steps=None, worker=None, driver=None, physics_workers=None, profile=False,
           fabric=False, climb_test=False, step_depth=0.60, climb_stop_at=None,
           flight_contact_feedback=False, matched_step_material=False, jump_at=None,
           force_climb_at=None, mimic_frequency=None, gpu_physics=False,
           fit_leg_armature=False, tire_compliance=None, disable_tpu_stops=False, approach_checkpoint=None, tpu_filter_tick=None):
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Sdf, Usd, UsdPhysics, UsdShade

    trace = json.loads(capture_file.read_text())
    dt = trace["dt"]
    contact_probe = trace.get("contact_probe")
    step_scene = climb_test or driver or contact_probe == "edge"
    contact_logging = step_scene or jump_at is not None or contact_probe is not None
    import carb
    sim_params = {"use_fabric": True} if fabric else {}
    if physics_workers is not None:
        sim_params["worker_thread_count"] = physics_workers
    world = World(physics_dt=dt, rendering_dt=dt, stage_units_in_meters=1, sim_params=sim_params)
    if gpu_physics:
        context = world.get_physics_context()
        context.enable_gpu_dynamics(True)
        context.set_broadphase_type("GPU")
        if not context.is_gpu_dynamics_enabled():
            raise RuntimeError("GPU PhysX was requested but could not be enabled")

    print("PHYSICS_WORKERS", carb.settings.get_settings().get("/persistent/physics/numThreads"), flush=True)
    add_reference_to_stage(str(asset.resolve()), "/World/Robot")
    stage = omni.usd.get_context().get_stage()
    PhysicsSchemaTools.addGroundPlane(stage, "/World/Ground", "Z", 30., Gf.Vec3f(0), Gf.Vec3f(.5))
    ground = UsdShade.Material.Define(stage, "/World/GroundMaterial")
    mat = UsdPhysics.MaterialAPI.Apply(ground.GetPrim())
    mat.CreateStaticFrictionAttr(1.2)
    mat.CreateDynamicFrictionAttr(1.2)
    mat.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World/Ground/collisionPlane")).Bind(
        ground, materialPurpose="physics")
    if matched_contacts:
        mat.GetStaticFrictionAttr().Set(1.0)
        mat.GetDynamicFrictionAttr().Set(1.0)
        tire = UsdShade.Material.Define(stage, "/World/MainTireMaterial")
        tire_physics = UsdPhysics.MaterialAPI.Apply(tire.GetPrim())
        tire_physics.CreateStaticFrictionAttr(1.2)
        tire_physics.CreateDynamicFrictionAttr(1.2)
        tire_physx = PhysxSchema.PhysxMaterialAPI.Apply(tire.GetPrim())
        tire_physx.CreateFrictionCombineModeAttr("max")
        if tire_compliance:
            stiffness, damping = tire_compliance
            tire_physx.CreateCompliantContactStiffnessAttr(stiffness)
            tire_physx.CreateCompliantContactDampingAttr(damping)
        paths = [p.GetPath() for p in stage.Traverse(Usd.TraverseInstanceProxies())
                 if p.GetName().endswith("_wheel_tire_collision") and p.HasAPI(UsdPhysics.CollisionAPI)]
        assert len(paths) == 2, paths
        for path in paths:
            p = stage.GetPrimAtPath(path)
            while p.IsInstanceProxy():
                owner = p.GetParent()
                while owner.IsInstanceProxy():
                    owner = owner.GetParent()
                owner.SetInstanceable(False)
                p = stage.GetPrimAtPath(path)
            UsdShade.MaterialBindingAPI.Apply(p).Bind(tire, materialPurpose="physics")
    for p in stage.Traverse():
        if p.GetName() in trace["joints"][2:] and p.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Get(p, "angular")
            if drive:
                print("DRIVE_DAMPING", p.GetName(), drive.GetDampingAttr().Get(), flush=True)
                if matched_contacts or damping_only:
                    drive.GetDampingAttr().Set(0.0)
    if fit_leg_armature:
        for prim in stage.Traverse():
            if prim.GetName() in trace["joints"][2:]:
                added_inertia = .033 if prim.GetName().endswith("_rear_drive") else .047
                PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr(added_inertia)
    if mimic_frequency is not None:
        for prim in stage.Traverse():
            for schema in prim.GetAppliedSchemas():
                if schema.startswith("PhysxMimicJointAPI:"):
                    namespace = "physxMimicJoint:" + schema.split(":")[1]
                    prim.CreateAttribute(namespace + ":naturalFrequency", Sdf.ValueTypeNames.Float).Set(mimic_frequency)
                    prim.CreateAttribute(namespace + ":dampingRatio", Sdf.ValueTypeNames.Float).Set(1.)
    root, = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    robot = world.scene.add(Articulation(str(root.GetPath()), name="chassis3"))
    if driver:
        driver.setup_scene(stage, step_depth)
    if climb_test or contact_probe == "edge":
        from dust_interactive import add_step
        add_step(stage, step_depth)
    if matched_step_material and step_scene:
        def contact_material(name, coefficient, mode):
            material = UsdShade.Material.Define(stage, "/World/" + name)
            props = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            props.CreateStaticFrictionAttr(coefficient)
            props.CreateDynamicFrictionAttr(coefficient)
            PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr(mode)
            return material

        # A stair face selects low friction for chassis contact; roller and tire
        # materials override it through PhysX's higher-priority max mode.
        step_material = contact_material("StepContact", .15, "min")
        roller_material = contact_material("PassiveRollerContact", .30, "max")
        UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World/Step20cm")).Bind(
            step_material, materialPurpose="physics")
        roller_paths = []
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            segments = str(prim.GetPath()).split("/")
            if any(name.startswith("guide_") or name.endswith(("_bumper1", "_bumper2")) for name in segments):
                roller_paths.append(prim.GetPath())
        assert len(roller_paths) == 32, roller_paths
        for path in roller_paths:
            prim = stage.GetPrimAtPath(path)
            while prim.IsInstanceProxy():
                owner = prim.GetParent()
                while owner.IsInstanceProxy():
                    owner = owner.GetParent()
                owner.SetInstanceable(False)
                prim = stage.GetPrimAtPath(path)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(roller_material, materialPurpose="physics")
        print("STEP_CONTACTS", len(roller_paths), flush=True)
    if contact_logging:
        from omni.physx import get_physx_simulation_interface

        wheel_loads = np.zeros((2, 2))
        stop_impulse = np.zeros(2)
        stop_pairs = {}
        if not driver:
            for prim in stage.Traverse():
                if prim.IsA(UsdPhysics.CollisionGroup) and prim.GetName() in ("StopPair0", "StopPair1"):
                    members = UsdPhysics.CollisionGroup(prim).GetCollidersCollectionAPI().GetIncludesRel().GetTargets()
                    stop_pairs[frozenset(map(str, members))] = int(prim.GetName()[-1])
        contact_paths = {}
        first_contact_pairs = set()
        first_contacts = []
        def path_for(key):
            if key not in contact_paths:
                contact_paths[key] = str(PhysicsSchemaTools.intToSdfPath(key))
            return contact_paths[key]

        stop_filters = []
        if disable_tpu_stops:
            if len(stop_pairs) != 2 or any(len(pair) != 2 for pair in stop_pairs):
                raise RuntimeError("Expected two TPU stop collider pairs")
            for pair in stop_pairs:
                source, target = sorted(pair)
                prim = stage.GetPrimAtPath(source)
                if prim.IsInstanceProxy():
                    source, target = target, source
                    prim = stage.GetPrimAtPath(source)
                while prim.IsInstanceProxy():
                    owner = prim.GetParent()
                    while owner.IsInstanceProxy():
                        owner = owner.GetParent()
                    owner.SetInstanceable(False)
                    prim = stage.GetPrimAtPath(source)
                rel = UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
                stop_filters.append((rel, target))

        def normal_impulse(point):
            return abs(sum(x * y for x, y in zip(point.impulse, point.normal)))

        def contact_report(headers, points):
            for header in headers:
                a, b = path_for(header.collider0), path_for(header.collider1)
                if stop_pairs:
                    stop_side = stop_pairs.get(frozenset((a, b)))
                    if stop_side is not None:
                        start = header.contact_data_offset
                        stop_impulse[stop_side] += sum(normal_impulse(points[i])
                                                      for i in range(start, start + header.num_contact_data))
                for surface, prefix in enumerate(("/World/Ground/", "/World/Step20cm")):
                    other = b if a.startswith(prefix) else a if b.startswith(prefix) else ""
                    if not other:
                        continue
                    if not driver:
                        actor = header.actor1 if a.startswith(prefix) else header.actor0
                        actor_path = path_for(actor)
                        pair = prefix, actor_path
                        if pair not in first_contact_pairs and header.num_contact_data:
                            start = header.contact_data_offset
                            contacts = (points[i] for i in range(start, start + header.num_contact_data))
                            point = max(contacts, key=normal_impulse)
                            impulse = normal_impulse(point)
                            if impulse > 1e-8:
                                first_contacts.append(dict(surface=prefix, body=actor_path.rsplit("/", 1)[-1],
                                                           point_m=list(point.position), normal=list(point.normal),
                                                           normal_impulse_ns=impulse))
                                first_contact_pairs.add(pair)
                    if not other.endswith("_wheel_tire_collision"):
                        continue
                    side = int(other.endswith("right_wheel_tire_collision"))
                    start = header.contact_data_offset
                    end = start + header.num_contact_data
                    wheel_loads[surface, side] += sum(abs(points[i].impulse[2]) for i in range(start, end)) / dt

        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and (not driver or prim.GetName() in ("left_wheel", "right_wheel")):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(contact_report)
    world.reset()
    if contact_logging:
        wheel_ids = [robot.body_names.index(f"{side}_wheel") for side in ("left", "right")]
    joint_names = trace["joints"] + ["left_spring_slide", "right_spring_slide"]
    ids = np.array([robot.get_dof_index(name) for name in joint_names])
    initial = trace["initial"]
    def reset_pose():
        robot.set_world_poses(np.array([initial[:3]], np.float32), np.array([initial[3:]], np.float32))
        robot.set_velocities(np.asarray([trace.get("root_velocity", [0.] * 6)], np.float32))
        q0 = np.zeros((1, len(robot.dof_names)), np.float32)
        robot.set_joint_positions(q0)
        robot.set_joint_velocities(q0)
        if "initial_drive_velocity" in trace:
            robot.set_joint_velocities(np.asarray([trace["initial_drive_velocity"]], np.float32),
                                       joint_indices=ids[:6])
    reset_pose()
    rows = []
    previous_effort = [0.0] * 6
    if worker:
        from dust_isaac_feedback import Feedback
        body = robot.body_names.index("base")
        local_com = robot._physics_view.get_coms()[0, body, :3].copy()
        feedback = Feedback(dt, local_com)
    if driver:
        from itertools import repeat
        samples = repeat(None)
        driver.record("session", dt_s=dt, step_depth_m=step_depth, step_height_m=0.20,
                      fabric=fabric, physics_workers=physics_workers)
        print("DRIVER_READY", flush=True)
    else:
        samples = (None for _ in range(steps or 8000)) if climb_test or jump_at is not None else trace["rows"][:steps]
    tick = 0
    active_t = 0.0
    physics_t = ipc_t = render_t = 0.0
    for sample in samples:
        if driver:
            if not driver.app.is_running():
                break
            # The Kit toolbar can stop the timeline and invalidate tensor views.
            if world.is_playing() and not robot.is_physics_handle_valid():
                driver.enabled = False
                driver.paused = True
                driver.reset_requested = True
            if driver.reset_requested:
                world.reset()
                reset_pose()
                worker.stdin.write('{"reset": true}\n')
                worker.stdin.flush()
                worker.stdout.readline()
                previous_effort = [0.0] * 6
                feedback.previous_velocity[:] = 0.0
                wheel_loads.fill(0.)
                driver.reset_requested = False
                driver.reset_log_episode()
                driver.show_state(0)
            if driver.paused or not world.is_playing():
                world.render()
                continue
        if disable_tpu_stops and tick == (jump_at if tpu_filter_tick is None else tpu_filter_tick):
            for relationship, target in stop_filters:
                relationship.AddTarget(target)
        checkpoint = None
        if tick == approach_checkpoint:
            root_position, root_orientation = robot.get_world_poses()
            checkpoint = dict(
                root=np.r_[root_position[0], root_orientation[0]].tolist(),
                root_velocity=robot.get_velocities()[0].tolist(),
                joint_names=robot.dof_names,
                joint_position=robot.get_joint_positions()[0].tolist(),
                joint_velocity=robot.get_joint_velocities()[0].tolist(),
                previous_effort=previous_effort,
            )
        tick_start = perf_counter()
        if worker:
            position = robot.get_joint_positions()[0, ids[:6]].tolist()
            velocity = robot.get_joint_velocities()[0, ids[:6]].tolist()
            orientation = robot.get_world_poses()[1][0]
            world_velocity = robot._physics_view.get_link_velocities()[0, body]
            imu = feedback.imu(orientation, world_velocity)
            packet = [position, velocity, previous_effort, imu]
            if driver:
                packet = driver.packet(packet)
            elif climb_test or jump_at is not None:
                packet = dict(feedback=packet, enabled=True, forward=float(climb_test and tick >= 2200 and (climb_stop_at is None or tick * dt < climb_stop_at)),
                              steer=0., spin=0., leg=1. if climb_test and tick == 1500 else None,
                              jump=tick == jump_at,
                              force_climb=None if force_climb_at is None else tick == force_climb_at)
            if flight_contact_feedback and climb_test:
                packet["flight_wheel_support"] = wheel_loads.sum(axis=0).tolist()
            stamp = perf_counter()
            worker.stdin.write(json.dumps(packet) + "\n")
            worker.stdin.flush()
            response = worker.stdout.readline()
            ipc_t += perf_counter() - stamp
            if not response:
                raise RuntimeError("Controller worker exited without a response")
            sample = json.loads(response)
            previous_effort = sample["effort"]
        cmd = np.array(sample["effort"] + trace["springs"], np.float32)
        if matched_contacts or damping_only:
            cmd[2:6] -= 0.2 * robot.get_joint_velocities()[0, ids[2:6]]
        robot.set_joint_efforts(cmd[None], joint_indices=ids)
        stamp = perf_counter()
        if contact_logging:
            wheel_loads.fill(0.)
            first_contacts.clear()
            stop_impulse.fill(0.)
        world.step(render=False)
        physics_t += perf_counter() - stamp
        pos, quat = robot.get_world_poses()
        angles = robot.get_joint_positions()[0, ids[:6]]
        if not np.isfinite(angles).all() or not np.isfinite(pos).all():
            raise RuntimeError(f"Invalid PhysX state at tick {len(rows)}")
        row = {"root": np.r_[pos[0], quat[0]].tolist(), "joints": angles.tolist()}
        if checkpoint is not None:
            row["approach_checkpoint"] = checkpoint
        if worker:
            row.update(sample, imu=imu)
        if contact_logging:
            transforms = robot._physics_view.get_link_transforms()[0]
            row.update(wheel_xyz_m=transforms[wheel_ids, :3].tolist(), wheel_vertical_force_n=wheel_loads.tolist())
            if not driver:
                row["first_contacts"] = first_contacts.copy()
                row["tpu_stop_impulse_ns"] = stop_impulse.tolist()
        tick += 1
        if driver:
            driver.episode_tick += 1
            driver.record("step", input={name: value for name, value in packet.items() if name != "feedback"},
                          **row)
            driver.show_state(sample["state"])
            if tick % 16 == 0:
                stamp = perf_counter()
                world.render()
                render_t += perf_counter() - stamp
        active_t += perf_counter() - tick_start
        if driver and profile and tick % 1000 == 0:
            print("PROFILE", tick, "wall", active_t,
                  "physics", physics_t, "ipc", ipc_t, "render", render_t, flush=True)
        elif not driver:
            rows.append(row)
    if profile:
        print("PROFILE", tick, "wall", active_t,
              "physics", physics_t, "ipc", ipc_t, "render", render_t, flush=True)
    if driver:
        return
    output.write_text(json.dumps({"dt": dt, "rows": rows}, allow_nan=False))
    print("REPLAY", len(rows), rows[-1]["root"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("capture")
    a.add_argument("repo", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--steps", type=int, default=4000)
    b = sub.add_parser("replay")
    b.add_argument("asset", type=Path)
    b.add_argument("capture", type=Path)
    b.add_argument("output", type=Path)
    b.add_argument("--matched-contacts", action="store_true")
    b.add_argument("--steps", type=int)
    b.add_argument("--damping-only", action="store_true")
    b.add_argument("--controller-repo", type=Path)
    b.add_argument("--interactive", action="store_true")
    b.add_argument("--physics-workers", type=int)
    b.add_argument("--profile", action="store_true")
    b.add_argument("--fabric", action="store_true")
    b.add_argument("--gpu-physics", action="store_true")
    b.add_argument("--approach-checkpoint", type=int, help="record complete exposed articulation state before this tick")
    b.add_argument("--climb-test", action="store_true")
    b.add_argument("--tire-compliance", nargs=2, type=float, metavar=("STIFFNESS_N_M", "DAMPING_NS_M"))
    b.add_argument("--fit-leg-armature", action="store_true", help="try the leg drive inertia fit from the isolated pulse")
    b.add_argument("--mimic-frequency", type=float, help="optional compliant mimic trial in rad/s")
    b.add_argument("--tpu-filter-tick", type=int, help="apply the TPU filter on this physics tick")
    b.add_argument("--disable-tpu-stops", action="store_true", help="filter the two TPU stop pairs for the flat jump experiment")
    b.add_argument("--jump-at", type=int, help="scripted jump tick, on flat ground unless --climb-test is set")
    b.add_argument("--force-climb-at", type=int, help="inject a climb request on this scripted stair tick")
    b.add_argument("--step-depth", type=float, help="upper platform length in meters")
    b.add_argument("--climb-stop-at", type=float)
    b.add_argument("--flight-contact-feedback", action="store_true")
    b.add_argument("--matched-step-material", action="store_true")
    b.add_argument("--controller-python", default="/usr/bin/python3")
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args.repo.resolve(), args.steps, args.output)
    else:
        from isaacsim import SimulationApp

        if args.disable_tpu_stops and (args.jump_at is None or args.climb_test or args.interactive):
            parser.error("--disable-tpu-stops requires the scripted flat jump")
        if args.force_climb_at is not None and not args.climb_test:
            parser.error("--force-climb-at requires --climb-test")
        if (args.interactive or args.climb_test or args.jump_at is not None) and not args.controller_repo:
            parser.error("interactive and scripted live tests require --controller-repo")
        if args.tire_compliance and (not args.matched_contacts or min(args.tire_compliance) <= 0):
            parser.error("--tire-compliance requires --matched-contacts and positive coefficients")
        if args.matched_step_material and not args.matched_contacts:
            parser.error("--matched-step-material requires --matched-contacts")
        app = SimulationApp({"headless": not args.interactive, "disable_viewport_updates": not args.interactive})
        driver = None
        if args.interactive:
            from dust_interactive import InteractiveDriver
            driver = InteractiveDriver(app, args.output)
        try:
            step_depth = args.step_depth
            if step_depth is None:
                step_depth = 2.0 if args.interactive else 0.60
            options = dict(
                matched_contacts=args.matched_contacts, damping_only=args.damping_only,
                steps=args.steps, driver=driver, physics_workers=args.physics_workers,
                profile=args.profile, fabric=args.fabric, climb_test=args.climb_test,
                step_depth=step_depth, climb_stop_at=args.climb_stop_at,
                flight_contact_feedback=args.flight_contact_feedback,
                matched_step_material=args.matched_step_material, jump_at=args.jump_at,
                force_climb_at=args.force_climb_at, mimic_frequency=args.mimic_frequency,
                gpu_physics=args.gpu_physics, fit_leg_armature=args.fit_leg_armature,
                tire_compliance=args.tire_compliance, disable_tpu_stops=args.disable_tpu_stops,
                approach_checkpoint=args.approach_checkpoint, tpu_filter_tick=args.tpu_filter_tick,
            )
            if args.controller_repo:
                script = Path(__file__).with_name("dust_tick_worker.py")
                env = os.environ.copy()
                env["PYTHONPATH"] = env.get("DUST_TICK_PYTHONPATH", "")
                env.pop("PYTHONHOME", None)
                env.pop("LD_LIBRARY_PATH", None)
                with subprocess.Popen([args.controller_python, str(script), str(args.controller_repo.resolve())],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as worker:
                    try:
                        replay(args.asset, args.capture, args.output, worker=worker, **options)
                    finally:
                        worker.stdin.close()
            else:
                replay(args.asset, args.capture, args.output, **options)
        except Exception:
            import traceback
            traceback.print_exc()
            app.close()
            raise SystemExit(1)
        else:
            app.close()
