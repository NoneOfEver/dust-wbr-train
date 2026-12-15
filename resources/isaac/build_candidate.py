"""Restore the model's closed loops in PhysX on top of an open-chain import."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import traceback
from xml.etree import ElementTree

from isaacsim import SimulationApp


def rebuild(stage, model):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

    root = stage.GetDefaultPrim()
    root_path = root.GetPath()
    all_prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    bodies = {p.GetName(): p for p in all_prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in all_prims if p.IsA(UsdPhysics.RevoluteJoint)}
    xforms = UsdGeom.XformCache()
    floating_base = bodies["base"]
    assert floating_base.HasAPI(UsdPhysics.ArticulationRootAPI)
    for prim in all_prims:
        if prim != floating_base and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            prim.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    articulation = PhysxSchema.PhysxArticulationAPI(floating_base)
    articulation.CreateEnabledSelfCollisionsAttr(True).Set(True)
    articulation.CreateSolverPositionIterationCountAttr(32).Set(32)
    articulation.CreateSolverVelocityIterationCountAttr(4).Set(4)

    colliders = [p for p in all_prims if p.HasAPI(UsdPhysics.CollisionAPI)]
    geometry = {
        geom.get("name"): (body.get("name"), geom.get("mesh") or geom.get("name"))
        for body in model.iter("body") for geom in body.findall("geom")
    }

    def collider_path(name):
        body, geom = geometry[name]
        body_path = bodies[body].GetPath()
        path, = [p.GetPath() for p in colliders
                 if p.GetName() == geom and p.GetPath().HasPrefix(body_path)]
        return path

    pairs = [[collider_path(node.get(key)) for key in ("geom1", "geom2")]
             for node in model.findall("./contact/pair")]
    explicit = {path for pair in pairs for path in pair}
    group_root = root_path.AppendChild("chassis3_collision_groups")
    general = UsdPhysics.CollisionGroup.Define(stage, group_root.AppendChild("ExternalContact"))
    stop_groups = [
        UsdPhysics.CollisionGroup.Define(stage, group_root.AppendChild(f"StopPair{i}"))
        for i in range(len(pairs))
    ]
    general.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets([
        prim.GetPath() for prim in colliders if prim.GetPath() not in explicit
    ])
    general.CreateFilteredGroupsRel().SetTargets([general.GetPath(), *(g.GetPath() for g in stop_groups)])
    for group, paths in zip(stop_groups, pairs):
        group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(paths)
        group.CreateFilteredGroupsRel().SetTargets([
            general.GetPath(), *(other.GetPath() for other in stop_groups if other != group)
        ])
    # PhysX filters parent-child contacts within an articulation. Keep each knee
    # as an external closure and connect the shin through its fourth-link hinge.
    for side in ("left", "right"):
        knee = joints[f"{side}_knee"]
        knee.CreateExcludeFromArticulationAttr(True).Set(True)
        knee.CreateCollisionEnabledAttr(True).Set(True)
        thigh = bodies[f"{side}_thigh"]
        shin = bodies[f"{side}_shin"]
        for body, neighbor in ((thigh, shin), (shin, thigh)):
            body_filter = UsdPhysics.FilteredPairsAPI(body)
            if body_filter:
                rel = body_filter.GetFilteredPairsRel()
                rel.RemoveTarget(neighbor.GetPath())

    sites = {
        s.get("name"): (bodies[b.get("name")], Gf.Vec3d(*(float(value) for value in s.get("pos").split())))
        for b in model.iter("body") for s in b.findall("site")
    }
    constraints = {}
    for node in model.findall("./equality/connect"):
        a, local_a = sites[node.get("site1")]
        b, local_b = sites[node.get("site2")]
        transform_a = xforms.GetLocalToWorldTransform(a)
        transform_b = xforms.GetLocalToWorldTransform(b)
        point_a = transform_a.Transform(local_a)
        point_b = transform_b.Transform(local_b)
        error = (point_a - point_b).GetLength()
        assert error < 1e-5, (node.get("name"), error, point_a, point_b)
        name = node.get("name").removesuffix("_minus").removesuffix("_plus").removesuffix("_center")
        constraints.setdefault(name, []).append((a, b, transform_a, transform_b, point_a))
    for name, anchors in constraints.items():
        a, b, transform_a, transform_b, origin = anchors[0]
        path = root_path.AppendChild("chassis3_closures").AppendChild(name)
        if len(anchors) == 2:
            axis = (anchors[1][4] - origin).GetNormalized()
            world_quat = Gf.Rotation(Gf.Vec3d(1, 0, 0), axis).GetQuat()
            joint = UsdPhysics.RevoluteJoint.Define(stage, path)
            joint.CreateAxisAttr("X")
            joint.CreateLocalRot0Attr(Gf.Quatf(transform_a.ExtractRotationQuat().GetInverse() * world_quat))
            joint.CreateLocalRot1Attr(Gf.Quatf(transform_b.ExtractRotationQuat().GetInverse() * world_quat))
        else:
            assert len(anchors) == 1
            joint = UsdPhysics.SphericalJoint.Define(stage, path)
        joint.CreateBody0Rel().SetTargets([a.GetPath()])
        joint.CreateBody1Rel().SetTargets([b.GetPath()])
        joint.CreateLocalPos0Attr(Gf.Vec3f(transform_a.GetInverse().Transform(origin)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(transform_b.GetInverse().Transform(origin)))
        joint.CreateExcludeFromArticulationAttr("fourth_shin" not in name)
        print("CLOSURE", path, type(joint).__name__, flush=True)

    for node in model.findall("./equality/joint"):
        assert [float(v) for v in node.get("polycoef").split()] == [0, 1, 0, 0, 0]
        follower = joints[node.get("joint1")]
        driver = joints[node.get("joint2")]
        for joint in (follower, driver):
            # PhysX mimic joints require a limited revolute DOF.
            joint.CreateLowerLimitAttr(-36000).Set(-36000)
            joint.CreateUpperLimitAttr(36000).Set(36000)
        follower_axis = "rot" + follower.GetAxisAttr().Get()
        driver_axis = "rot" + driver.GetAxisAttr().Get()
        mimic = PhysxSchema.PhysxMimicJointAPI.Apply(follower.GetPrim(), follower_axis)
        mimic.CreateReferenceJointRel().SetTargets([driver.GetPath()])
        mimic.CreateReferenceJointAxisAttr(driver_axis)
        mimic.CreateGearingAttr(-1.0)
        mimic.CreateOffsetAttr(0.0)
        print("TRANSMISSION", node.get("name"), follower_axis, driver_axis, flush=True)


def import_open_chain(mjcf, directory):
    import omni.kit.commands
    from isaacsim.core.utils.extensions import enable_extension
    from pxr import Usd

    enable_extension("isaacsim.asset.importer.mjcf")
    tree = ElementTree.parse(mjcf)
    compiler = tree.find("compiler")
    shutil.copytree(mjcf.parent / compiler.get("meshdir"), directory / "meshes")
    compiler.set("meshdir", "meshes")
    tree.getroot().remove(tree.find("equality"))
    staged_xml = directory / "chassis3_open.xml"
    tree.write(staged_xml, encoding="utf-8", xml_declaration=True)

    ok, cfg = omni.kit.commands.execute("MJCFCreateImportConfig")
    if not ok:
        raise RuntimeError("Could not create the Isaac Sim MJCF import configuration")
    cfg.set_fix_base(False)
    cfg.set_import_sites(True)
    cfg.set_import_inertia_tensor(True)
    cfg.set_self_collision(True)
    cfg.set_make_default_prim(True)
    cfg.set_create_physics_scene(False)
    usd_path = directory / "chassis3_open.usd"
    ok, _ = omni.kit.commands.execute(
        "MJCFCreateAsset", mjcf_path=str(staged_xml), dest_path=str(usd_path),
        import_config=cfg, prim_path="/chassis3",
    )
    if not ok:
        raise RuntimeError("Isaac Sim could not import the open-chain model")
    return Usd.Stage.Open(str(usd_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--mjcf", type=Path, default=Path(__file__).resolve().parents[1] / "chassis3_robot.xml")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="chassis3_import_") as tmp:
        stage = import_open_chain(args.mjcf.resolve(), Path(tmp))
        rebuild(stage, ElementTree.parse(args.mjcf))
        if not stage.Export(str(args.output.resolve())):
            raise RuntimeError(f"Could not export {args.output}")
    print("EXPORTED", args.output, flush=True)


if __name__ == "__main__":
    app = SimulationApp({"headless": True, "disable_viewport_updates": True})
    try:
        main()
    except Exception:
        traceback.print_exc()
        app.close()
        raise SystemExit(1)
    else:
        app.close()
