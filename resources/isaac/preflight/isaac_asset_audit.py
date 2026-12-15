"""Compare the exported USD's body properties and joint frames to MuJoCo."""
import argparse
import json
from pathlib import Path
import traceback

import numpy as np
from isaacsim import SimulationApp


def matrix(quat):
    from pxr import Gf

    q = Gf.Quatd(quat.GetReal(), Gf.Vec3d(quat.GetImaginary()))
    # Gf matrices transform row vectors. NumPy below uses column vectors.
    return np.asarray(Gf.Matrix3d(Gf.Rotation(q))).T


def run(args):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    ref = json.loads(args.reference.read_text())
    stage = Usd.Stage.Open(str(args.asset.resolve()))
    cache = UsdGeom.XformCache()
    bodies = {}
    axes = {}
    closures = {}
    collisions = 0
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collisions += 1
        name = prim.GetName()
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            exported = UsdPhysics.MassAPI(prim)
            mass = exported.GetMassAttr().Get()
            center = np.asarray(exported.GetCenterOfMassAttr().Get())
            diag = np.asarray(exported.GetDiagonalInertiaAttr().Get())
            rotation = matrix(exported.GetPrincipalAxesAttr().Get())
            tensor = rotation @ np.diag(diag) @ rotation.T
            expected = ref["bodies"][name]
            position = np.asarray(cache.GetLocalToWorldTransform(prim).ExtractTranslation())
            bodies[name] = {
                "mass_kg": mass,
                "mass_error_kg": mass - expected["mass_kg"],
                "com_error_m": float(np.linalg.norm(center - expected["com_local_m"])),
                "inertia_relative_error": float(np.linalg.norm(tensor - expected["inertia_local_kgm2"])
                                                / np.linalg.norm(expected["inertia_local_kgm2"])),
                "rest_position_error_m": float(np.linalg.norm(position - expected["world_position_m"])),
            }
        if prim.IsA(UsdPhysics.Joint):
            constraint = UsdPhysics.Joint(prim)
            if prim.IsA(UsdPhysics.SphericalJoint) or "chassis3_closures" in str(prim.GetPath()):
                a, = constraint.GetBody0Rel().GetTargets()
                b, = constraint.GetBody1Rel().GetTargets()
                frame_a = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(a))
                frame_b = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(b))
                anchor_a = frame_a.Transform(Gf.Vec3d(constraint.GetLocalPos0Attr().Get()))
                anchor_b = frame_b.Transform(Gf.Vec3d(constraint.GetLocalPos1Attr().Get()))
                closures[name] = dict(type=prim.GetTypeName(), rest_gap_m=(anchor_a - anchor_b).GetLength(),
                                      outside_articulation=constraint.GetExcludeFromArticulationAttr().Get())
        if name not in ref["joints"]:
            continue
        joint = UsdPhysics.RevoluteJoint(prim) if prim.IsA(UsdPhysics.RevoluteJoint) else UsdPhysics.PrismaticJoint(prim)
        if not joint:
            continue
        body, = joint.GetBody0Rel().GetTargets()
        body_frame = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body))
        axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
        local_axis = matrix(joint.GetLocalRot0Attr().Get()) @ axis
        world_axis = np.asarray(body_frame.TransformDir(Gf.Vec3d(*local_axis)))
        anchor = np.asarray(body_frame.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get())))
        expected = ref["joints"][name]
        cosine = np.dot(world_axis, expected["axis_world"]) / np.linalg.norm(world_axis)
        axes[name] = {
            "axis_cosine": float(cosine),
            "anchor_error_m": float(np.linalg.norm(anchor - expected["anchor_world_m"])),
        }

    result = {
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "colliders": collisions,
        "body_count": len(bodies),
        "total_mass_kg": sum(b["mass_kg"] for b in bodies.values()),
        "missing_bodies": sorted(set(ref["bodies"]) - bodies.keys()),
        "missing_one_dof_axes": sorted(n for n,j in ref["joints"].items() if j["type"] in (2,3) and n not in axes),
        "bodies": bodies,
        "joint_axes": axes,
        "closures": closures,
        "drive_limits_reference_nm": ref["actuator_limits_nm"],
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("AUDIT", result["body_count"], result["total_mass_kg"], len(axes), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("asset", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    app = SimulationApp({"headless": True, "disable_viewport_updates": True})
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        app.close()
        raise SystemExit(1)
    else:
        app.close()
