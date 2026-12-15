"""Inspect authored collision bounds and runtime articulation separation."""
import argparse
import json
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num-envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=8)
parser.add_argument("--physics-dt-ms", type=int, choices=(1, 2), default=2)
parser.add_argument("--mode", choices=("baseline", "env-id", "spatial"), required=True)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
import torch
from isaaclab import sim as sim_utils
from infantry_training.rsl_rl.flat import InfantryFlatCfg, InfantryFlatEnv

class Probe(InfantryFlatEnv):
    def _setup_scene(self):
        if args.mode != "env-id":
            super()._setup_scene()
            return
        self.robot = self.cfg.robot.class_type(self.cfg.robot)
        ground = sim_utils.GroundPlaneCfg(size=(200., 200.), physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0))
        ground.func("/World/Ground", ground)
        self.scene.clone_environments(copy_from_source=True)
        self._set_tire_material()
        self.scene.articulations["robot"] = self.robot

def authored(env):
    stage = env.scene.stage
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                       UsdGeom.Tokens.proxy], useExtentsHint=True)
    xform = UsdGeom.XformCache()
    root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    boxes = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not bound.IsEmpty():
                boxes.append([list(bound.GetMin()), list(bound.GetMax())])
    bounds = np.array(boxes)
    translations = np.array([list(xform.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation())
                             for path in env.scene.env_prim_paths])
    scene_api = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(env.scene.physics_scene_path))
    groups = [p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.CollisionGroup)]
    return dict(colliders=len(boxes), aabb_min=bounds[:, 0].min(axis=0).tolist(),
                aabb_max=bounds[:, 1].max(axis=0).tolist(), largest_shape_axis=float((bounds[:, 1]-bounds[:, 0]).max()),
                unique_env_translations=len(np.unique(translations, axis=0)),
                invert_group_filter=scene_api.GetInvertCollisionGroupFilterAttr().Get(),
                asset_groups={p.GetName(): len(UsdPhysics.CollisionGroup(p).GetFilteredGroupsRel().GetTargets())
                              for p in groups})

def snapshot(env):
    p = env.robot.root_physx_view.get_root_transforms()[:, :3]
    link = env.robot.root_physx_view.get_link_transforms()[:, :, :3]
    relative = p - env.scene.env_origins
    np_xy = p[:, :2].detach().cpu().numpy()
    return dict(unique_xy=len(np.unique(np_xy.round(4), axis=0)),
                max_xy_offset=float(relative[:, :2].abs().max()),
                first_local_root=relative[0].tolist(),
                largest_body_xy_offset=float((link[:, :, :2] - p[:, None, :2]).abs().max()))

def run():
    cfg = InfantryFlatCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.scene.replicate_physics = args.mode == "env-id"
    cfg.spatial_isolation = args.mode == "spatial"
    cfg.sim.dt = args.physics_dt_ms / 1000
    cfg.decimation = 20 // args.physics_dt_ms
    cfg.sim.render_interval = cfg.decimation
    cfg.seed = 42
    env = Probe(cfg)
    try:
        report = dict(mode=args.mode, scene=authored(env), before_reset=snapshot(env))
        env.reset()
        report["after_reset"] = snapshot(env)
        cmd = torch.zeros((env.num_envs, 6), device=env.device)
        history = []
        for _ in range(args.steps):
            obs, reward, done, timeout, info = env.step(cmd)
            history.append(dict(sample=snapshot(env), done=int(done.sum()), reward=float(reward.mean())))
        report["steps"] = history
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("PAIR_PROBE_OK", args.output, flush=True)
    finally:
        env.close()

try:
    run()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
