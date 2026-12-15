"""Verify the Infantry actuator on the real USD without a policy or dust controller."""
import argparse
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app


def main():
    import torch

    import isaaclab.sim as sim_utils
    from infantry_training.rsl_rl.robot import INFANTRY_CFG, LEG_JOINTS, SPRING_FORCE_N, SPRING_JOINTS

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.001, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/Ground", sim_utils.GroundPlaneCfg())
    cfg = INFANTRY_CFG.replace(prim_path="/World/Infantry")
    cfg.init_state.pos = (0.0, 0.0, 0.6)
    robot = cfg.class_type(cfg)
    print("INFANTRY_PD resetting", flush=True)
    sim.reset()
    print("INFANTRY_PD initialized", flush=True)
    legs, _ = robot.find_joints(LEG_JOINTS, preserve_order=True)
    springs, _ = robot.find_joints(SPRING_JOINTS, preserve_order=True)
    robot.write_root_state_to_sim(robot.data.default_root_state.clone())
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone())
    robot.reset()
    initial = robot.data.joint_pos[:, legs].clone()
    offsets = torch.tensor([[0.1, -0.1, 0.05, -0.05]], device=robot.device)
    target = initial + offsets
    robot.set_joint_position_target(target, joint_ids=legs)
    robot.write_data_to_sim()
    torch.testing.assert_close(robot.data.applied_torque[:, legs], 60.0 * offsets, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(robot.data.applied_torque[:, springs],
                               torch.full((1, 2), SPRING_FORCE_N, device=robot.device))
    for _ in range(20):
        sim.step(render=False)
        robot.update(sim.get_physics_dt())
        robot.write_data_to_sim()
    if not torch.isfinite(robot.data.joint_pos).all() or torch.equal(initial, robot.data.joint_pos[:, legs]):
        raise RuntimeError("The leg articulation did not respond to position targets")
    expected = (60.0 * (target - robot.data.joint_pos[:, legs])
                - 2.0 * robot.data.joint_vel[:, legs]).clamp(-40.0, 40.0)
    torch.testing.assert_close(robot.data.applied_torque[:, legs], expected)
    robot.set_joint_position_target(robot.data.joint_pos[:, legs] + 2.0, joint_ids=legs)
    robot.write_data_to_sim()
    torch.testing.assert_close(robot.data.applied_torque[:, legs], torch.full_like(target, 40.0))
    print("INFANTRY_PD_OK", robot.data.joint_pos[:, legs].tolist(), flush=True)


try:
    main()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
