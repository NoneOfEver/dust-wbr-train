"""Exercise batched GPU physics with live, independent Chassis3 controllers."""
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np


def run(view, world, args, positions):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "traction"))
    from dust_isaac_feedback import Feedback

    drives = ("left_wheel_spin", "right_wheel_spin", "left_rear_drive", "left_front_drive",
              "right_rear_drive", "right_front_drive", "left_spring_slide", "right_spring_slide")
    ids = np.array([view.get_dof_index(name) for name in drives])
    body = view.body_names.index("base")
    count = args.envs
    positions[:, 2] = .25308562
    orientation = np.tile([0., 0., 0., 1.], (count, 1)).astype(np.float32)
    view.set_world_poses(positions, orientation)
    view.set_velocities(np.zeros((count, 6), np.float32))
    joints = np.zeros_like(view.get_joint_positions())
    view.set_joint_positions(joints)
    view.set_joint_velocities(joints)
    feedback = [Feedback(.001, com) for com in view._physics_view.get_coms()[:, body, :3]]
    packet = np.zeros((count, 28), dtype="<f8")
    efforts = np.zeros((count, 8), dtype=np.float32)
    efforts[:, 6:] = 300.
    states_seen = np.zeros(count, dtype=bool)
    faults = np.zeros(count, dtype=bool)
    cmd_sign = np.where(np.arange(count) % 2 == 0, 1., -1.)
    env = os.environ.copy()
    env["PYTHONPATH"] = env["DUST_TICK_PYTHONPATH"]
    env.pop("PYTHONHOME", None)
    env.pop("LD_LIBRARY_PATH", None)
    worker_args = ["/usr/bin/python3", str(Path(__file__).with_name("batch_tick.py")),
                   str(args.controller_repo.resolve()), str(count)]
    start = perf_counter()
    with subprocess.Popen(worker_args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as worker:
        for tick in range(args.closed_loop_steps):
            packet[:, :6] = view.get_joint_positions()[:, ids[:6]]
            packet[:, 6:12] = view.get_joint_velocities()[:, ids[:6]]
            _, quat = view.get_world_poses()
            velocity = view._physics_view.get_link_velocities()[:, body]
            packet[:, 18:27] = [sensor.imu(q, v) for sensor, q, v in zip(feedback, quat, velocity)]
            packet[:, 27] = .25 * cmd_sign if tick >= 3000 else 0.
            worker.stdin.write(packet.tobytes())
            worker.stdin.flush()
            response = worker.stdout.read(count * 56)
            if len(response) != count * 56:
                raise RuntimeError(f"Controller worker failed at tick {tick}")
            reply = np.frombuffer(response, dtype="<f8").reshape(count, 7)
            packet[:, 12:18] = reply[:, :6]
            efforts[:, :6] = reply[:, :6]
            efforts[:, 2:6] -= .2 * packet[:, 8:12]
            view.set_joint_efforts(efforts, joint_indices=ids)
            world.step(render=False)
            states = reply[:, 6]
            states_seen |= states == 5
            faults |= states == 9
            if tick == 2999:
                precommand = view.get_world_poses()[0][:, 0].copy()
            if tick % 500 == 499:
                print("CLOSED_LOOP", tick + 1, int(sum(states == 5)), int(sum(faults)), flush=True)
        worker.stdin.close()
    final, final_quat = view.get_world_poses()
    if not np.isfinite(final).all() or not np.isfinite(final_quat).all():
        raise RuntimeError("Non-finite final PhysX pose")
    delta = (final[:, 0] - precommand) * cmd_sign
    return dict(envs=count, gpu=args.gpu, steps=args.closed_loop_steps,
                entered_balance=int(sum(states_seen)), final_balance=int(sum(states == 5)),
                action_faults=int(sum(faults)), signed_forward_progress=int(sum(delta > 0)),
                min_signed_distance_m=float(min(delta)), median_signed_distance_m=float(np.median(delta)),
                env_steps_per_s=count * args.closed_loop_steps / (perf_counter() - start))
