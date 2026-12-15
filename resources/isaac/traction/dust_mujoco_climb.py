"""Run the MuJoCo short-step baseline and a synchronized climb-request probe."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def run(repo, output, step_depth, steps, jump_at, flat, stop_at, force_climb_at, approach_checkpoint=None):
    sys.path.insert(0, str(repo.resolve()))
    import mujoco
    from adapter import load_simulation

    output.mkdir(parents=True, exist_ok=True)
    for forced in ((False,) if flat else (False, True)):
        sim = load_simulation("chassis3", arena="flat" if flat else "step", step_depth=None if flat else step_depth)
        sim.allow_output = True
        wheel_ids = [sim.model.body(side + "_wheel").id for side in ("left", "right")]
        surfaces = {i for i in range(sim.model.ngeom) if sim.model.geom_bodyid[i] == 0}
        stops = {}
        for side, name in enumerate(("left_tpu_shin_stop", "right_tpu_shin_stop")):
            pair = sim.model.pair(name).id
            stops[frozenset((sim.model.pair_geom1[pair], sim.model.pair_geom2[pair]))] = side
        contact_pairs = set()
        rows = []
        for tick in range(steps):
            if not flat and tick == 1500:
                sim.leg_length_delta = 1.
            sim.forward = float(not flat and tick >= 2200 and (stop_at is None or tick < stop_at))
            sim.jump_request = tick == jump_at and sim.result.get("state") == 5
            if forced:
                sim.climb_pulse = tick == force_climb_at
            checkpoint = None
            if tick == approach_checkpoint:
                checkpoint = dict(
                    spec=int(mujoco.mjtState.mjSTATE_INTEGRATION),
                    integration_state=np.empty(mujoco.mj_stateSize(
                        sim.model, mujoco.mjtState.mjSTATE_INTEGRATION)),
                )
                mujoco.mj_getState(sim.model, sim.data, checkpoint["integration_state"],
                                   mujoco.mjtState.mjSTATE_INTEGRATION)
                checkpoint["integration_state"] = checkpoint["integration_state"].tolist()
            result = sim.step()
            first_contacts = []
            stop_impulse = np.zeros(2)
            for i in range(sim.data.ncon):
                contact = sim.data.contact[i]
                surface, other = map(int, contact.geom)
                stop_side = stops.get(frozenset((surface, other)))
                if stop_side is not None and contact.efc_address >= 0:
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(sim.model, sim.data, i, wrench)
                    stop_impulse[stop_side] += wrench[0] * sim.model.opt.timestep
                if other in surfaces:
                    surface, other = other, surface
                if surface not in surfaces or contact.efc_address < 0:
                    continue
                surface_name = sim.model.geom(surface).name
                body_name = sim.model.body(sim.model.geom_bodyid[other]).name
                pair = surface_name, body_name
                if pair in contact_pairs:
                    continue
                normal = contact.frame[:3] * (1 if contact.geom[0] == surface else -1)
                wrench = np.zeros(6)
                mujoco.mj_contactForce(sim.model, sim.data, i, wrench)
                if wrench[0] * sim.model.opt.timestep <= 1e-8:
                    continue
                contact_pairs.add(pair)
                first_contacts.append(dict(surface=surface_name, body=body_name,
                                           point_m=contact.pos.tolist(), normal=normal.tolist(),
                                           normal_impulse_ns=float(wrench[0] * sim.model.opt.timestep)))
            mujoco.mj_kinematics(sim.model, sim.data)
            rows.append({
                "state": result["state"],
                "jump_phase": result["jump_phase"],
                "first_contacts": first_contacts,
                "tpu_stop_impulse_ns": stop_impulse.tolist(),
                "root": sim.data.qpos[:7].tolist(),
                "imu": sim.imu_sample,
                "wheel_xyz_m": sim.data.xpos[wheel_ids].tolist(),
                "wheel_vertical_force_n": sim.wheel_ground_force,
                "support": result["support_force"],
                "pulse": sim.climb_pulse,
                "step_signals": result["step_signals"],
                "climb_force_ticks": sim.step_candidate_ticks,
                "climb_speed_ticks": sim.climb_speed_candidate_ticks,
            })
            if checkpoint is not None:
                rows[-1]["approach_checkpoint"] = checkpoint
        name = "flat_jump" if flat else "step_forced" if forced else "step_auto"
        (output / f"mj_{name}.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step-depth", type=float, default=.60)
    parser.add_argument("--steps", type=int, default=6500)
    parser.add_argument("--flat", action="store_true")
    parser.add_argument("--jump-at", type=int)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--force-climb-at", type=int, default=4046)
    parser.add_argument("--approach-checkpoint", type=int)
    args = parser.parse_args()
    run(args.repo, args.output, args.step_depth, args.steps, args.jump_at, args.flat, args.stop_at, args.force_climb_at, args.approach_checkpoint)
