"""Locate the first base and joint divergence in a dust-sim torque replay."""
import argparse
import json
from pathlib import Path
import numpy as np


def compare(reference, replay):
    dt = reference["dt"]
    assert dt == replay["dt"]
    ref = reference["rows"][:len(replay["rows"])]
    ref_root = np.asarray([x["root"] for x in ref])
    replay_root = np.asarray([x["root"] for x in replay["rows"]])
    delta = replay_root[:, :3] - ref_root[:, :3]
    dist = np.linalg.norm(delta, axis=1)
    rotation = 2 * np.arccos(np.clip(np.abs(np.sum(ref_root[:, 3:]*replay_root[:, 3:], axis=1)), 0, 1))
    ref_q = np.asarray([x["joints"] for x in ref])
    sim_q = np.asarray([x["joints"] for x in replay["rows"]])
    effort = np.asarray([x["effort"] for x in ref])
    active = np.flatnonzero(np.max(np.abs(effort), axis=1) > 1e-6)
    cross = np.flatnonzero(dist > .01)
    balance = next((i + 1 for i, row in enumerate(ref) if row["state"] == 5), None)
    return {
        "duration_s": len(ref) * dt,
        "first_motor_effort_s": float((active[0] + 1) * dt) if len(active) else None,
        "first_10mm_error_s": float((cross[0] + 1) * dt) if len(cross) else None,
        "reference_balance_time_s": balance * dt if balance is not None else None,
        "checkpoints": [
            {
                "t_s": ticks * dt,
                "mujoco_root_xyz_m": ref_root[ticks - 1, :3].tolist(),
                "isaac_root_xyz_m": replay_root[ticks - 1, :3].tolist(),
                "root_position_error_m": float(dist[ticks - 1]),
                "attitude_error_deg": float(np.rad2deg(rotation[ticks - 1])),
                "max_leg_drive_angle_error_rad": float(np.max(np.abs(sim_q[ticks - 1, 2:] - ref_q[ticks - 1, 2:]))),
            }
            for ticks in (30, 100, 330, 500, 1000, 1300, 3000, 4000) if ticks <= len(ref)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("replays", type=Path, nargs="+")
    args = parser.parse_args()
    reference = json.loads(args.capture.read_text())
    data = {path.stem: compare(reference, json.loads(path.read_text())) for path in args.replays}
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
