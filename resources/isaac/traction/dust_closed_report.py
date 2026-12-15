"""Compare live feedback state transitions and forward motion across engines."""
import argparse
import json
from pathlib import Path
import numpy as np


def transitions(rows, dt):
    return [{"time_s": (i + 1) * dt, "state": row["state"]}
            for i, row in enumerate(rows) if i == 0 or rows[i - 1]["state"] != row["state"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("closed", type=Path)
    parser.add_argument("matched_replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ref, isaac, replay = [json.loads(path.read_text()) for path in
                          (args.reference, args.closed, args.matched_replay)]
    dt = ref["dt"]
    assert dt == isaac["dt"] == replay["dt"]
    count = len(ref["rows"])
    assert count == len(isaac["rows"]) == len(replay["rows"])
    start = round(3 / dt)
    xyz = [np.asarray([row["root"][:3] for row in record["rows"]]) for record in (ref, isaac, replay)]
    reference, closed, opened = xyz
    both_balance = all(row["state"] == 5 for trace in (ref, isaac) for row in trace["rows"][start:])
    final_open_gap = np.linalg.norm(opened[-1] - reference[-1])
    final_closed_gap = np.linalg.norm(closed[-1] - reference[-1])
    report = {
        "mujoco_transitions": transitions(ref["rows"], dt),
        "isaac_transitions": transitions(isaac["rows"], dt),
        "both_in_balance_during_command": both_balance,
        "matched_open_loop_final_gap_m": float(final_open_gap),
        "closed_loop_final_gap_m": float(final_closed_gap),
        "forward_window": {
            "mujoco_displacement_xyz_m": (reference[-1] - reference[start - 1]).tolist(),
            "isaac_displacement_xyz_m": (closed[-1] - closed[start - 1]).tolist(),
            "matched_replay_displacement_xyz_m": (opened[-1] - opened[start - 1]).tolist(),
        },
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
