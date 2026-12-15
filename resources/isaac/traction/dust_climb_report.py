"""Summarize contact and attitude at the 20 cm step state transitions."""
import argparse
import json
from pathlib import Path


def summary(rows):
    events = []
    landing = None
    flight = False
    for i, row in enumerate(rows):
        state = row["state"]
        values = {
            "time_s": (i + 1) / 1000,
            "state": state,
            "wheel_x_m": [wheel[0] for wheel in row["wheel_xyz_m"]],
            "pitch_deg": row["imu"][0],
            "vertical_force_n": row["wheel_vertical_force_n"],
        }
        if i == 0 or rows[i - 1]["state"] != state:
            events.append(values)
        flight |= state == 6
        load = row["wheel_vertical_force_n"]
        if load and isinstance(load[0], list):
            load = [sum(side) for side in zip(*load)]
        if flight and landing is None and load and min(load) > 10:
            landing = values
    return {"transitions": events, "first_both_wheels_above_10n_after_flight": landing,
            "final_state": rows[-1]["state"], "final_root_position_m": rows[-1]["root"][:3],
            "final_wheel_positions_m": rows[-1]["wheel_xyz_m"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    result = {}
    for path in args.traces:
        data = json.loads(path.read_text())
        result[path.stem] = summary(data["rows"] if isinstance(data, dict) else data)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
