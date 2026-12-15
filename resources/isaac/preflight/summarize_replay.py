"""Summarize scripted preflight traces using controller ticks and measured wheel loads."""
import argparse
import json
import math
from pathlib import Path


def wheel_loads(row):
    loads = row["wheel_vertical_force_n"]
    if isinstance(loads[0], list):
        return [sum(side) for side in zip(*loads)]
    return loads


def measure(path):
    recorded = json.loads(path.read_text())
    rows = recorded if isinstance(recorded, list) else recorded["rows"]
    dt = .001 if isinstance(recorded, list) else recorded["dt"]

    def sample(i):
        row = rows[i]
        return dict(tick=i, time_s=round((i + 1) * dt, 6), state=row["state"],
                    jump_phase=row.get("jump_phase"), root_x_m=row["root"][0],
                    pitch_deg=math.degrees(row["step_signals"][2]), wheel_load_n=wheel_loads(row))

    events = []
    for i, row in enumerate(rows):
        current = row["state"], row.get("jump_phase")
        if i == 0 or current != last:
            events.append(sample(i))
        last = current
    downsteps = []
    for event in events:
        if event["state"] != 6:
            continue
        first_tick = event["tick"]
        exit_tick = next((e["tick"] for e in events if e["tick"] > first_tick), len(rows))
        required = max(1, round(.005 / dt))
        streak = 0
        landing = None
        for tick in range(first_tick, min(exit_tick + required, len(rows))):
            streak = streak + 1 if min(wheel_loads(rows[tick])) >= 8 else 0
            if streak == required:
                landing = sample(tick - required + 1)
                break
        downsteps.append(dict(flight=event, touchdown=landing,
                              exit=sample(exit_tick) if exit_tick < len(rows) else None))
    contacts = [dict(tick=i, **contact) for i, row in enumerate(rows)
                for contact in row.get("first_contacts", [])]
    gate = [
        dict(tick=i, hip_height_m=row["step_signals"][1],
             pitch_deg=math.degrees(row["step_signals"][2]),
             leg_angles_deg=[math.degrees(x) for x in row["step_signals"][4:6]],
             target_speed_m_s=row["step_signals"][7],
             estimated_speed_m_s=row["step_signals"][8],
             force_ticks=row["climb_force_ticks"], speed_ticks=row["climb_speed_ticks"])
        for i, row in enumerate(rows) if i % 10 == 0 and 3800 <= i < 4200
    ]
    return dict(dt_s=dt, events=events, downsteps=downsteps, first_contacts=contacts,
                climb_gate_window=gate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", metavar="NAME=PATH")
    args = parser.parse_args()
    cases = dict(case.split("=", 1) for case in args.cases)
    args.output.write_text(json.dumps({name: measure(Path(path)) for name, path in cases.items()},
                                      indent=2, allow_nan=False) + "\n")
