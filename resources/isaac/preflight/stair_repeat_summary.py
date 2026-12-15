"""Summarize repeat stair runs, keeping automatic and injected requests separate."""
import argparse
import hashlib
import json
from pathlib import Path


def summarize(path, depth):
    trace = json.loads(path.read_text())
    rows = trace["rows"] if isinstance(trace, dict) else trace
    states = [row["state"] for row in rows]
    transitions = [[tick + 1, state] for tick, state in enumerate(states)
                   if tick == 0 or state != states[tick - 1]]
    checkpoint = next(row["approach_checkpoint"] for row in rows if "approach_checkpoint" in row)
    signature = hashlib.sha256(json.dumps(checkpoint, sort_keys=True).encode()).hexdigest()
    returned = any(a == 6 and b == 5 for a, b in zip(states, states[1:]))
    crossed = rows[-1]["root"][0] >= 1.5 + depth + .25
    return dict(transitions_ms=transitions, final_x_m=rows[-1]["root"][0],
                approach_checkpoint_sha256=signature,
                passed=8 in states and returned and crossed and states[-1] == 5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = {}
    for depth in (".60", "1.00"):
        paths = {
            "isaac_auto": sorted(args.directory.glob(f"isaac_{depth}-*.json")),
            "mujoco_auto": sorted(args.directory.glob(f"mj_{depth}-*/mj_step_auto.json")),
            "mujoco_injected": sorted(args.directory.glob(f"mj_{depth}-*/mj_step_forced.json")),
        }
        results[depth] = {}
        for name, files in paths.items():
            trials = [summarize(path, float(depth)) for path in files]
            results[depth][name] = dict(passed=sum(case["passed"] for case in trials),
                                        count=len(trials), trials=trials)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
