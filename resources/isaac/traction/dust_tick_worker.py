"""Run the original dust-wbr-sim adapter in its native Python ABI."""
import json
from pathlib import Path
import sys


def main(repo):
    sys.path.insert(0, str(repo))
    import adapter

    sim = adapter.load_simulation("chassis3", arena="flat")
    sim.release_fixture()
    sim.ground_settle_ticks = 30
    sim.allow_output = True
    for line in sys.stdin:
        request = json.loads(line)
        if isinstance(request, dict):
            if request.get("reset"):
                import mujoco
                mujoco.mj_resetDataKeyframe(sim.model, sim.data, 0)
                sim.reset()
                sim.release_fixture()
                sim.ground_settle_ticks = 30
                print(json.dumps({"reset": True}), flush=True)
                continue
            sim.allow_output = request["enabled"]
            sim.spin_override = request["spin"] if sim.allow_output else 0.
            sim.forward = request["forward"] if sim.allow_output and not sim.spin_override else 0.
            steer = request["steer"]
            sim.turn = sim.spin_override or ((0.43 if steer > 0 else -0.43) if steer and sim.allow_output else 0.)
            if request["leg"] is not None and sim.allow_output:
                sim.leg_length_delta = request["leg"]
            if not sim.allow_output:
                sim.leg_length_delta = 0.
            if request.get("force_climb") is not None:
                sim.climb_pulse = request["force_climb"]
            sim.jump_request = bool(request["jump"] and sim.result.get("state") == 5)
            feedback = request["feedback"]
        else:
            sim.forward = 0.25 if sim.ticks >= 3000 else 0.0
            feedback = request
        wheel_support = None
        if isinstance(request, dict) and sim.result.get("state") == 6:
            wheel_support = request.get("flight_wheel_support")
        result = sim.step(external_feedback=feedback, external_wheel_support=wheel_support)
        print(json.dumps({
            "state": result["state"],
            "jump_phase": result["jump_phase"],
            "feedback_valid": result["feedback_valid"],
            "effort": sim.data.ctrl[sim.actuators].tolist(),
            "climb_pulse": sim.climb_pulse,
            "climb_force_ticks": sim.step_candidate_ticks,
            "climb_speed_ticks": sim.climb_speed_candidate_ticks,
            "step_signals": result["step_signals"],
            "support_force": result["support_force"],
        }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
