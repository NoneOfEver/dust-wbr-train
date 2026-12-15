"""Keep one independent dust controller per Isaac environment in a native-ABI process."""
import sys

import mujoco
import numpy as np


def main(repo, count):
    sys.path.insert(0, repo)
    from adapter import Simulation, load_simulation

    first = load_simulation("chassis3", arena="flat")
    simulations = [first]
    for _ in range(count - 1):
        data = mujoco.MjData(first.model)
        mujoco.mj_resetDataKeyframe(first.model, data, 0)
        mujoco.mj_forward(first.model, data)
        simulations.append(Simulation(first.model, data, "chassis3"))
    for sim in simulations:
        sim.release_fixture()
        sim.ground_settle_ticks = 30
        sim.allow_output = True

    source, sink = sys.stdin.buffer, sys.stdout.buffer
    reply = np.empty((count, 7), dtype="<f8")
    while packet := source.read(count * 28 * 8):
        feedback = np.frombuffer(packet, dtype="<f8").reshape(count, 28)
        for index, (sim, row) in enumerate(zip(simulations, feedback)):
            sim.forward = float(row[27])
            result = sim.step(external_feedback=(row[:6], row[6:12], row[12:18], row[18:27].tolist()))
            reply[index, :6] = sim.data.ctrl[sim.actuators]
            reply[index, 6] = result["state"]
        sink.write(reply.tobytes())
        sink.flush()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
