"""Summarize paired free-balance traces and optionally plot them."""

import argparse
import json
from pathlib import Path

import numpy as np

from chassis3_balance import BALANCE_TRIALS
from chassis3_traction import DT


def axle_speed(trace):
    axle_x = 0.5 * (trace["left_axle_x_m"] + trace["right_axle_x_m"])
    speed = np.zeros_like(axle_x)
    for i, delta in enumerate(np.diff(axle_x), start=1):
        speed[i] = speed[i - 1] + 0.14 * (delta / DT - speed[i - 1])
    return speed


def metrics(trace, scenario):
    t = trace["t_s"]
    speed = axle_speed(trace)
    load = trace["left_wheel_ground_jz_ns"] + trace["right_wheel_ground_jz_ns"]
    tpu = trace["left_tpu_normal_ns"] + trace["right_tpu_normal_ns"]
    wheel_torque = np.maximum(np.abs(trace["tau4_nm"]), np.abs(trace["tau5_nm"]))
    after_setup = t >= 3.0
    end = t > t[-1] - 1.0
    assert not np.any(trace["pitch_support_nm"]), "External pitch support appeared in a balance trial"
    assert np.max(wheel_torque) <= 6.00001, "Wheel torque exceeded 6 N·m"
    result = {
        "duration_s": float(t[-1]),
        "min_base_height_m": float(trace["base_z_m"].min()),
        "max_abs_pitch_deg": float(np.max(np.abs(np.rad2deg(trace["pitch_rad"])))),
        "end_pitch_deg": float(np.rad2deg(trace["pitch_rad"][-1])),
        "peak_abs_axle_speed_first_second_m_s": float(np.abs(speed[t <= 1.0]).max()),
        "end_mean_abs_axle_speed_m_s": float(np.mean(np.abs(speed[end]))),
        "base_dx_m": float(trace["base_x_m"][-1] - trace["base_x_m"][0]),
        "base_dx_after_3s_m": float(trace["base_x_m"][-1] - trace["base_x_m"][after_setup][0]),
        "max_lateral_deviation_m": float(np.max(np.abs(trace["base_y_m"] - trace["base_y_m"][0]))),
        "peak_wheel_torque_nm": float(wheel_torque.max()),
        "wheel_ground_normal_impulse_ns": float(load.sum()),
        "shin_ground_normal_impulse_ns": float(trace["shin_ground_jz_ns"].sum()),
        "other_ground_normal_impulse_ns": float(trace["other_ground_jz_ns"].sum()),
        "last_reported_tpu_impulse_time_s": float(t[tpu > 1e-5][-1]) if np.any(tpu > 1e-5) else None,
        "tpu_normal_impulse_ns": float(tpu.sum()),
        "tpu_normal_impulse_after_3s_ns": float(tpu[after_setup].sum()),
    }
    if scenario.drive_speed_m_s:
        cruise = (t >= 4.4) & (t < 7.0)
        result["commanded_cruise_speed_m_s"] = scenario.drive_speed_m_s
        result["mean_cruise_axle_speed_m_s"] = float(speed[cruise].mean())
        result["mean_abs_cruise_speed_error_m_s"] = float(np.mean(np.abs(speed[cruise] - scenario.drive_speed_m_s)))
    return result


def draw(traces, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), layout="constrained")
    for engine, color, label in (("mj", "#136b88", "MuJoCo"), ("isaac", "#a34627", "Isaac Sim")):
        standing = traces[(engine, "balance_stand")]
        forward = traces[(engine, "balance_forward_stop")]
        t = forward["t_s"]
        axes[0, 0].plot(standing["t_s"], axle_speed(standing), color=color, label=label)
        axes[0, 1].plot(t, axle_speed(forward), color=color, label=label)
        axes[1, 0].plot(t, np.rad2deg(forward["pitch_rad"]), color=color, label=label)
        # A 50 ms window shows load transfer without individual solver spikes.
        weights = np.full(25, 1 / (25 * DT))
        wheel = forward["left_wheel_ground_jz_ns"] + forward["right_wheel_ground_jz_ns"]
        axes[1, 1].plot(t, np.convolve(np.pad(wheel, 12, mode="edge"), weights, "valid"), color=color, label=f"{label} wheels")
        axes[1, 1].plot(t, np.convolve(np.pad(forward["shin_ground_jz_ns"], 12, mode="edge"), weights, "valid"),
                        color=color, ls="--", label=f"{label} shins")
    axes[0, 1].plot(t, BALANCE_TRIALS["balance_forward_stop"].speed_reference(t - DT),
                    color="#303030", ls="--", lw=1, label="Command")
    for ax, title, unit in zip(
        axes.flat,
        ("Free standing", "Forward speed and stop", "Body pitch during speed trial", "Ground load during speed trial"),
        ("Axle speed (m/s)", "Axle speed (m/s)", "Pitch (deg)", "Normal force (N), 50 ms mean"),
    ):
        ax.set(title=title, xlabel="Time (s)", ylabel=unit)
        ax.grid(alpha=.20)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    traces = {
        (engine, name): np.genfromtxt(args.traces / f"{engine}_{name}.csv", delimiter=",", names=True)
        for engine in ("mj", "isaac") for name in BALANCE_TRIALS
    }
    report = {f"{engine}_{name}": metrics(trace, BALANCE_TRIALS[name])
              for (engine, name), trace in traces.items()}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.plot:
        draw(traces, args.plot)


if __name__ == "__main__":
    main()
