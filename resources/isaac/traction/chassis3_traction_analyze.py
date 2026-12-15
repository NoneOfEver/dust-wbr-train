"""Summarize chassis3 traces. Plot the controls and contact impulses if requested."""
import argparse
import json
from pathlib import Path
import numpy as np
from chassis3_traction import DT, SETTLE

MASS_KG = 12.054


def summarize(a, openloop):
    start = 0 if openloop else SETTLE - 1
    phase = a[start:]
    after = a[start + 1:]
    vx = np.gradient(a["com_x_m"], DT)
    wheel_x = after["left_wheel_ground_jx_ns"] + after["right_wheel_ground_jx_ns"]
    other_x = after["other_ground_jx_ns"]
    wheel_z = after["left_wheel_ground_jz_ns"] + after["right_wheel_ground_jz_ns"]
    t0 = phase["t_s"][0]
    elapsed = after["t_s"] - t0
    duration = elapsed[-1]
    first_support_loss = np.flatnonzero((wheel_z < 10 * DT) & (elapsed > 0.01))
    first_other = np.flatnonzero(after["other_ground_jz_ns"] > 10 * DT)
    # The time integral of the impulse-induced COM velocity attributes displacement.
    weights = (duration - elapsed + DT) / MASS_KG
    wheel_axle_x = (phase["left_axle_x_m"] + phase["right_axle_x_m"]) / 2
    start_tpu = a[: min(len(a), int(0.12 / DT))]
    phases = {}
    for begin, end in ((0, .05), (.05, .10), (.10, .15), (.15, .20), (.20, .30), (.30, .40), (.40, .50)):
        mask = (elapsed > begin + 1e-8) & (elapsed <= end + 1e-8)
        phases[f"{begin:.2f}-{end:.2f}"] = {
            "wheel_longitudinal_impulse_ns": float(wheel_x[mask].sum()),
            "other_longitudinal_impulse_ns": float(other_x[mask].sum()),
            "shin_longitudinal_impulse_ns": float(after["shin_ground_jx_ns"][mask].sum()),
            "wheel_normal_impulse_ns": float(wheel_z[mask].sum()),
            "other_normal_impulse_ns": float(after["other_ground_jz_ns"][mask].sum()),
        }
    return {
        "duration_s": float(duration),
        "initial_base_height_m": float(phase["base_z_m"][0]),
        "initial_pitch_deg": float(np.rad2deg(phase["pitch_rad"][0])),
        "end_base_height_m": float(phase["base_z_m"][-1]),
        "max_abs_pitch_deg": float(np.rad2deg(np.abs(phase["pitch_rad"]).max())),
        "base_dx_m": float(phase["base_x_m"][-1] - phase["base_x_m"][0]),
        "com_dx_m": float(phase["com_x_m"][-1] - phase["com_x_m"][0]),
        "axle_dx_m": float(wheel_axle_x[-1] - wheel_axle_x[0]),
        "wheel_longitudinal_impulse_ns": float(wheel_x.sum()),
        "other_longitudinal_impulse_ns": float(other_x.sum()),
        "shin_longitudinal_impulse_ns": float(after["shin_ground_jx_ns"].sum()),
        "wheel_normal_impulse_ns": float(wheel_z.sum()),
        "other_normal_impulse_ns": float(after["other_ground_jz_ns"].sum()),
        "com_momentum_change_ns": float(MASS_KG * (vx[-1] - vx[start])),
        "wheel_impulse_com_dx_m": float(weights @ wheel_x),
        "other_impulse_com_dx_m": float(weights @ other_x),
        "initial_velocity_com_dx_m": float(vx[start] * duration),
        "first_other_ground_load_time_s": float(elapsed[first_other[0]]) if len(first_other) else None,
        "first_low_wheel_load_time_s": float(elapsed[first_support_loss[0]]) if len(first_support_loss) else None,
        "left_tpu_first_120ms_impulse_ns": float(start_tpu["left_tpu_normal_ns"].sum()),
        "right_tpu_first_120ms_impulse_ns": float(start_tpu["right_tpu_normal_ns"].sum()),
        "left_tpu_max_reported_penetration_m": float(a["left_tpu_depth_m"].max()),
        "right_tpu_max_reported_penetration_m": float(a["right_tpu_depth_m"].max()),
        "phases": phases,
    }


def draw(traces, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    colors = {"mj": "#176983", "isaac": "#a34524"}
    labels = {"mj": "MuJoCo", "isaac": "Isaac Sim"}
    for engine in colors:
        color, label = colors[engine], labels[engine]
        opened = traces[f"{engine}_openloop_forward"]
        held = traces[f"{engine}_supported_forward"][SETTLE-1:]
        t = opened["t_s"] * 1000
        drive_time = (held["t_s"] - held["t_s"][0]) * 1000
        opened_x = (opened["base_x_m"] - opened["base_x_m"][0]) * 1000
        held_x = (held["base_x_m"] - held["base_x_m"][0]) * 1000
        axes[0, 0].plot(t, opened_x, color=color, label=f"{label} open loop")
        axes[0, 0].plot(drive_time, held_x, color=color, ls="--", label=f"{label} pitch held")
        axes[0, 1].plot(t, np.rad2deg(opened["pitch_rad"]), color=color, label=label)
        wheel_jx = opened["left_wheel_ground_jx_ns"] + opened["right_wheel_ground_jx_ns"]
        axes[1, 0].plot(t, np.cumsum(wheel_jx), color=color, label=f"{label} wheels")
        axes[1, 0].plot(t, np.cumsum(opened["other_ground_jx_ns"]), color=color, ls="--", label=f"{label} other")
        tpu_ns = opened["left_tpu_normal_ns"] + opened["right_tpu_normal_ns"]
        axes[1, 1].plot(t, np.cumsum(tpu_ns), color=color, label=label)
    for ax, title, units in zip(axes.flat,
            ("Base longitudinal position", "Open-loop body pitch", "Open-loop ground impulse along X", "Open-loop TPU normal impulse"),
            ("Displacement (mm)", "Pitch (deg)", "Cumulative impulse (N·s)", "Cumulative impulse (N·s)")):
        ax.set(title=title, xlabel="Time after wheel command (ms)", ylabel=units)
        ax.axhline(0, color="#727272", lw=.6)
        ax.grid(alpha=.18)
        ax.legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    traces = {p.stem: np.genfromtxt(p, delimiter=",", names=True) for p in sorted(args.traces.glob("*.csv"))}
    results = {name: summarize(trace, "_openloop_" in name) for name, trace in traces.items()}
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if args.plot:
        draw(traces, args.plot)


if __name__ == "__main__":
    main()
