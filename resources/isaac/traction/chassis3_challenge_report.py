"""Summarize obstacle passage and disturbance recovery from paired challenge traces."""
import argparse
import json
from pathlib import Path

import numpy as np

from chassis3_balance import CHALLENGES, STEP_EDGE_M
from chassis3_balance_report import axle_speed
from chassis3_traction import DT


def summarize(trace, trial):
    time = trace["t_s"]
    pitch = np.rad2deg(trace["pitch_rad"])
    speed = axle_speed(trace)
    pre = (time >= 2.5) & (time <= 3)
    pitch_error = pitch - pitch[pre].mean()
    assert not np.any(trace["pitch_support_nm"])
    assert np.max(np.abs(trace["tau4_nm"])) <= 6.001
    assert np.max(np.abs(trace["tau5_nm"])) <= 6.001
    hit = np.flatnonzero(trace["step_normal_ns"] > 1e-5)
    event = time[hit[0]] if len(hit) else 3.0
    active = time >= event
    both_x = np.minimum(trace["left_axle_x_m"], trace["right_axle_x_m"])
    both_z = np.minimum(trace["left_axle_z_m"], trace["right_axle_z_m"])
    # Both tire centers must clear the leading edge and rise by the tread height.
    crossed = (both_x >= STEP_EDGE_M + 0.058) & (both_z >= trial.height_m + 0.053)
    end_push = 3.10
    good = (time >= end_push) & (np.abs(pitch_error) <= 2) & (np.abs(speed) <= 0.04)
    window = round(0.25 / DT)
    recovered = np.flatnonzero(np.convolve(good.astype(int), np.ones(window, dtype=int), "valid") == window)
    tpu = trace["left_tpu_normal_ns"] + trace["right_tpu_normal_ns"]
    shins = trace["shin_ground_jz_ns"] + trace["shin_step_normal_ns"]
    return {
        "event_time_s": float(event),
        "first_step_contact_s": float(time[hit[0]]) if len(hit) else None,
        "both_wheels_on_step_s": float(time[np.flatnonzero(crossed)[0]]) if trial.height_m and np.any(crossed) else None,
        "max_both_axle_x_m": float(both_x.max()),
        "minimum_base_height_after_event_m": float(trace["base_z_m"][active].min()),
        "peak_pitch_deviation_after_event_deg": float(np.abs(pitch_error[active]).max()),
        "push_recovery_after_release_s": float(time[recovered[0]] - end_push) if trial.push_n and len(recovered) else None,
        "peak_speed_after_event_m_s": float(np.abs(speed[active]).max()),
        "shin_step_impulse_ns": float(trace["shin_step_normal_ns"][active].sum()),
        "shin_floor_impulse_ns": float(trace["shin_ground_jz_ns"][active].sum()),
        "step_normal_impulse_ns": float(trace["step_normal_ns"][active].sum()),
        "tpu_post_event_impulse_ns": float(tpu[active].sum()),
        "tpu_peak_10ms_impulse_ns": float(np.convolve(tpu[active], np.ones(5), "full").max()),
        "end_pitch_deg": float(pitch[-1]),
        "end_axle_speed_m_s": float(speed[-1]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = {}
    for engine in ("mj", "isaac"):
        for name, trial in CHALLENGES.items():
            trace = np.genfromtxt(args.traces / f"{engine}_{name}.csv", names=True, delimiter=",")
            assert len(trace) == trial.steps
            data[f"{engine}_{name}"] = summarize(trace, trial)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
