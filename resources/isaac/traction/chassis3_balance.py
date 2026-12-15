"""Shared six-motor balance controller with speed and heading feedback."""

from dataclasses import dataclass

import numpy as np

from chassis3_traction import DT, leg_effort, pitch


@dataclass(frozen=True)
class BalanceTrial:
    duration_s: float
    drive_speed_m_s: float = 0.0
    tpu: str = "native"

    @property
    def steps(self):
        return round(self.duration_s / DT)

    def speed_reference(self, time_s):
        up = np.clip((time_s - 3.0) / 0.8, 0.0, 1.0)
        down = np.clip((time_s - 7.0) / 0.8, 0.0, 1.0)
        return self.drive_speed_m_s * (up - down)

    def controller(self):
        return WheelBalance(self)


class WheelBalance:
    def __init__(self, trial):
        self.trial = trial
        self.previous_axle_x = None
        self.speed = 0.0
        self.speed_integral = 0.0

    def __call__(self, step, leg_position, leg_velocity, base_quat, base_omega, axle_x):
        if self.previous_axle_x is not None:
            raw_speed = (axle_x - self.previous_axle_x) / DT
            self.speed += 0.14 * (raw_speed - self.speed)
        self.previous_axle_x = axle_x

        reference = self.trial.speed_reference(step * DT)
        error = self.speed - reference
        common = 8.0 * (pitch(base_quat) + 0.162) + 1.10 * base_omega[1]
        common += 2.0 * error + 0.35 * self.speed_integral
        if abs(common) < 6.0 or common * error < 0:
            self.speed_integral = float(np.clip(self.speed_integral + DT * error, -2.0, 2.0))
        w, x, y, z = base_quat
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        heading_error = yaw - getattr(self.trial, "heading", 0.0)
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))
        differential = np.clip(-0.55 * heading_error - 0.11 * base_omega[2], -0.30, 0.30)
        wheels = np.clip([-common - differential, common - differential], -6.0, 6.0)
        return np.concatenate((leg_effort(leg_position, leg_velocity), wheels)), 0.0


BALANCE_TRIALS = {
    "balance_stand": BalanceTrial(10.0),
    "balance_forward_stop": BalanceTrial(11.0, drive_speed_m_s=0.25),
}


@dataclass(frozen=True)
class ChallengeTrial(BalanceTrial):
    height_m: float = 0.0
    push_n: float = 0.0

    def push(self, step):
        return self.push_n if 1500 <= step < 1550 else 0.0


STEP_EDGE_M = 0.65
CHALLENGES = {
    "push_1ns": ChallengeTrial(6.0, push_n=10.0),
    "step_02cm": ChallengeTrial(7.0, 0.25, height_m=0.02),
    "step_05cm": ChallengeTrial(7.0, 0.25, height_m=0.05),
    "step_20cm": ChallengeTrial(7.0, 0.25, height_m=0.20),
}
