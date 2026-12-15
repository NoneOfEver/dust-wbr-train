"""Shared control schedule and contact accounting for the chassis3 traction probes."""
from dataclasses import dataclass
import numpy as np

DT = 0.002
SETTLE = 300
DRIVE = 300
SPAWN = 0.2535856213547


@dataclass(frozen=True)
class Trial:
    pitch_support: bool
    wheel_nm: float
    tpu: str = "native"
    release_pitch: bool = False
    immediate: bool = False

    @property
    def steps(self):
        return 250 if self.immediate else SETTLE + DRIVE

    def controller(self):
        def apply(step, leg_position, leg_velocity, base_quat, base_omega, axle_x):
            return command(self, step, leg_position, leg_velocity, base_quat, base_omega)

        return apply


TRIALS = {
    "legs_neutral": Trial(False, 0.0),
    "supported_neutral": Trial(True, 0.0),
    "supported_forward": Trial(True, 1.0),
    "supported_reverse": Trial(True, -1.0),
    "supported_no_tpu": Trial(True, 1.0, "off"),
    "released_forward": Trial(True, 1.0, release_pitch=True),
    "openloop_neutral": Trial(False, 0.0, immediate=True),
    "openloop_forward": Trial(False, 1.0, immediate=True),
    "openloop_no_tpu": Trial(False, 1.0, "off", immediate=True),
    "supported_soft_tpu": Trial(True, 1.0, "soft"),
    "openloop_soft_tpu": Trial(False, 1.0, "soft", immediate=True),
}


def pitch(quat):
    w, x, y, z = quat
    return np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))


def leg_effort(position, velocity):
    return np.clip(-55.0 * position - 3.0 * velocity, -45.0, 45.0)


def command(trial, step, leg_position, leg_velocity, base_quat, base_omega):
    leg = leg_effort(leg_position, leg_velocity)
    ramp = np.clip((step - SETTLE + 1) / 50.0, 0.0, 1.0)
    if trial.immediate:
        leg[:] = 0.0
        ramp = 1.0
    wheel = trial.wheel_nm * ramp
    support = np.clip(-200.0 * pitch(base_quat) - 22.0 * base_omega[1], -120.0, 120.0)
    use_support = trial.pitch_support and (not trial.release_pitch or step < SETTLE)
    return np.concatenate((leg, [-wheel, wheel])), float(support if use_support else 0)


def empty_contacts():
    return dict(
        wheel_normal=np.zeros(2), wheel_x=np.zeros(2), other_normal=0.0, other_x=0.0,
        tpu_normal=np.zeros(2), tpu_depth=np.zeros(2),
        shin_x=0.0, shin_normal=0.0,
    )


def add_ground(contacts, wheel, impulse, *, shin=False):
    if wheel is None:
        contacts["other_normal"] += impulse[2]
        contacts["other_x"] += impulse[0]
        if shin:
            contacts["shin_x"] += impulse[0]
            contacts["shin_normal"] += impulse[2]
    else:
        contacts["wheel_normal"][wheel] += impulse[2]
        contacts["wheel_x"][wheel] += impulse[0]


def add_tpu(contacts, side, impulse, separation):
    contacts["tpu_normal"][side] += impulse
    contacts["tpu_depth"][side] = max(contacts["tpu_depth"][side], -separation)


def row(step, root, quat, wheels, wheel_omega_y, joint, joint_speed, efforts, support, contacts, com):
    return [
        (step + 1) * DT, *root, float(pitch(quat)), *wheels[:, 0], *wheels[:, 2],
        *wheel_omega_y, *joint, *joint_speed, *efforts, support,
        *contacts["wheel_normal"], *contacts["wheel_x"], contacts["other_normal"], contacts["other_x"],
        *contacts["tpu_normal"], *contacts["tpu_depth"], *com,
        contacts["shin_x"], contacts["shin_normal"],
    ]


FIELDS = [
    "t_s", "base_x_m", "base_y_m", "base_z_m", "pitch_rad", "left_axle_x_m", "right_axle_x_m",
    "left_axle_z_m", "right_axle_z_m", "left_world_omega_y_rad_s", "right_world_omega_y_rad_s",
    *[f"q{i}_rad" for i in range(6)], *[f"dq{i}_rad_s" for i in range(6)],
    *[f"tau{i}_nm" for i in range(6)], "pitch_support_nm",
    "left_wheel_ground_jz_ns", "right_wheel_ground_jz_ns", "left_wheel_ground_jx_ns", "right_wheel_ground_jx_ns",
    "other_ground_jz_ns", "other_ground_jx_ns", "left_tpu_normal_ns", "right_tpu_normal_ns",
    "left_tpu_depth_m", "right_tpu_depth_m", "com_x_m", "com_y_m", "com_z_m", "shin_ground_jx_ns", "shin_ground_jz_ns",
]
