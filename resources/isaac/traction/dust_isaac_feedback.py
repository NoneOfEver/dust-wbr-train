"""Synthesize the dust-wbr-sim HI91 channels at the CAD IMU site."""
import numpy as np


class Feedback:
    def __init__(self, dt, local_com):
        self.dt = dt
        self.site_from_com = np.array([-0.075, -0.137, 0.115]) - local_com
        self.previous_velocity = np.zeros(3)

    def imu(self, quat, world_velocity):
        w, x, y, z = quat.astype(float) / np.linalg.norm(quat)
        rotation = np.array([
            [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
            [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
        ])
        vehicle = rotation @ np.diag([-1., -1., 1.])
        site_v = world_velocity[:3] + np.cross(world_velocity[3:], rotation @ self.site_from_com)
        acceleration = (site_v - self.previous_velocity) / self.dt
        self.previous_velocity = site_v
        wx, wy, wz = vehicle.T @ world_velocity[3:]
        ax, ay, az = vehicle.T @ (acceleration + [0, 0, 9.80665]) / 9.80665
        pitch = np.arctan2(vehicle[2, 0], np.hypot(vehicle[0, 0], vehicle[1, 0]))
        roll = np.arctan2(vehicle[2, 1], vehicle[2, 2])
        yaw = np.arctan2(vehicle[1, 0], vehicle[0, 0])
        return [*np.rad2deg([pitch, roll, yaw]), -wy, wx, wz, -ay, ax, az]
