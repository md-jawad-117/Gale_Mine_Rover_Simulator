"""Shared pressure-sinkage and wheel shear model for the Gale testbed."""

import math

import mujoco as mj
import numpy as np


# Empirical multipliers for friction and shear transition speed.
TREAD_SOIL = {"trail": (1., 1.), "dune": (1.18, .82), "rock": (.90, 1.13)}
ZERO_TORQUE = np.zeros(3)


def apply_soil_force(model, data, wheel, height, normal, stiffness, friction, shear_speed, rolling,
                     support=None):
    name, geom, _drive, joint, sign, radius, width = wheel
    body = model.geom_bodyid[geom]
    center = data.geom_xpos[geom]
    row = [data.time, name, center[0], center[1], 0., 0., 0., 0.]
    axis = sign * data.xaxis[joint]
    ahead = np.cross(axis, normal)
    alignment = np.linalg.norm(ahead)
    if alignment < .2:
        return row
    ahead /= alignment
    lateral = np.cross(normal, ahead)
    radial = np.cross(axis, ahead) * radius
    distance = (center[2] - height) * normal[2]
    sink = max(0., -radial @ normal - distance)
    if sink == 0:
        return row

    point = center + radial
    velocity = np.empty(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, geom, velocity, 0)
    omega, hub_velocity = velocity[:3], velocity[3:]
    point_velocity = hub_velocity + np.cross(omega, radial)
    patch = width * 2 * math.sqrt(max(0., 2 * radius * min(sink, radius) - min(sink, radius)**2))
    normal_load = max(0., patch * stiffness * sink - 180 * (point_velocity @ normal))
    shear_velocity = np.array([point_velocity @ ahead, point_velocity @ lateral])
    shear_norm = np.linalg.norm(shear_velocity)
    traction = -friction * normal_load * shear_velocity / math.hypot(shear_speed, shear_norm)
    hub_speed = hub_velocity @ ahead
    rim_speed = -(np.cross(omega, radial) @ ahead)
    slip = (rim_speed - hub_speed) / max(abs(rim_speed), abs(hub_speed), .05)
    # Compaction drag acts at the hub. Shear acts at the patch and loads the motor.
    patch_force = normal_load * normal + traction[0] * ahead + traction[1] * lateral
    drag = -rolling * normal_load * math.tanh(hub_speed / .08) * ahead
    mj.mj_applyFT(model, data, patch_force, ZERO_TORQUE, point, body, data.qfrc_applied)
    mj.mj_applyFT(model, data, drag, ZERO_TORQUE, center, body, data.qfrc_applied)
    if support is not None:
        support[geom] = ((patch_force+drag)[2], patch_force+drag-normal_load*normal)
    return [data.time, name, center[0], center[1], slip, sink, normal_load, traction[0]]

