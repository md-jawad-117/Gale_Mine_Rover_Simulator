"""Two-axis reaction-wheel attitude control for a rover chassis."""

import math

import mujoco as mj
import numpy as np


AXES = ("roll", "pitch")
INTERVAL = .01
MAX_ROTOR_SPEED = 160.
ROTOR_INERTIA = .061
MOTOR_TORQUE = 24.
MOTOR_POWER = 620.


def add_reaction_wheels(spec, chassis, scale):
    """Install two joint motors and rigid, inertial rotors inside the hull."""
    hull = spec.body(chassis)
    for index, name in enumerate(AXES):
        axis = [0., 0., 0.]
        axis[index] = 1.
        inertia = np.full(3, .032)
        inertia[index] = ROTOR_INERTIA
        rotor = hull.add_body(name=f"stability_rotor_{name}", pos=[(-.22 + .44*index)*scale, 0., 0.],
                              mass=3.1*scale**2, ipos=[0, 0, 0],
                              inertia=inertia*scale**4, explicitinertial=True)
        joint = f"stability_spin_{name}"
        rotor.add_joint(name=joint, type=mj.mjtJoint.mjJNT_HINGE, axis=axis)
        maximum = MOTOR_TORQUE*scale**3
        motor = spec.add_actuator(name=f"stability_motor_{name}", target=joint,
                                  trntype=mj.mjtTrn.mjTRN_JOINT, group=3,
                                  gear=[1., 0., 0., 0., 0., 0.],
                                  ctrllimited=True, ctrlrange=[-maximum, maximum],
                                  forcelimited=True, forcerange=[-maximum, maximum])
        motor.set_to_motor()


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def support_margin(points, projected):
    """Signed distance of the effective COM projection from the support hull."""
    pts = sorted(set(map(tuple, points)))
    hull = []
    for ordered in (pts, pts[::-1]):
        side = []
        for p in ordered:
            while len(side) >= 2 and cross(side[-2], side[-1], p) <= 1e-8:
                side.pop()
            side.append(p)
        hull.extend(side[:-1])
    if len(hull) < 3:
        return None
    return min(cross(a, b, projected)/math.dist(a, b)
               for a, b in zip(hull, hull[1:] + hull[:1]))


class StabilityAssist:
    def __init__(self, model, chassis, wheels, scale, prefix="rover_"):
        self.enabled = True
        self.chassis = chassis
        self.root = model.body_rootid[chassis]
        self.wheels = set(wheels)
        self.scale = scale
        self.rated_torque = MOTOR_TORQUE*scale**3
        self.motor_ids = []
        self.dofs = []
        for name in AXES:
            joint = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, prefix+f"stability_spin_{name}")
            motor = mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, prefix+f"stability_motor_{name}")
            if joint < 0 or motor < 0:
                raise ValueError(f"Missing reaction-wheel hardware for {name}")
            self.motor_ids.append(motor)
            self.dofs.append(model.jnt_dofadr[joint])
        self.motion = np.empty(6)
        self.reset()

    def reset(self):
        self.last_time = None
        self.last_contact = None
        self.velocity = None
        self.acceleration = np.zeros(2)
        self.status = "Standby" if self.enabled else "Off"
        self.momentum_fraction = 0.
        self.requested_body_torque = np.zeros(2)
        self.applied_body_torque = np.zeros(2)
        self.peak_body_torque = np.zeros(2)
        self.limited_by = (None, None)

    def set_enabled(self, data, enabled):
        self.enabled = enabled
        if hasattr(self,'level'):
            self.level.trim.fill(0.)
            data.ctrl[self.level.ids] = 0.
        data.ctrl[self.motor_ids] = 0.
        self.reset()

    def sample(self, data):
        self.momentum_fraction = min(1., float(np.max(np.abs(data.qvel[self.dofs])))/MAX_ROTOR_SPEED)
        if not self.enabled:
            return
        # The motors have unit gear. The chassis reaction is opposite the
        # measured motor torque acting on each flywheel.
        self.applied_body_torque[:] = -data.actuator_force[self.motor_ids]
        np.maximum(self.peak_body_torque, np.abs(self.applied_body_torque),
                   out=self.peak_body_torque)

    def contacts(self, model, data, soil_support):
        points = dict(soil_support)
        touching = bool(points)
        for contact in data.contact:
            if contact.dist > .004:
                continue
            a, b = map(int, contact.geom)
            if a < 0 or b < 0:
                continue
            root_a, root_b = model.body_rootid[model.geom_bodyid[[a, b]]]
            if (root_a == self.root) == (root_b == self.root):
                continue
            touching = True
            wheel = a if root_a == self.root else b
            if wheel in self.wheels and abs(contact.frame[2]) > .30:
                # A level wheel's horizontal support center is less noisy than
                # contact points that jump from one triangle edge to the next.
                points[wheel] = (data.geom_xpos[wheel, 0], data.geom_xpos[wheel, 1], contact.pos[2])
        return touching, list(points.values())

    def update(self, model, data, orientation, soil_support, target=None, navigator=None):
        if not self.enabled:
            data.ctrl[self.motor_ids] = 0.
            self.status = "Off"
            return
        now = data.time
        if self.last_time is not None and now < self.last_time:
            self.reset()
        elapsed = INTERVAL if self.last_time is None else now-self.last_time
        if elapsed < INTERVAL - 1e-9:
            return
        self.last_time = now

        touching, points = self.contacts(model, data, soil_support)
        if touching or self.last_contact is None:
            self.last_contact = now
        airborne = not touching and now-self.last_contact >= .043

        if airborne and navigator is not None:
            orientation = navigator.rotation
            omega = navigator.gyro
            velocity = navigator.velocity[:2]
        else:
            mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, self.chassis, self.motion, 0)
            omega = orientation.T @ self.motion[:3]
            velocity = self.motion[3:5]
        if self.velocity is not None:
            measured = np.clip((velocity-self.velocity)/elapsed, -10., 10.)
            self.acceleration += (1.-math.exp(-elapsed/.14))*(measured-self.acceleration)
        self.velocity = velocity.copy()
        up_body = orientation.T @ target if airborne and target is not None else orientation[2]
        tilt = math.atan2(math.hypot(up_body[0], up_body[1]), up_body[2])
        axis = np.array([-up_body[1], up_body[0]])
        length = np.linalg.norm(axis)
        axis /= max(length, 1e-8)
        increasing = max(0., -float(axis @ omega[:2]))
        error = axis * min(tilt, 1.18)
        rate = data.qvel[self.dofs]
        self.momentum_fraction = min(1., float(np.max(np.abs(rate)))/MAX_ROTOR_SPEED)
        rotor_torque = np.zeros(2)
        self.status = "Standby"

        if airborne and (tilt > .052 or np.linalg.norm(omega[:2]) > .10):
            # The wheel motor receives the opposite of the desired chassis torque.
            rotor_torque = (-np.array([36., 46.])*error + np.array([12., 19.])*omega[:2])*self.scale**3
            self.status = "Airborne"
        elif touching:
            predicted = tilt + .22*min(increasing, 1.5)
            slope_risk = float(np.clip((tilt-math.radians(17.))/math.radians(23.), 0., 1.))
            risk = float(np.clip((predicted-math.radians(23.))/math.radians(19.), 0., 1.))
            # On nearly level ground, a wheel can momentarily unload during
            # ordinary suspension motion. Treat the smaller hull as a warning
            # only when measured attitude or tip rate also indicates risk.
            use_support_hull = predicted > math.radians(13.) or increasing > .38
            if len(points) >= 3 and use_support_hull:
                com = data.subtree_com[self.chassis]
                height = max(.05, com[2] - np.mean([p[2] for p in points]))
                projected = com[:2] - height*self.acceleration/max(abs(model.opt.gravity[2]), 1.)
                margin = support_margin([p[:2] for p in points], projected)
                if margin is not None:
                    risk = max(risk, float(np.clip((.14*self.scale-margin)/(.24*self.scale), 0., 1.)))
            if up_body[2] > 0. and tilt > math.radians(7.) and (slope_risk > .02 or risk > .07):
                # A proportional term gives the chassis a brief uphill bias even at rest.
                # The derivative adds torque while tipping and eases it while recovering.
                hold = 10.*max(slope_risk, .35*risk)
                correction = float(np.clip(hold - 22.*risk*(axis @ omega[:2]), 0., 20.))
                rotor_torque = -axis*correction*self.scale**3
                self.status = "Body correction" if increasing > .14 else "Slope assist"
            elif len(points) >= 3 and tilt < .27 and np.linalg.norm(omega[:2]) < .23:
                rotor_torque = -np.clip(.15*rate, -1.3, 1.3)*self.scale**3
                if self.momentum_fraction > .035:
                    self.status = "Unloading"

        # Limit the impulse, speed and power without assigning a body torque or
        # changing the free joint state.
        power_limit = MOTOR_POWER*self.scale**3/np.maximum(1., np.abs(rate))
        torque_limit = np.minimum(self.rated_torque, power_limit)
        torque = np.clip(rotor_torque, -torque_limit, torque_limit)
        momentum_guard = ROTOR_INERTIA*self.scale**4
        low = -np.maximum(0., MAX_ROTOR_SPEED + rate)*momentum_guard/INTERVAL
        high = np.maximum(0., MAX_ROTOR_SPEED - rate)*momentum_guard/INTERVAL
        applied = np.clip(torque, low, high)
        data.ctrl[self.motor_ids] = applied
        self.requested_body_torque[:] = -rotor_torque
        reasons = []
        for index in range(len(AXES)):
            if abs(applied[index] - torque[index]) > 1e-6:
                reasons.append("speed")
            elif abs(torque[index] - rotor_torque[index]) > 1e-6:
                reasons.append("power" if power_limit[index] < self.rated_torque else "torque")
            else:
                reasons.append(None)
        self.limited_by = tuple(reasons)
        if "speed" in self.limited_by or (self.status == "Airborne" and self.momentum_fraction >= .96):
            self.status = "Momentum limit"
