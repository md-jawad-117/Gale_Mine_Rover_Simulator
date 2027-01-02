"""Experimental flight instrumentation, configurable independently of gas capacity."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class FlightOptions:
    seed: int = 843
    unlimited: bool = False
    delayed: bool = False
    predictive: bool = True
    scan_latency: float = .035
    valve_delay: float = .012
    valve_tau: float = .018
    minimum_on: float = .010


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


# Four independent line-of-sight channels in a downward Janus arrangement.
BEAMS = np.array([[.6, 0, -.8], [-.6, 0, -.8], [0, .6, -.8], [0, -.6, -.8]])
INVERSE = np.linalg.pinv(BEAMS)


class Instruments:
    """Sensor simulation boundary. Only the noisy packets leave this adapter."""

    def __init__(self, seed, joints):
        self.rng = np.random.default_rng(seed)
        self.joints = joints
        self.bias = self.rng.normal(size=6)*.0006
        self.bias[3:] *= 30.
        self.next = 0.
        self.elapsed = 0.

    def read(self, data, dt):
        noise = self.rng.normal
        self.bias += noise(size=6)*math.sqrt(dt)*np.repeat([.00005, .001], 3)
        gyro = data.sensor("rover_gyro3").data + self.bias[:3] + noise(0, .001, 3)
        acc = data.sensor("rover_acc3").data + self.bias[3:] + noise(0, .045, 3)
        doppler = encoders = None
        if self.elapsed >= self.next:
            self.next += .02
            if self.rng.random() > .035:
                los = BEAMS @ data.sensor("rover_speed3").data + noise(0, .035, 4)
                doppler = INVERSE @ los
            encoders = data.qpos[self.joints] + noise(0, .0008, 4)
        self.elapsed += dt
        return gyro, acc, doppler, encoders


class InertialFilter:
    """Right-error EKF. State errors are position, velocity, rotation and accel bias."""

    def __init__(self, gravity):
        self.g = gravity
        self.origin = np.zeros(3)
        self.velocity = np.zeros(3)
        self.rotation = np.eye(3)
        self.gyro = np.zeros(3)
        self.zero = np.zeros(3)
        self.bias = np.zeros(3)
        self.P = np.diag(np.repeat([.001, 3., .006, .025], 3)**2)
        self.lateral = 0.
        self.ready = False
        self.age = 0.

    def correct(self, innovation, H, sigma):
        S = H @ self.P @ H.T + np.eye(3)*sigma**2
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ innovation
        self.origin += dx[:3]
        self.velocity += dx[3:6]
        self.rotation = self.rotation @ Rotation.from_rotvec(dx[6:9]).as_matrix()
        self.bias += dx[9:]
        A = np.eye(12)-K @ H
        self.P = A @ self.P @ A.T + sigma**2*(K @ K.T)

    def step(self, gyro, accel, speed, dt):
        self.age += dt
        self.gyro = gyro-self.zero
        if speed is not None:
            self.age = 0.
            if not self.ready:
                self.velocity = self.rotation @ speed
                self.ready = True
            v = self.rotation.T @ self.velocity
            # An unmeasured impulse (including a scripted launch) must not be
            # mistaken for a huge attitude or accelerometer bias correction.
            if np.linalg.norm(speed-v) > 1.:
                self.P[3:6, :] = 0.
                self.P[:, 3:6] = 0.
                self.P[3:6, 3:6] = np.eye(3)*4.
            H = np.zeros((3, 12))
            H[:, 3:6] = self.rotation.T
            H[:, 6:9] = skew(v)
            self.correct(speed-v, H, .045)
            if (speed @ speed < .12**2 and gyro @ gyro < .07**2
                    and abs(np.linalg.norm(accel)-self.g) < .035*self.g):
                self.zero += .025*(gyro-self.zero)
                gravity = self.g*self.rotation[2]
                H.fill(0.)
                H[:, 6:9] = skew(gravity)
                H[:, 9:] = np.eye(3)
                self.correct(accel-self.bias-gravity, H, .08)
        specific = accel-self.bias
        # Body lateral acceleration with the gravity component removed.
        ay = specific[1]-self.g*self.rotation[2, 1]
        self.lateral += (1.-math.exp(-dt/.055))*(np.clip(ay, -4*self.g, 4*self.g)-self.lateral)
        acc = self.rotation @ specific
        acc[2] -= self.g
        F = np.eye(12)
        F[:3, 3:6] = dt*np.eye(3)
        F[3:6, 6:9] = -dt*self.rotation @ skew(specific)
        F[3:6, 9:] = -dt*self.rotation
        F[6:9, 6:9] -= dt*skew(self.gyro)
        self.P = F @ self.P @ F.T
        self.P.flat[::13] += dt*np.repeat([1e-9, .0025, 2e-7, 1e-6], 3)
        self.origin += dt*(self.velocity + .5*dt*acc)
        self.velocity += dt*acc
        self.rotation = self.rotation @ Rotation.from_rotvec(dt*self.gyro).as_matrix()


class Valves:
    """Time delay, minimum on-time and first-order spool response per nozzle."""
    def __init__(self, options):
        self.opt = options
        self.clear()

    def clear(self):
        self.pipeline = deque()
        self.output = np.zeros(4)
        self.held = np.zeros(4)
        self.until = np.zeros(4)

    def step(self, request, now, dt):
        if not self.opt.delayed:
            self.output[:] = request
            return self.output
        self.pipeline.append((now+self.opt.valve_delay, request.copy()))
        while self.pipeline and self.pipeline[0][0] <= now+1e-9:
            _, cmd = self.pipeline.popleft()
            opened = (self.held == 0.) & (cmd > 0.)
            self.until[opened] = now+self.opt.minimum_on
            change = (cmd > 0.) | (now >= self.until-1e-9)
            self.held[change] = cmd[change]
        self.output += (1.-math.exp(-dt/self.opt.valve_tau))*(self.held-self.output)
        self.output[self.output < .0001] = 0.
        return self.output


def allocate(torque, com, span, corners, total_limit, jet_limit, unlimited):
    """Vectorized minimum-lift force allocation for a set of torque candidates."""
    arms = np.column_stack((-torque[:, 1], torque[:, 0]))
    room = np.maximum(span-np.sign(arms)*com[:2], .001)
    force = np.max(abs(arms)/room, axis=1)
    offset = np.clip((com[:2]+arms/np.maximum(force[:, None], 1e-9))/span, -1., 1.)
    shares = np.prod((1.+corners*offset[:, None, :])*.5, axis=2)
    if not unlimited:
        force = np.minimum(force, np.minimum(total_limit, jet_limit/shares.max(axis=1)))
    return shares*force[:, None]


def choose_command(gas, error, rates, com, corners):
    """Finite-set receding-horizon optimization over pulse and braking commands."""
    nominal = 36.*error - 12.*rates
    def mix(accel):
        return allocate(accel*gas.inertia, com, gas.half_span, corners,
                        gas.total_limit, gas.jet_limit, gas.options.unlimited)
    if not gas.perception or not gas.options.predictive:
        return mix(nominal[None, :])[0]
    eta = gas.navigator.eta
    horizon = np.clip(np.nanmin(eta), .08, .48) if np.isfinite(eta).any() else .32
    # Vary each axis separately. Every candidate is feasible at allocation.
    gains = np.array([[i, j] for i in (0., .55, 1., 1.5) for j in (0., .55, 1., 1.5)])
    commands = mix(np.vstack((gains*nominal, -rates/horizon, 2*(error-horizon*rates)/horizon**2)))
    arms = gas.half_span*corners-com[:2]
    A = np.column_stack((arms[:, 1], -arms[:, 0]))/gas.inertia
    e = np.broadcast_to(error, (len(commands), 2)).copy()
    w = np.broadcast_to(rates, e.shape).copy()
    actual = np.broadcast_to(gas.valves.output, commands.shape).copy()
    cost = np.zeros(len(commands))
    dt = horizon/8
    for i in range(8):
        # First pulse followed by feedback braking in the remaining horizon.
        u = commands if i < 2 else mix(36.*e-12.*w)
        if gas.options.delayed:
            lag = gas.options.valve_tau + gas.options.valve_delay
            actual += (1.-math.exp(-dt/lag))*(u-actual)
        else:
            actual = u
        acc = actual @ A
        e -= dt*w + .5*dt**2*acc
        w += dt*acc
        cost += dt*np.sum(e**2 + .013*w**2, axis=1)
    cost += np.sum(2.*e**2 + .038*w**2, axis=1)
    cost += .00015*np.sum(((commands-gas.valves.output)/gas.total_limit)**2, axis=1)
    return commands[np.argmin(cost)]

