"""Short-lived landing map built only from noisy scanner returns and onboard odometry."""
from collections import deque
import math

from flight_research import Instruments, InertialFilter
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from survey_scan import OnboardLidar, PERIOD


class GroundCloud:
    """Local plane interpolation with bounded gaps and a roughness veto."""

    def __init__(self, points):
        self.points = points
        self.tree = cKDTree(points[:, :2])
        self.support = None

    def estimate_support(self, origin):
        """Bridge only the scanner's central gap with a measured support plane."""
        # Sample across the footprint rather than letting dense vertical
        # wall returns dominate the fit. Limit the work per sweep.
        points = self.points[self.tree.query_ball_point(origin[:2], 4.5)] - origin
        points = points[points[:, 2] < -.18]
        if len(points) < 30:
            return
        rng = np.random.default_rng(128)
        if len(points) > 500:
            points = points[rng.choice(len(points), 500, replace=False)]
        samples = points[rng.integers(len(points), size=(96, 3))]
        normals = np.cross(samples[:, 1]-samples[:, 0], samples[:, 2]-samples[:, 0])
        good = (abs(normals[:, 2]) > .35) & (abs(normals[:, 2]) > .7*np.linalg.norm(normals, axis=1))
        normals = normals[good]
        if not len(normals):
            return
        normals /= normals[:, 2:3]
        intercept = np.sum(samples[good, 0]*normals, axis=1)
        errors = abs(points @ normals.T - intercept)
        best = np.argmax(np.sum(errors < .065, axis=0))
        inliers = points[errors[:, best] < .065]
        if len(inliers) < max(25, .38*len(points)):
            return
        # Require measurements around the gap, not a plane on one side of a ledge.
        angles = np.sort(np.arctan2(inliers[:, 1], inliers[:, 0]))
        if np.diff(angles, append=angles[0]+2*math.pi).max() > math.pi*.95:
            return
        a = np.column_stack((inliers[:, :2], np.ones(len(inliers))))
        plane = np.linalg.lstsq(a, inliers[:, 2], rcond=None)[0]
        self.support = origin.copy(), plane

    def heights(self, xy):
        h = self.local_heights(xy)
        if self.support is not None:
            origin, plane = self.support
            delta = xy-origin[:2]
            near = np.linalg.norm(delta, axis=-1) < 2.1
            fill = near & ~np.isfinite(h)
            h[fill] = origin[2] + plane[2] + delta[fill] @ plane[:2]
        return h

    def local_heights(self, xy):
        result = np.full(xy.shape[:-1], np.nan)
        if len(self.points) < 12:
            return result
        query = xy.reshape(-1, 2)
        dist, ids = self.tree.query(query, k=12)
        # Avoid bridging a cliff or extrapolating a plane far beyond measured rays.
        ok = (dist[:, 0] < 1.15) & (dist[:, -1] < 2.0)
        if not ok.any():
            return result
        pts = self.points[ids[ok]]
        delta = pts[:, :, :2] - query[ok, None, :]
        a = np.concatenate((delta, np.ones_like(delta[:, :, :1])), axis=2)
        at = a.transpose(0, 2, 1)
        z = pts[:, :, 2:]
        fit = np.linalg.solve(at @ a + np.diag([.001, .001, 1e-8]), at @ z)
        residual = np.sqrt(np.mean((a @ fit-z)**2, axis=(1, 2)))
        valid = (residual < .10) & (np.linalg.norm(fit[:, :2, 0], axis=1) < 2.)
        result.ravel()[np.flatnonzero(ok)[valid]] = fit[valid, 2, 0]
        return result


def flight_paths(times, origin, velocity, rotation, gyro, gravity, wheels, radii,
                 thrust, angular_accel, suspension):
    """Short thrust commitment followed by coast, including three-axis rotation."""
    # Model decaying acceleration as commands are re-evaluated every 20 ms.
    t = times[:, None]
    tau = .065
    integral = tau*(t-tau*(1.-np.exp(-t/tau)))
    rotvec = t*gyro + integral*angular_accel
    attitudes = rotation @ Rotation.from_rotvec(rotvec).as_matrix()
    centers = origin + t*velocity
    centers[:, 2] -= .5*gravity*times**2
    if thrust:
        dt = times[1]-times[0]
        accel = attitudes[:, :, 2] * (thrust*np.exp(-t/tau))
        dv = np.cumsum((accel[1:]+accel[:-1])*(dt*.5), axis=0)
        centers[1:] += dt*(np.cumsum(dv, axis=0)-.5*dv)
    local = np.broadcast_to(wheels, (len(t), 4, 3)).copy()
    if suspension is not None:
        travel, rate, k, damping, limits = suspension
        # Analytic damped spring response, including the critical damping limit.
        root = np.sqrt((.25*damping**2-k).astype(complex))
        a, b = -.5*damping+root, -.5*damping-root
        basis = np.where(abs(root) > 1e-6, (np.exp(a*t)-np.exp(b*t))/
                         np.where(abs(root) > 1e-6, 2*root, 1.), t*np.exp(a*t))
        shift = (travel*np.exp(b*t)+(rate-b*travel)*basis).real
        local[:, :, 2] += np.clip(shift, limits[:, 0], limits[:, 1])
    paths = centers[:, None, :] + local @ attitudes.transpose(0, 2, 1)
    paths[:, :, 2] -= radii
    return paths, centers, attitudes


def forecast(cloud, origin, velocity, rotation, gyro, wheels, radii, gravity,
             thrust=0., angular_accel=None, suspension=None):
    """Return FL/FR/RL/RR time to first crossing and a common landing normal."""
    dt = min(.04, .35/max(1., np.linalg.norm(velocity[:2])))
    times = np.linspace(0., 2.5, math.ceil(2.5/dt)+1)
    if angular_accel is None:
        angular_accel = np.zeros(3)
    paths, centers, attitudes = flight_paths(times, origin, velocity, rotation, gyro, gravity,
                                            wheels, radii, thrust, angular_accel, suspension)
    terrain = cloud.heights(paths[:, :, :2])
    gap = paths[:, :, 2] - terrain
    eta = np.full(4, np.nan)
    for wheel in range(4):
        g = gap[:, wheel]
        if g[0] <= 0:
            eta[wheel] = 0.
            continue
        hits = np.flatnonzero((g[:-1] > 0.) & (g[1:] <= 0.))
        if len(hits):
            i = hits[0]
            eta[wheel] = times[i] + (times[i+1]-times[i])*g[i]/(g[i]-g[i+1])
    if not np.isfinite(eta).any():
        return eta, None

    # Fit one simultaneous footprint at first impact. Fitting the four
    # different crossing positions together would distort slopes at speed.
    first = np.nanmin(eta)
    index = int(np.argmin(abs(times-first)))
    contact = np.array([np.interp(first, times, axis) for axis in centers.T])
    attitude = attitudes[index]
    yaw = math.atan2(attitude[1, 0], attitude[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    offsets = wheels[:, :2] @ np.array([[c, s], [-s, c]])
    heights = cloud.heights(contact[:2]+offsets)
    if not np.isfinite(heights).all():
        return eta, None
    offsets -= np.mean(offsets, axis=0)
    dz = heights - np.mean(heights)
    slope = np.linalg.lstsq(offsets, dz, rcond=None)[0]
    if max(abs(offsets @ slope-dz)) > .12 or np.linalg.norm(slope) > math.sqrt(3.):
        return eta, None
    normal = np.array([-slope[0], -slope[1], 1.])
    return eta, normal/np.linalg.norm(normal)


class Navigator:
    def __init__(self, drive, wheel_ids, options):
        self.options = options
        # Calibrate once in the nominal build pose, before settling the suspension.
        d = drive.data
        local = (d.geom_xpos[wheel_ids]-drive.position) @ drive.orientation
        order = np.lexsort((-local[:, 1], -np.sign(local[:, 0])))
        self.wheels = local[order]
        self.radii = drive.model.geom_size[wheel_ids, 0][order]
        self.com = drive.orientation.T @ (d.subtree_com[drive.chassis]-drive.position)
        self.gravity = abs(drive.model.opt.gravity[2])
        model = drive.model
        names = [model.geom(wheel_ids[i]).name.replace("tire_", "suspension_") for i in order]
        ids = [model.joint(name).id for name in names]
        self.joints = model.jnt_qposadr[ids]
        mass = model.body_subtreemass[model.jnt_bodyid[ids]]
        self.k = model.jnt_stiffness[ids]/mass
        self.damping = model.dof_damping[model.jnt_dofadr[ids]]/mass
        self.limits = model.jnt_range[ids]
        self.lidar = None
        self.reset()

    def reset(self):
        self.filter = InertialFilter(self.gravity)
        self.instruments = Instruments(self.options.seed, self.joints)
        self.travel = np.zeros(4)
        self.travel_rate = np.zeros(4)
        self.alpha = np.zeros(3)
        self.rng = np.random.default_rng(self.options.seed+1)
        self.clear_map()

    def clear_map(self):
        self.pending = deque()
        self.sigma = math.inf
        self.next_sweep = 0.
        self.frames = deque(maxlen=20)
        self.cloud = None
        self.eta = np.full(4, np.nan)
        self.state = "ACQUIRING"

    def integrate(self, data, dt):
        gyro, accel, speed, travel = self.instruments.read(data, dt)
        prev = self.filter.gyro
        self.filter.step(gyro, accel, speed, dt)
        self.alpha += .08*(np.clip((self.filter.gyro-prev)/dt, -40., 40.)-self.alpha)
        if travel is not None:
            self.travel_rate += .45*((travel-self.travel)/.02-self.travel_rate)
            self.travel = travel

    @property
    def rotation(self):
        return self.filter.rotation

    @property
    def origin(self):
        return self.filter.origin

    @property
    def velocity(self):
        return self.filter.velocity

    @property
    def gyro(self):
        return self.filter.gyro

    def observe(self, drive):
        now = drive.data.time
        if now >= self.next_sweep:
            if self.lidar is None:
                self.lidar = OnboardLidar(drive)
            self.next_sweep = now+PERIOD
            _, rays, keep, ranges = self.lidar.measure(drive, self.rng)
            local = rays[keep]*ranges[:, None] + self.lidar.lever(drive)
            points = local @ self.rotation.T
            mask = (points[:, 2] < -.12) & (self.rng.random(len(points)) > .035)
            # Register at acquisition time, deliver later. Never transform a delayed
            # scan with the current pose.
            if self.cloud is None:
                self.cloud = GroundCloud(np.empty((0, 3)))
            self.pending.append((now+self.options.scan_latency, self.origin+points[mask]))
        if self.pending and self.pending[0][0] <= now:
            self.frames.append(self.pending.popleft()[1])
            points = np.concatenate(self.frames)
            self.cloud = GroundCloud(points)
            self.cloud.estimate_support(self.origin)
            if self.state not in ("PATCH", "UNKNOWN / LEVEL", "LEVEL ONLY"):
                self.state = "TRACKING" if len(points) >= 12 else "NO RETURNS"

    def clearance(self):
        if self.cloud is None or not self.filter.ready:
            return -math.inf
        xyz = self.origin + self.wheels @ self.rotation.T + self.travel[:, None]*self.rotation[:, 2]
        gap = xyz[:, 2] - self.radii - self.cloud.heights(xyz[:, :2])
        if not np.isfinite(gap).all() or self.filter.age > .16:
            self.state = "CLEARANCE UNKNOWN"
            return -math.inf
        return float(min(gap))

    def predict(self, forces, arms, inertia, mass):
        torque = forces @ np.column_stack((arms[:, 1], -arms[:, 0]))
        alpha = self.alpha.copy()
        alpha[:2] = .65*torque/inertia + .35*alpha[:2]
        suspension = (self.travel, self.travel_rate, self.k, self.damping, self.limits)
        self.eta, normal = forecast(self.cloud, self.origin, self.velocity, self.rotation,
                                    self.gyro, self.wheels, self.radii, self.gravity,
                                    forces.sum()/mass, alpha, suspension)
        # Local registration uncertainty, excluding common global translation drift.
        t = np.nanmin(self.eta) if np.isfinite(self.eta).any() else 2.5
        P = self.filter.P
        self.sigma = math.sqrt(.035**2 + t*t*np.trace(P[3:6, 3:6])
                               + (1+t*np.linalg.norm(self.velocity))**2*np.trace(P[6:9, 6:9]))
        if self.filter.age > .16 or self.sigma > .45 or np.isfinite(self.eta).sum() < 2:
            normal = None
        self.state = "PATCH" if normal is not None else "UNKNOWN / LEVEL"
        return normal


    @property
    def timing(self):
        return " ".join(f"{name} {t:.2f}" if np.isfinite(t) else f"{name} --"
                        for name, t in zip(("FL", "FR", "RL", "RR"), self.eta))
