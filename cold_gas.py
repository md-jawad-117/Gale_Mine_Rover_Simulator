"""Independent airborne leveling and grounded rollover recovery."""

import math

import mujoco as mj
import numpy as np

from landing_perception import Navigator
from flight_research import FlightOptions, Valves, choose_command


CORNERS = np.array([(1., 1.), (1., -1.), (-1., 1.), (-1., -1.)])
NOZZLE_SPAN = np.array([.43, .46])
UP = np.array([0., 0., 1.])


def add_nozzles(spec, chassis, scale):
    """Place four small vertical jets at the corners of the lower hull."""
    hull = spec.body(chassis)
    for index, (x, y) in enumerate(CORNERS):
        name = f"cold_gas_{index}"
        position = scale*np.array([NOZZLE_SPAN[0]*x, NOZZLE_SPAN[1]*y, -.13])
        hull.add_site(name=name, pos=position, size=[.003*scale, 0., 0.], rgba=[0., 0., 0., 0.])
        visual = dict(mass=0., contype=0, conaffinity=0)
        hull.add_geom(name=name+"_mount", type=mj.mjtGeom.mjGEOM_BOX,
                      pos=position + scale*np.array([0., -.08*y, .145]),
                      size=scale*np.array([.071, .125, .048]), rgba=[.25, .32, .37, 1.], **visual)
        # A second outlet on each mount vents upward to press the lifting
        # side down. The lower flight outlet cannot supply negative thrust.
        upper = position + scale*np.array([0., 0., .205])
        hull.add_site(name=name+"_upper", pos=upper, size=[.003*scale, 0., 0.], rgba=[0.]*4)
        hull.add_geom(name=name+"_upper_rim", type=mj.mjtGeom.mjGEOM_CYLINDER,
                      pos=upper-[0., 0., .009*scale], size=scale*np.array([.060, .009, 0.]),
                      rgba=[.92, .57, .16, 1.], **visual)
        hull.add_geom(name=name+"_upper_exit", type=mj.mjtGeom.mjGEOM_CYLINDER,
                      pos=upper, size=scale*np.array([.042, .002, 0.]),
                      rgba=[.08, .11, .15, 1.], **visual)
        for suffix, height, radius, half_height, color in (
            ("body", .091, .060, .058, [.92, .57, .16, 1.]),
            ("collar", .032, .066, .018, [.72, .80, .85, 1.]),
            ("exit", .010, .046, .010, [.08, .11, .15, 1.]),
        ):
            hull.add_geom(name=name+"_"+suffix, type=mj.mjtGeom.mjGEOM_CYLINDER,
                          pos=position + [0., 0., height*scale],
                          size=np.array([radius, half_height, 0.])*scale, rgba=color, **visual)


def landing_normal(height, position, velocity, gravity, scale, footprint=None):
    """Intersect the flight path with the mean support height of the four tires."""
    x, y, z = position
    vx, vy, vz = velocity
    if footprint is None:
        footprint = CORNERS * (.65*scale)

    def patch(t):
        px, py = x+vx*t, y+vy*t
        return [height(px+dx, py+dy) for dx, dy in footprint]

    def crossing(t, heights):
        return None not in heights and z+vz*t-.5*gravity*t*t <= sum(heights)/len(heights)

    # At the maximum driving speed, sample at most half a metre apart.
    dt = min(.05, .5/max(1., math.hypot(vx, vy)))
    for step in range(1, math.ceil(2.5/dt)+1):
        hi = min(2.5, step*dt)
        heights = patch(hi)
        if not crossing(hi, heights):
            continue
        lo = (step-1)*dt
        for _ in range(5):
            mid = (lo+hi)/2
            samples = patch(mid)
            if crossing(mid, samples):
                hi, heights = mid, samples
            else:
                lo = mid

        # Let the axles straddle a rounded crest, but reject a sharp drop or
        # a twisted patch that cannot support the four tires on one plane.
        center = height(x+vx*hi, y+vy*hi)
        mean = np.mean(heights)
        if center is None or abs(center-mean) > .20*scale:
            return UP
        offsets = footprint - footprint.mean(axis=0)
        gradient, _, rank, _ = np.linalg.lstsq(offsets, heights-mean, rcond=None)
        if rank < 2 or max(abs(heights-mean-offsets @ gradient)) > .12*scale:
            return UP
        gradient *= min(1., math.tan(math.radians(60))/max(1e-8, np.linalg.norm(gradient)))
        normal = np.array([-gradient[0], -gradient[1], 1.])
        return normal / np.linalg.norm(normal)
    return UP


class ColdGasRecovery:
    """Use mutually exclusive ground and flight outlets on four corner mounts."""

    def __init__(self, drive, scale, enabled=True, perception=False, options=None):
        self.options = options or FlightOptions()
        self.valves = Valves(self.options)
        self.command = np.zeros(4)
        self.perception = perception
        self.enabled = enabled
        model = drive.model
        self.chassis = drive.chassis
        self.nozzles = [model.site(f"rover_cold_gas_{i}").id for i in range(4)]
        self.upper = [model.site(f"rover_cold_gas_{i}_upper").id for i in range(4)]
        self.ground_enabled = drive.ground_assist
        self.wheels = sorted(drive.stability.wheels)
        self.navigator = Navigator(drive, self.wheels, self.options)
        self.scale = scale
        self.half_span = scale*NOZZLE_SPAN
        mass = model.body_subtreemass[self.chassis]
        weight = mass*abs(model.opt.gravity[2])
        self.mass = mass
        self.jet_limit = .36*weight
        self.total_limit = .60*weight
        # Approximate squared radii of gyration for the two chassis axes.
        self.inertia = mass*scale**2*np.array([.26, .22])
        self.plumes = {}
        self.thrust = np.zeros(4)
        self.motion = np.empty(6)
        self.wrench = np.zeros(6)
        self.reset()

    def set_perception(self, enabled):
        if self.perception != enabled:
            armed = self.target is not None
            self.perception = enabled
            self.reset()
            if armed:
                self.target = UP.copy()

    def set_enabled(self, enabled):
        self.enabled = enabled
        self.reset()

    def set_ground(self, enabled):
        self.ground_enabled = enabled
        self.stop_ground()

    def stop_ground(self):
        if self.ground_side:
            self.cutoff()
            self.thrust.fill(0.)
            self.wrench.fill(0.)
        self.ground_side = 0
        self.risk_time = 0.
        self.risk_side = 0

    def reset(self):
        self.ground_side = self.risk_side = 0
        self.risk_time = 0.
        self.ground_ready = 0.
        self.margin = math.inf
        self.navigator.clear_map()
        self.cutoff()
        self.plumes.clear()
        self.target = None
        self.next_scan = 0.
        self.thrust.fill(0.)
        self.wrench.fill(0.)

    @property
    def firing(self):
        return bool(self.thrust.any())

    @property
    def status(self):
        if not self.enabled:
            return "Cold gas OFF [X]"
        mode = "LIDAR+IMU " + self.navigator.state if self.perception else "SIM MAP"
        control = "MPC" if self.perception and self.options.predictive else "PD"
        force = "FREE" if self.options.unlimited else "CAPPED"
        response = "LAG" if self.options.delayed else "INSTANT"
        settings = f"{control} {force} {response}"
        guard = "ROLL ON" if self.ground_enabled else "ROLL OFF"
        if self.ground_side:
            side = "LEFT" if self.ground_side > 0 else "RIGHT"
            return f"ROLL ASSIST [Z] | {side} DOWN {self.thrust.sum():.0f} N"
        if self.target is None:
            return f"Cold gas STANDBY | {mode}\n{settings} | {guard} [Z]"
        slope = math.degrees(math.atan2(math.hypot(*self.target[:2]), self.target[2]))
        jets = " ".join(f"{name} {f:.0f}" for name, f in zip(("FL","FR","RL","RR"), self.thrust))
        timing = "\nImpact (s) " + self.navigator.timing if self.perception else ""
        return f"{mode} {slope:.0f} deg\n{settings} | {jets} N{timing}"

    def cutoff(self):
        self.valves.clear()
        self.command.fill(0.)
        self.next_control = 0.

    def ground_update(self, drive):
        """Positive roll raises the left (+Y) side. Only press that side down."""
        nav = self.navigator
        up = nav.rotation[2]
        loads = drive.wheel_loads.normal  # FL FR RL RR, filtered vertical loads
        weight = self.mass*nav.gravity
        total = float(loads.sum())
        if total < .15*weight or up[2] < .12 or abs(up[0]) > .65:
            self.stop_ground()
            return self.wrench

        roll = math.atan2(up[1], up[2])
        side = 1 if roll > 0. else -1
        rate = side*nav.gyro[0]
        angle = abs(roll)
        transfer = side*((loads[1]+loads[3])-(loads[0]+loads[2]))/total
        # Project the COM and the outward inertial load about the loaded tire
        # line. A negative margin means the resultant passes outside that line.
        loaded = nav.wheels[:, 1]*side < 0.
        track = abs(nav.wheels[loaded, 1].mean()-nav.com[1])
        h = nav.com[2] - (nav.wheels[loaded, 2]+nav.travel[loaded]-nav.radii[loaded]).mean()
        tilt = min(math.pi/2, angle+.28*max(0., rate))
        c, s = math.cos(tilt), math.sin(tilt)
        outward = max(0., side*nav.filter.lateral/nav.gravity)
        self.margin = track*c-h*s-outward*(h*c+track*s)
        # Confirm sustained load transfer and outward rotation. Require both
        # tires on the loaded side to carry weight, not just a single impact.
        supported = min(loads[loaded]) > .035*weight
        danger = (self.margin < .18*track or tilt > math.radians(32.) or
                  (transfer > .82 and tilt > math.radians(17.)))
        if self.ground_side:
            if (side != self.ground_side or rate <= .015 or transfer < .32
                    or angle < math.radians(2.) or not supported):
                self.stop_ground()
                return self.wrench
        else:
            if not (supported and transfer > .60 and rate > .10
                    and angle > math.radians(4.) and danger):
                self.stop_ground()
                return self.wrench
            if side != self.risk_side:
                self.risk_side, self.risk_time = side, 0.
            self.risk_time += drive.model.opt.timestep
            if self.risk_time < .024:
                return self.wrench
            self.ground_side = side

        # Torque about the supported edge, scaled by the parallel-axis inertia.
        inertia = self.inertia[0] + self.mass*(track**2+h**2)
        lever = track+self.half_span[1]-side*nav.com[1]
        force = inertia*(4.*angle+5.*rate)/max(lever, .01)
        if not self.options.unlimited:
            force = min(force, self.total_limit, 2.*self.jet_limit)
        self.command[:] = np.where(CORNERS[:, 1] == side, .5*force, 0.)
        return self.apply_jets(drive, True)

    def update(self, drive):
        data, model = drive.data, drive.model
        now = data.time
        self.wrench.fill(0.)
        self.thrust.fill(0.)
        if not self.enabled:
            return self.wrench
        if self.perception:
            self.navigator.observe(drive)
        touching, supports = drive.stability.contacts(model, data, drive.soil_support)
        if touching:
            if self.target is not None:
                self.cutoff()
                self.ground_ready = now + .14
            if self.perception and self.target is not None:
                self.navigator.state = "CONTACT"
                self.navigator.eta.fill(np.nan)
            self.target = None
            self.next_scan = now
            if supports and self.ground_enabled and now >= self.ground_ready:
                return self.ground_update(drive)
            self.stop_ground()
            return self.wrench

        self.stop_ground()
        rotation = drive.orientation
        if self.perception:
            nav = self.navigator
            if now >= self.next_scan:
                self.next_scan = now + .02
                if self.target is None:
                    if nav.clearance() < drive.gas_height:
                        return self.wrench
                    self.target = UP.copy()
                arms = CORNERS*self.half_span-nav.com[:2]
                normal = nav.predict(self.valves.output, arms, self.inertia, self.mass)
                if not drive.landing or normal is None:
                    normal = UP
                if not drive.landing:
                    nav.state = "LEVEL ONLY"
                self.target += .30*(normal-self.target)
                self.target /= np.linalg.norm(self.target)
            control_rotation = nav.rotation
            omega = nav.gyro[:2]
            com = nav.com
        else:
            self.update_baseline(drive)
            control_rotation = rotation
            omega = (rotation.T @ self.motion[:3])[:2]
            com = rotation.T @ (data.subtree_com[self.chassis]-drive.position)
        if self.target is None:
            return self.wrench

        up = control_rotation.T @ self.target
        lean = math.hypot(*up[:2])
        angle = math.atan2(lean, up[2])
        if now >= self.next_control:
            self.next_control = now + (.02 if self.perception else 0.)
            if angle < math.radians(.7) and np.linalg.norm(omega) < .035:
                self.command.fill(0.)
            else:
                error = np.array([-up[1], up[0]]) * (angle/max(lean, 1e-8))
                if lean < 1e-8 and up[2] < 0.:
                    error[0] = math.pi
                self.command[:] = choose_command(self, error, omega, com, CORNERS)
                if self.command.sum() < .25:
                    self.command.fill(0.)
        return self.apply_jets(drive, False)

    def apply_jets(self, drive, ground):
        model, data, rotation = drive.model, drive.data, drive.orientation
        now = data.time
        thrust = self.thrust
        thrust[:] = self.valves.step(self.command, now, model.opt.timestep)
        if not self.options.unlimited and thrust.sum() > self.total_limit:
            thrust *= self.total_limit/thrust.sum()
            self.valves.output[:] = thrust
        if not thrust.any():
            return self.wrench
        direction = -1. if ground else 1.
        forces = direction*thrust[:, None]*rotation[:, 2]
        mouths = data.site_xpos[self.upper if ground else self.nozzles]
        lever_arms = mouths - data.xipos[self.chassis]
        self.wrench[:3] = forces.sum(axis=0)
        self.wrench[3:] = np.cross(lever_arms, forces).sum(axis=0)
        # Keep one live site view per corner, so even a short pulse follows
        # the outlet during its visual fade instead of leaving a trail.
        sites = self.upper if ground else self.nozzles
        for index in np.flatnonzero(thrust > .04*self.jet_limit):
            strength = min(1., thrust[index]/self.jet_limit)
            self.plumes[index] = (now, data.site_xpos[sites[index]], rotation, direction, strength)
        return self.wrench

    def update_baseline(self, drive):
        data, model = drive.data, drive.model
        now = data.time
        rotation = drive.orientation
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, self.chassis, self.motion, 0)
        if now >= self.next_scan:
            self.next_scan = now + .02
            centers = data.geom_xpos[self.wheels]
            radii, widths = model.geom_size[self.wheels, :2].T
            if self.target is None:
                # Cylinder support extent along world Z, including tilted tread edges.
                axis_z = np.abs(data.geom_xmat[self.wheels, 8])
                bottoms = centers[:, 2] - radii*np.sqrt(np.maximum(0., 1.-axis_z**2)) - widths*axis_z
                for (x, y, _), bottom in zip(centers, bottoms):
                    floor = drive.ground_height(x, y)
                    if floor is None or bottom-floor < drive.gas_height:
                        return
                self.target = UP.copy()
            if drive.landing:
                # Estimate wheel-bottom position for an upright chassis.
                base = drive.position.copy()
                base[2] += np.mean((centers-drive.position) @ rotation[:, 2] - radii)
                # Preserve wheelbase and track at the current heading even
                # when roll and pitch foreshorten the projected footprint.
                local = (centers-drive.position) @ rotation
                yaw = math.atan2(rotation[1, 0], rotation[0, 0])
                c, s = math.cos(yaw), math.sin(yaw)
                footprint = local[:, :2] @ np.array([[c, s], [-s, c]])
                normal = landing_normal(drive.ground_height, base, self.motion[3:],
                                        abs(model.opt.gravity[2]), self.scale, footprint)
                self.target += .30*(normal-self.target)
                self.target /= np.linalg.norm(self.target)

    def draw(self, scene, now):
        """Draw a short expanding jet with a bright base and a soft cutoff."""
        for index, (last, mouth, rotation, direction, strength) in list(self.plumes.items()):
            age = max(0., now-last)
            if age >= .065:
                del self.plumes[index]
                continue
            fade = (1.-age/.065)**2
            length = self.scale*(.36 + .38*math.sqrt(strength))
            opacity = (.64 + .30*strength)*fade
            # Thin adjacent slices approximate a translucent cone. The trailing
            # edge disappears gradually, without moving the nozzle origin.
            slices = 28
            step = length/slices
            for i in range(slices):
                if scene.ngeom >= scene.maxgeom:
                    return
                t = (i+.5)/slices
                radius = .035*self.scale + .20*length*t
                center = mouth - direction*rotation[:, 2]*(length*t)
                geom = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_CYLINDER,
                                np.array([radius, step*.5, 0.]), center, rotation.ravel(),
                                np.array([.96, .98, 1., opacity*(1.-t)**1.5], dtype=np.float32))
                geom.transparent = 1
                geom.emission = .55
                geom.shininess = geom.specular = 0.
                scene.ngeom += 1
