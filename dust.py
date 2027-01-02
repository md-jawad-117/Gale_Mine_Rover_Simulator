"""A small wheel-ground dust effect for the surface drive."""

from collections import deque

import mujoco as mj
import numpy as np


class WheelDust:
    def __init__(self):
        self.particles = deque(maxlen=112)
        self.rng = np.random.default_rng(189)
        self.last_time = -1.
        self.model = None
        self.axes = np.eye(3).ravel()

    def draw(self, drive, scene):
        data, model = drive.data, drive.model
        now = data.time
        if model is not self.model or now < self.last_time or drive.underground:
            self.particles.clear()
            self.model = model
            self.last_time = now
        if drive.underground:
            return
        elapsed = now-self.last_time
        if elapsed >= .036:
            self.last_time = now
            velocity = np.empty(6)
            mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_BODY, drive.chassis, velocity, 0)
            speed = np.linalg.norm(velocity[3:5])
            slip = drive.soil_info[1] if drive.soil_info else 0.
            if speed > .4 or slip > .20:
                touching = set(drive.active_soil)
                for contact in data.contact:
                    touching.update(contact.geom)
                for wheel, _contact, _affinity in drive.soil_wheels:
                    _name, geom, _motor, _joint, _sign, radius, _width = wheel
                    if geom not in touching:
                        continue
                    point = data.geom_xpos[geom].copy()
                    point[2] -= .91*radius
                    point[:2] -= .20*radius*drive.orientation[:2, 0]
                    drift = np.array([-.17*velocity[3], -.17*velocity[4], .30+.14*min(speed, 6.)])
                    drift += self.rng.uniform(-.14, .14, 3)
                    self.particles.append((now, point, drift, self.rng.uniform(.065, .14), .42+.30*slip))
        for birth, point, drift, base, life in self.particles:
            age = now-birth
            if not 0 <= age < life or scene.ngeom >= scene.maxgeom:
                continue
            radius = base + age*.43
            alpha = .20*(1-age/life)**2
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ELLIPSOID,
                            np.array([radius, radius, .61*radius]), point + age*drift,
                            self.axes, np.array([.68, .49, .32, alpha], dtype=np.float32))
            geom.transparent = 1
            geom.shininess = geom.specular = 0.
            scene.ngeom += 1
