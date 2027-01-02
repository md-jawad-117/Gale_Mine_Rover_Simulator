"""Keyboard driving and a chase camera for the two standalone scenes."""

import json
from pathlib import Path
import math
import time

from cold_gas import ColdGasRecovery, add_nozzles
import geotech
import leveling
from return_home import ReturnHome
import glfw
import mujoco as mj
import numpy as np

from drive_presets import (DESTINATIONS, HOME, PORTAL_X, PORTAL_Y, PRESETS, SITE_RADIUS,
                           TUNNEL_FLOOR, resize_wheels, rover_size)
from soil import TREAD_SOIL, apply_soil_force
from tunnel import approach_height, carve_field
from dust import WheelDust
from suspension_view import draw_dampers, shock_mounts
from rover_design import default_design, design_rover
from stability import StabilityAssist, add_reaction_wheels
from wheel_loads import WheelLoads
from mine_gallery import section
from survey_scan import Survey, instrument


ROOT = Path(__file__).resolve().parent
CHASE_RAY_GROUPS = np.array([1, 1, 1, 1, 0, 1], dtype=np.uint8)
MINE_RAY_GROUPS = np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8)
DOWN = np.array([0., 0., -1.])
MARS_DATUM = json.loads((ROOT / "scenes" / "gale-region-source.json").read_text(encoding="utf-8"))[
    "scene_z0_source_elevation_m"
]
SCENES = {"gale": "gale-region.xml", "mine": "mine.xml"}


def resolve(model, kind, name):
    index = mj.mj_name2id(model, kind, name)
    if index < 0:
        raise ValueError(f"Missing {kind.name} {name!r}")
    return index


def surface_z(model, data, x, y, terrain_only=False):
    ray_top = model.hfield_size[0, 2] + 2
    point = np.array([x, y, ray_top])
    if terrain_only:
        geom = resolve(model, mj.mjtObj.mjOBJ_GEOM, "gale_surface")
        distance = mj.mj_rayHfield(model, data, geom, point, DOWN)
    else:
        distance = mj.mj_ray(model, data, point, DOWN, None, True, -1, None)
    if distance < 0:
        raise ValueError("Choose a spawn point inside the Gale heightfield")
    return ray_top - distance


class Drive:
    def __init__(self, site, rover_path=None, config_path=None, spawn=None, *,
                 preset=None, wheel_scale=1., design=None, earth=False, cold_gas=False, gas_height=.35, landing=True, perception=False,
                 flight_options=None, ground_assist=True):
        self.ground_assist = ground_assist
        self.flight_options = flight_options
        self.gas_height, self.landing = gas_height, landing
        self.earth = earth
        self.kit = None
        geo = preset=="geotech"
        self.site = site
        self.preset = "custom" if rover_path else preset or ("survey" if site == "gale" else "compact")
        self.custom = (rover_path, config_path) if rover_path else (None, None)
        self.wheel_scale = 1. if self.preset == "custom" else wheel_scale
        self.design = (design or default_design(self.preset)) if self.preset in ("survey", "cargo", "geotech") else None
        self.stability = None
        self.cold_gas = None
        self.wheel_loads = None
        self.soil_loads = {}
        self.max_speed = 20.
        self.waypoint = None
        self.underground = False
        scene_file = "gale-interactive.xml" if site == "gale" else SCENES[site]
        scene = mj.MjSpec.from_file(str(ROOT / "scenes" / scene_file))
        rover_path = rover_path or ROOT / "rovers" / PRESETS["survey" if geo else self.preset]
        config_path = config_path or rover_path.with_suffix(".json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        rover = mj.MjSpec.from_file(str(rover_path))
        if self.preset == "cargo":
            rover_size(rover, 1.30)
        wheel_lift = 0.
        if self.wheel_scale != 1.:
            wheel_lift = resize_wheels(rover, config, self.wheel_scale, self.preset == "compact")
        if self.design is not None:
            platform_scale = 1.30 if self.preset == "cargo" else 1.
            design_rover(rover, config, self.design, platform_scale, geo)
            leveling.install(rover)
            add_reaction_wheels(rover, config["chassis"], platform_scale)
            add_nozzles(rover, config["chassis"], platform_scale)
        self.survey = None
        if geo:
            geotech.payload(rover)
        if self.preset == "compact":
            # The reference model includes a 0.5 kg fixed sensor box.
            # Transfer the moving portion to the new slide without adding payload.
            pod = next(g for g in rover.body(config["chassis"]).geoms
                       if np.allclose(g.pos,[.20,0,.14]) and g.mass == .5)
            pod.mass -= .45
        instrument(rover, config["chassis"], 1.3 if self.preset=="cargo" else 1.,geo)
        if site == "mine":
            if geo:
                geotech.panel(scene)
            self.spawn = (-26., 0.)
            start = [*self.spawn, .03 + wheel_lift]
        else:
            from terrain_view import add_portal_view, add_rock_pool

            base = scene.compile()
            state = mj.MjData(base)
            mj.mj_forward(base, state)
            self.spawn = self.bound_spawn(*(spawn or HOME))
            x, y = self.spawn
            carve_field(base, 0, 0., 0., 0.)
            z = approach_height(x, y, surface_z(base, state, x, y, terrain_only=True))
            start = [x, y, z + .08 + wheel_lift]
            mine = mj.MjSpec.from_file(str(ROOT / "scenes" / "gale-tunnel.xml"))
            scene.attach(mine, prefix="field_", frame=scene.worldbody.add_frame(
                pos=[PORTAL_X+2., PORTAL_Y, TUNNEL_FLOOR+3.5]))
            add_portal_view(scene, base, ROOT / "scenes")
            add_rock_pool(scene)
        scene.attach(rover, prefix="rover_", frame=scene.worldbody.add_frame(pos=start))
        self.model = scene.compile()
        geotech.tune(self.model,earth,geo)
        if not geo:
            self.lift_motor = self.model.actuator("rover_scan_lift").id
            self.lift_range = self.model.joint("rover_scan_lift").range[1]
        # Render tessellation only. Collision primitives remain analytic.
        self.model.vis.quality.numslices = 14
        self.model.vis.quality.numstacks = 7
        self.data = mj.MjData(self.model)
        floor_prefix = "field_" if site == "gale" else ""
        self.mine_floor = resolve(self.model, mj.mjtObj.mjOBJ_GEOM, floor_prefix + "mine_rock_floor")
        self.terrain = None
        if site == "gale":
            from terrain_view import TerrainView

            self.surface = resolve(self.model, mj.mjtObj.mjOBJ_GEOM, "gale_surface")
            self.model.geom_group[self.surface] = 5
            carve_field(self.model, 0, 0., 0., 0.)
            self.terrain = TerrainView(self.model, ROOT / "scenes")
        self.chassis = resolve(self.model, mj.mjtObj.mjOBJ_BODY, "rover_" + config["chassis"])
        self.free_q = None
        self.chassis_dof = None
        first_joint = self.model.body_jntadr[self.chassis]
        if first_joint >= 0 and self.model.jnt_type[first_joint] == mj.mjtJoint.mjJNT_FREE:
            self.free_q = self.model.jnt_qposadr[first_joint]
            self.chassis_dof = self.model.jnt_dofadr[first_joint]
        if site == "gale" and self.free_q is not None:
            self.ride_height = self.model.qpos0[self.free_q+2]-z
        self.teleport = None
        self.gate = None
        if site == "mine":
            joint = resolve(self.model, mj.mjtObj.mjOBJ_JOINT, "gate_lift")
            self.gate = resolve(self.model, mj.mjtObj.mjOBJ_ACTUATOR, "gate_motor")
            self.gate_qpos = self.model.jnt_qposadr[joint]
        self.wheels = []
        self.steering = []
        self.soil_wheels = []
        self.active_soil = {}
        self.soil_support = {}
        self.soil_info = None
        self.sides = np.zeros(2)
        self.motion = np.zeros(2)
        self.look_yaw = self.look_pitch = 0.
        style = self.design.wheel if self.design else "trail"
        self.grip_multiplier = 1.25 if self.preset != "custom" else 1.
        self.soil_grip, self.soil_shear = TREAD_SOIL[style]
        self.zoom = 4.0 if site == "gale" else 3.0
        self.gate_open = False
        mj.mj_forward(self.model, self.data)
        wheel_positions = []
        for wheel in config["wheels"]:
            geom = resolve(self.model, mj.mjtObj.mjOBJ_GEOM, "rover_" + wheel["geom"])
            self.model.geom_friction[geom, 0] *= self.grip_multiplier
            motor = resolve(self.model, mj.mjtObj.mjOBJ_ACTUATOR, "rover_" + wheel["actuator"])
            offset = self.data.geom_xpos[geom] - self.position
            side = wheel.get("side")
            if side is None:
                side = "left" if offset @ self.orientation[:, 1] > 0 else "right"
            if side not in ("left", "right"):
                raise ValueError("A wheel side must be left or right")
            wheel_positions.append((geom, side, float(self.orientation[:, 0] @ offset)))
            radius = wheel.get("radius_m", self.model.geom_size[geom, 0])
            sign = wheel.get("axis_sign", 1)
            if not math.isfinite(radius) or radius <= 0 or sign not in (-1, 1):
                raise ValueError("Each wheel needs a positive radius and axis_sign of 1 or -1")
            self.wheels.append((motor, int(side == "right"), sign / radius))
            if self.preset != "custom":
                self.model.actuator_ctrlrange[motor] = (-22./radius, 22./radius)
            joint = self.model.actuator_trnid[motor, 0]
            if (
                self.model.geom_type[geom] == mj.mjtGeom.mjGEOM_CYLINDER and
                self.model.actuator_trntype[motor] == mj.mjtTrn.mjTRN_JOINT and
                joint >= 0 and self.model.jnt_type[joint] == mj.mjtJoint.mjJNT_HINGE
            ):
                wheel_spec = (wheel["geom"], geom, motor, joint, sign, radius, 2 * self.model.geom_size[geom, 1])
                self.soil_wheels.append((wheel_spec, self.model.geom_contype[geom], self.model.geom_conaffinity[geom]))
            if wheel.get("steering"):
                steer = resolve(self.model, mj.mjtObj.mjOBJ_ACTUATOR, "rover_" + wheel["steering"])
                joint = self.model.actuator_trnid[steer, 0]
                if self.model.actuator_trntype[steer] != mj.mjtTrn.mjTRN_JOINT or self.model.jnt_type[joint] != mj.mjtJoint.mjJNT_HINGE:
                    raise ValueError("A steering actuator must be attached to a hinge")
                x, y = (self.orientation.T @ offset)[:2]
                self.steering.append((steer, self.model.jnt_qposadr[joint], x, y, motor, sign / radius))
        if {wheel[1] for wheel in self.wheels} != {0, 1}:
            raise ValueError("Keyboard driving needs a driven wheel on each side")
        if self.steering and len(self.steering) != len(self.wheels):
            raise ValueError("Register steering for all wheels or use differential drive")
        self.level = None
        self.shock_sites = shock_mounts(self.model)
        self.wheel_loads = WheelLoads(self.model, self.chassis, wheel_positions)
        if self.design is not None:
            self.stability = StabilityAssist(self.model, self.chassis,
                                             [wheel[0][1] for wheel in self.soil_wheels], platform_scale)
            self.level = leveling.Leveling(self)
            self.stability.level = self.level
            self.cold_gas = ColdGasRecovery(self, platform_scale, cold_gas, perception, flight_options)
        self.reset()

    @property
    def position(self):
        return self.data.xpos[self.chassis]

    @property
    def orientation(self):
        return self.data.xmat[self.chassis].reshape((3, 3))

    def finish_survey(self):
        self.home = ReturnHome()
        if self.survey is not None and self.survey.saved < len(self.survey.track):
            print(self.survey.save())
        self.survey = None
        if self.kit:
            self.kit.target = 0.

    def reset(self):
        self.finish_survey()
        for wheel, contype, affinity in self.soil_wheels:
            geom = wheel[1]
            self.model.geom_contype[geom], self.model.geom_conaffinity[geom] = contype, affinity
        self.active_soil.clear()
        self.soil_support.clear()
        self.soil_loads.clear()
        self.soil_info = None
        if self.stability is not None:
            self.stability.reset()
        if self.cold_gas is not None:
            self.cold_gas.reset()
            self.cold_gas.navigator.reset()
        if self.wheel_loads is not None:
            self.wheel_loads.reset()
        if self.level:
            self.level.reset()
        self.underground = False
        if self.terrain is not None:
            self.set_tunnel_collision(False)
            self.terrain.reset_rocks()
        mj.mj_resetData(self.model, self.data)
        if self.preset=="geotech":
            self.kit = geotech.Equipment(self)
        if self.teleport is not None:
            self.data.qpos[self.free_q:self.free_q + 3] = self.teleport
        mj.mj_forward(self.model, self.data)
        if self.site == "gale":
            for _ in range(round(.33 / self.model.opt.timestep)):
                self.step_terrain()
                if self.cold_gas is not None:
                    self.cold_gas.navigator.integrate(self.data, self.model.opt.timestep)
            self.data.time = 0.
            mj.mj_forward(self.model, self.data)
        self.dust = WheelDust()
        self.sides[:] = 0
        self.motion[:] = 0
        self.heading_hold = None
        self.center_camera()
        self.gate_open = False

    @staticmethod
    def bound_spawn(x, y):
        edge = SITE_RADIUS - 4.
        return max(-edge, min(edge, x)), max(-edge, min(edge, y))

    def respawn(self, x, y):
        if self.site != "gale" or self.free_q is None:
            raise ValueError("This rover needs a floating chassis to respawn on Gale")
        x, y = self.bound_spawn(x, y)
        height = approach_height(x, y, surface_z(self.model, self.data, x, y, terrain_only=True))
        self.teleport = x, y, height + self.ride_height
        self.spawn = (x, y)
        self.reset()
        self.center_camera()

    def set_tunnel_collision(self, underground):
        self.underground = underground
        mask = int(not underground)
        self.model.geom_contype[self.surface] = self.model.geom_conaffinity[self.surface] = mask

    def ground_height(self, x, y):
        """Sample the driving surface without hitting the rover or tunnel ceiling."""
        if self.site == "gale" and not self.underground:
            try:
                return approach_height(x, y, surface_z(self.model, self.data, x, y, terrain_only=True))
            except ValueError:
                return None
        origin = np.array([x, y, self.position[2]+4.])
        distance = mj.mj_rayMesh(self.model, self.data, self.mine_floor, origin, DOWN)
        if self.site == "mine" and x < -1.:
            for name in ("start_pad", "access_ramp", "north_apron", "south_apron"):
                g = self.model.geom(name).id
                hit = mj.mju_rayGeom(self.data.geom_xpos[g], self.data.geom_xmat[g],
                                     self.model.geom_size[g], origin, DOWN, mj.mjtGeom.mjGEOM_BOX)
                if hit >= 0. and (distance < 0. or hit < distance):
                    distance = hit
        return origin[2]-distance if distance >= 0. else None

    def elevation(self):
        x, y, z = self.position
        if self.underground or self.site == "mine":
            origin = self.position.copy()
            origin[2] += 1.
            ray = mj.mj_rayMesh(self.model, self.data, self.mine_floor, origin, DOWN)
            if ray >= 0.:
                return z + (MARS_DATUM if self.site == "gale" else 0.), ray - 1.
        if self.site == "gale":
            if self.underground:
                floor = TUNNEL_FLOOR
            else:
                try:
                    floor = approach_height(x, y, surface_z(self.model, self.data, x, y, terrain_only=True))
                except ValueError:
                    floor = z
            return z + MARS_DATUM, z - floor
        ray = mj.mj_ray(self.model, self.data, self.position.copy(), DOWN, None, True, self.chassis, None)
        return z, ray if ray >= 0. else 0.

    def toggle_gate(self):
        x, y = self.position[:2]
        if self.gate is None or abs(x + 20) > 5 or abs(y) > 2.25:
            return "Pull up to the gate to use its controls."
        if self.gate_open and abs(x + 20) < 1.7:
            return "Move clear of the doorway before closing it."
        self.gate_open = not self.gate_open
        return "Opening gate." if self.gate_open else "Closing gate."

    def step(self, throttle, turn, boost=False, precision=False, brake=False):
        if brake and (self.home.active or self.home.hold):
            if self.home.active:
                self.home.stop("Manual brake")
            throttle = turn = 0.
        elif throttle or turn:
            if self.home.active or self.home.hold:
                self.home = ReturnHome()
        elif self.home.active or self.home.hold:
            throttle,turn,brake = self.home.control(self) if self.home.active else (0.,0.,True)
            boost,precision = True,False
        self.camera_driving = bool(throttle or turn)
        limit = self.max_speed * (1. if boost else .2125 if precision else .5625)
        target = wrench = navigator = None
        if self.cold_gas is not None and self.cold_gas.enabled:
            wrench = self.cold_gas.update(self)
            target = self.cold_gas.target
        # The X switch changes propulsion, not the attitude sensor used by G.
        if self.cold_gas is not None and self.cold_gas.perception:
            navigator = self.cold_gas.navigator
        if self.stability is not None:
            self.stability.update(self.model, self.data, self.orientation, self.soil_support, target, navigator)
        near_closed_gate = (
            self.gate is not None and abs(self.position[0] + 20) < 3
            and self.data.qpos[self.gate_qpos] < 2.1
        )
        if near_closed_gate and not self.home.active:
            limit = min(limit, .35)
        if self.steering:
            self.steer_wheels(limit, throttle, turn, brake)
        else:
            forward = limit * throttle * (.65 if turn else 1.)
            differential = min(.42 * limit + .35, .95) * turn
            target = np.clip([forward - differential, forward + differential], -limit, limit)
            self.sides += np.clip(target - self.sides, -.016, .016)
            if brake:
                self.sides[:] = 0
            for motor, side, conversion in self.wheels:
                self.data.ctrl[motor] = self.sides[side] * conversion
        if self.gate is not None:
            self.data.ctrl[self.gate] = 2.8 if self.gate_open else 0.
        if self.level:
            self.level.update(self,bool(throttle or turn))
        if self.home.hold:
            self.home.park(self)
        if self.kit:
            self.kit.step()
        else:
            target = self.lift_range if self.survey and self.survey.active else 0.
            rate = self.model.opt.timestep * .45
            self.data.ctrl[self.lift_motor] += np.clip(target-self.data.ctrl[self.lift_motor],-rate,rate)
        if wrench is None:
            self.step_terrain()
        else:
            # Add to any winch or other external wrench for this physics step only.
            applied = self.data.xfrc_applied[self.chassis]
            previous = applied.copy()
            applied += wrench
            try:
                self.step_terrain()
            finally:
                applied[:] = previous
        if self.cold_gas is not None:
            self.cold_gas.navigator.integrate(self.data, self.model.opt.timestep)
        if self.wheel_loads is not None:
            self.wheel_loads.sample(self.model, self.data, self.soil_loads)
        if self.stability is not None:
            self.stability.sample(self.data)
        if self.survey is not None:
            self.survey.step(self)

    def step_terrain(self):
        model, data = self.model, self.data
        self.soil_support.clear()
        self.soil_loads.clear()
        x, y, z = self.position
        test = None
        if self.site == "gale":
            if self.underground:
                if x < PORTAL_X + .5:
                    self.set_tunnel_collision(False)
            elif PORTAL_X + 1. <= x <= PORTAL_X + 8. and abs(y-PORTAL_Y) < 2.4 and z < TUNNEL_FLOOR + 2.5:
                self.set_tunnel_collision(True)
            self.terrain.update_rock_colliders(data, self.position, self.underground)
            for name, (center, radius, _start, params) in DESTINATIONS.items():
                if params and math.hypot(x - center[0], y - center[1]) <= radius + 2.:
                    test = name, center, radius, params
                    break
        if not test and not self.active_soil:
            mj.mj_step(model, data)
            return

        active = []
        for wheel, contype, affinity in self.soil_wheels:
            geom = wheel[1]
            gx, gy = data.geom_xpos[geom, :2]
            was_soft = geom in self.active_soil
            on_soil = test and math.hypot(gx - test[1][0], gy - test[1][1]) <= test[2] + (.10 if was_soft else 0.)
            if on_soil:
                model.geom_contype[geom], model.geom_conaffinity[geom] = 8, 0
                active.append(wheel)
            elif was_soft:
                model.geom_contype[geom], model.geom_conaffinity[geom] = contype, affinity
        self.active_soil = {wheel[1]: wheel for wheel in active}
        self.soil_info = None
        if not active:
            mj.mj_step(model, data)
            return

        mj.mj_step1(model, data)
        data.qfrc_applied.fill(0)
        samples = []
        for wheel in active:
            gx, gy = data.geom_xpos[wheel[1], :2]
            h = surface_z(model, data, gx, gy, terrain_only=True)
            dhx = (surface_z(model, data, gx + .24, gy, terrain_only=True) - h) / .24
            dhy = (surface_z(model, data, gx, gy + .24, terrain_only=True) - h) / .24
            normal = np.array([-dhx, -dhy, 1.])
            normal /= np.linalg.norm(normal)
            _name, center, radius, (stiffness, friction, shear, drag) = test
            edge = 1. - float(np.clip((radius - math.hypot(gx-center[0], gy-center[1])) / 3., 0., 1.))
            row = apply_soil_force(model, data, wheel, h, normal, stiffness + 225000. * edge,
                                   self.grip_multiplier*(self.soil_grip*friction*(1.-edge) + .76*edge),
                                   shear*self.soil_shear, drag * (1. - .8*edge), self.soil_loads)
            if row[6] > 0:
                samples.append((abs(row[4]), row[5]))
                self.soil_support[wheel[1]] = (gx, gy, h)
        if samples:
            slip, sink = np.mean(samples, axis=0)
            self.soil_info = test[0], slip, sink
        mj.mj_step2(model, data)
        data.qfrc_applied.fill(0)

    def steer_wheels(self, limit, throttle, turn, brake):
        """Convert chassis speed and yaw demand into wheel angles and rim speeds."""
        dt = self.model.opt.timestep
        want_v = limit * throttle * (.68 if throttle < 0 else 1.)
        previous_v, previous_w = self.motion
        speed = abs(previous_v)
        if self.home.active:
            speed = np.linalg.norm(self.survey.velocity)
        elif self.chassis_dof is not None:
            velocity = self.data.qvel[self.chassis_dof:self.chassis_dof + 2]
            speed = abs(float(velocity @ self.orientation[:2, 0]))
        if turn and abs(want_v) > 8.:
            # Shed some forward speed in a sustained turn, leaving more tire grip for cornering.
            want_v -= math.copysign(.64 * abs(turn) * (abs(want_v) - 8.), want_v)
        lateral_limit = 2.40 if self.soil_info is None else .95
        want_w = turn * min(.95, lateral_limit / max(1., speed))
        if self.home.active or turn or not throttle or brake:
            self.heading_hold = None
        else:
            heading = math.atan2(self.orientation[1, 0], self.orientation[0, 0])
            if self.heading_hold is None:
                self.heading_hold = heading
            error = math.remainder(self.heading_hold - heading, 2 * math.pi)
            want_w = max(-.35, min(.35, 2.8 * error))
        accelerating = previous_v * want_v >= 0. and abs(want_v) > abs(previous_v)
        max_delta = (2.7 if accelerating else 3.8) * dt
        v = previous_v + max(-max_delta, min(max_delta, want_v - previous_v))
        w = previous_w + max(-5.0 * dt, min(5.0 * dt, want_w - previous_w))
        self.motion[:] = (0., 0.) if brake else (v, w)
        for angle_act, angle_qpos, x, y, motor, conversion in self.steering:
            vx, vy = v - w * y, w * x
            if brake or math.hypot(vx, vy) < .025:
                self.data.ctrl[motor] = 0.
                continue
            angle = math.atan2(vy, vx)
            if angle > math.pi / 2:
                angle -= math.pi
            elif angle < -math.pi / 2:
                angle += math.pi
            self.data.ctrl[angle_act] = angle
            current = self.data.qpos[angle_qpos]
            self.data.ctrl[motor] = (vx * math.cos(current) + vy * math.sin(current)) * conversion

    def mouse_look(self, dx, dy, view):
        self.look_yaw = math.remainder(self.look_yaw - .21 * dx, 360.)
        low, high = (-78., 65.) if view == "onboard" else (-60., 22.)
        self.look_pitch = max(low, min(high, self.look_pitch - .18 * dy))

    def center_camera(self):
        self.look_yaw = self.look_pitch = 0.
        self.chase_heading = None
        self.chase_distance = None
        self.chase_time = None
        self.camera_tumbled = False
        self.camera_driving = False
        self.upright_time = 0.

    def location(self):
        x, y = self.position[:2]
        if self.site == "gale":
            if self.underground:
                return "Gale mine", section(x - PORTAL_X - 2., y - PORTAL_Y)
            if abs(x-PORTAL_X) < 38. and abs(y-PORTAL_Y) < 9.:
                return "Gale Crater", "Tunnel approach | follow the cut east"
            return "Gale Crater", "Bagnold Dunes | HiRISE terrain"
        if x < -18:
            return "Surface approach", "Drive to the gate and press E"
        if x < -2:
            return "Access ramp", "Follow the ramp down into the mine"
        return "Mine gallery", section(x,y)

    def chase_clearance(self, origin, direction, preferred):
        groups = MINE_RAY_GROUPS if self.underground else CHASE_RAY_GROUPS
        root = self.model.body_rootid[self.chassis]
        geom = np.empty(1, dtype=np.int32)
        travelled = 0.
        while travelled < preferred:
            hit = mj.mj_ray(self.model, self.data, origin + travelled*direction, direction,
                            groups, True, self.chassis, geom)
            if hit < 0.:
                break
            travelled += hit
            if self.model.body_rootid[self.model.geom_bodyid[geom[0]]] != root:
                return min(preferred, max(.55, travelled-.18))
            travelled += .012
        return preferred

    def camera(self, cam, view):
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        if view=="inspect" and self.kit:
            cam.type = mj.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid = self.model.camera("rover_inspect").id
            return
        if view == "overview":
            cam.lookat[:] = [100, 0, -8] if self.site == "mine" else [0, 0, 240]
            cam.distance, cam.azimuth, cam.elevation = (315, 90, -89) if self.site == "mine" else (3150, 90, -89)
            return
        forward = self.orientation[:2, 0]
        heading = math.atan2(forward[1], forward[0])
        yaw = heading + math.radians(self.look_yaw)
        outside_gate = self.site == "mine" and self.position[0] < -21
        cam.azimuth = math.degrees(yaw)
        if view == "onboard":
            cam.elevation = float(np.clip(-5 + self.look_pitch, -80, 65))
            cam.distance = 2.
            elevation = math.radians(cam.elevation)
            eye = self.position + np.array([.27 * math.cos(heading), .27 * math.sin(heading), .55])
            cam.lookat[:] = eye + cam.distance * np.array([math.cos(elevation) * math.cos(yaw),
                                                           math.cos(elevation) * math.sin(yaw), math.sin(elevation)])
            return
        now = time.monotonic()
        dt = 1./60. if self.chase_time is None else min(.06, now-self.chase_time)
        self.chase_time = now
        upright = self.orientation[2, 2]
        if self.chase_heading is None:
            self.chase_heading = heading
        if upright < .55:
            self.camera_tumbled = True
            self.upright_time = 0.
        elif self.camera_tumbled:
            self.upright_time = self.upright_time + dt if upright > .78 else 0.
            if self.camera_driving and self.upright_time > .35:
                self.camera_tumbled = False
        if not self.camera_tumbled:
            self.chase_heading += (1.-math.exp(-dt/.24))*math.remainder(heading-self.chase_heading, math.tau)
        yaw = self.chase_heading + math.radians(self.look_yaw)
        cam.azimuth = math.degrees(yaw)
        cam.elevation = float(np.clip(-15 + self.look_pitch, -79, 8))
        cam.lookat[:] = self.position + [0., 0., .46]
        elevation = math.radians(cam.elevation)
        toward_camera = np.array([-math.cos(yaw) * math.cos(elevation),
                                  -math.sin(yaw) * math.cos(elevation), -math.sin(elevation)])
        preferred = max(4.5, self.zoom) if outside_gate else self.zoom
        clearance = self.chase_clearance(cam.lookat, toward_camera, preferred)
        if self.chase_distance is None:
            self.chase_distance = clearance
        response = .12 if self.underground or self.site == "mine" else .25
        if clearance > self.chase_distance:
            response = .45
        self.chase_distance += (1.-math.exp(-dt/response))*(clearance-self.chase_distance)
        cam.distance = self.chase_distance


def ground_shade(drive, scene):
    """Approximate contact shading on the local terrain, without collision geometry."""
    def patch(center, length, width, clearance, opacity):
        x, y, z = center
        def height(a, b):
            return approach_height(a, b, surface_z(drive.model, drive.data, a, b, terrain_only=True))
        try:
            h = height(x, y)
            gap = max(0., z - h - clearance)
            if gap >= .65 or z < h:
                return
            u = .16
            normal = np.array([height(x-u, y)-height(x+u, y),
                               height(x, y-u)-height(x, y+u), 2*u])
        except ValueError:
            return
        normal /= np.linalg.norm(normal)
        side = np.cross(normal, drive.orientation[:, 0])
        if np.linalg.norm(side) < .05:
            return
        side /= np.linalg.norm(side)
        frame = np.column_stack((np.cross(side, normal), side, normal))
        for scale in (1.,.78,.56,.34):
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            rgba = np.array([.065, .035, .022, .78*opacity*(1.-gap/.65)], dtype=np.float32)
            mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_ELLIPSOID,
                            np.array([length*scale, width*scale, .012]),
                            np.array([x, y, h+.026]), frame.ravel(), rgba)
            geom.transparent = 1
            geom.shininess = geom.specular = 0.
            scene.ngeom += 1

    scale = 1.30 if drive.preset == "cargo" else 1.
    if drive.preset != "custom":
        patch(drive.position, 1.06*scale, .69*scale, .37*scale, .075)
    for wheel, _, _ in drive.soil_wheels:
        patch(drive.data.geom_xpos[wheel[1]], wheel[5]*1.25, wheel[6]*1.05, wheel[5], .13)


def outside_view(cameras, aspect, centers, radii):
    """Conservative sphere tests in both eyes. Keep planes and boundary objects."""
    outside = radii > 0
    for camera in cameras:
        if camera.orthographic:
            return np.zeros(len(centers),bool)
        near = camera.frustum_near
        half = (camera.frustum_top-camera.frustum_bottom)*.5
        width = camera.frustum_width*.5 or half*aspect
        sx = (width+abs(camera.frustum_center))/near
        sy = max(camera.frustum_top,-camera.frustum_bottom)/near
        offset = centers-camera.pos
        depth = offset@camera.forward
        right = np.cross(camera.forward,camera.up)
        margin = radii+.03
        outside &= ((depth+margin < near) | (depth-margin > camera.frustum_far) |
                    (abs(offset@right) > depth*sx+margin*math.hypot(1,sx)) |
                    (abs(offset@camera.up) > depth*sy+margin*math.hypot(1,sy)))
    return outside


def update_view(drive, options, camera, scene, categories, aspect):
    model, data = drive.model, drive.data
    if options.geomgroup[5] or not categories & mj.mjtCatBit.mjCAT_STATIC:
        mj.mjv_updateScene(model,data,options,None,camera,categories,scene)
        return
    mj.mjv_updateCamera(model,data,camera,scene)
    hidden = outside_view(scene.camera,aspect,data.geom_xpos,model.geom_rbound)
    # Group 5 is hidden in driving views. Restore before any physics or rays.
    groups = model.geom_group.copy()
    try:
        model.geom_group[hidden] = 5
        mj.mjv_updateScene(model,data,options,None,camera,categories,scene)
    finally:
        model.geom_group[:] = groups


def render_world(drive, options, camera, scene, context, width, height, view):
    """Draw the simulation before adding interactive HUD overlays."""
    options.geomgroup[3] = view != "overview"
    options.geomgroup[4] = view != "overview"
    options.geomgroup[5] = view == "overview"
    viewport = mj.MjrRect(0, 0, width, height)
    categories = mj.mjtCatBit.mjCAT_ALL
    if drive.terrain is not None and view != "overview" and not drive.underground:
        x,y = drive.position[:2]
        # The underground mesh is occluded except around the excavated entrance.
        if abs(x-PORTAL_X)>64 or abs(y-PORTAL_Y)>44:
            categories = mj.mjtCatBit.mjCAT_DYNAMIC | mj.mjtCatBit.mjCAT_DECOR
    update_view(drive,options,camera,scene,categories,width/max(1,height))
    if drive.terrain is not None and view != "overview":
        x, y, z = drive.position
        near_entrance = abs(y-PORTAL_Y) < 10. and PORTAL_X-42. < x < PORTAL_X+4. and z < TUNNEL_FLOOR+4.
        if not drive.underground or x < PORTAL_X+36.:
            drive.terrain.add_tiles(scene, show_portal=drive.underground or near_entrance)
        if not drive.underground:
            if not near_entrance:
                drive.terrain.detail.add(scene, drive.position, context)
            if not near_entrance or x < PORTAL_X-1.:
                ground_shade(drive, scene)
            drive.terrain.add_stones(scene, drive.data, drive.position)
            drive.dust.draw(drive, scene)
    if view == "overview" and scene.ngeom < scene.maxgeom:
        radius = 12. if drive.site == "gale" else .28
        marker = drive.position + np.array([0., 0., radius * 1.7])
        mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                        np.full(3, radius), marker, np.eye(3).ravel(),
                        np.array([.25, .9, 1., 1.], dtype=np.float32))
        scene.ngeom += 1
    if view == "chase" and drive.shock_sites and drive.design is not None:
        draw_dampers(scene, drive.data, drive.shock_sites, 1.30 if drive.preset == "cargo" else 1.,
                     drive.design.damper)
    if drive.kit:
        drive.kit.draw(scene)
    if drive.cold_gas is not None and view != "overview":
        drive.cold_gas.draw(scene, drive.data.time)
    mj.mjr_render(viewport, scene, context)


def render(drive, options, camera, scene, context, width, height, view, status):
    drive.camera(camera, view)
    render_world(drive, options, camera, scene, context, width, height, view)
    title, description = drive.location()
    x, y, z = drive.position
    velocity = np.empty(6)
    mj.mj_objectVelocity(drive.model, drive.data, mj.mjtObj.mjOBJ_BODY,
                         drive.chassis, velocity, 0)
    info = f"{title}\n{description}\n{np.linalg.norm(velocity[3:5]):.2f} m/s | X {x:.1f}  Y {y:.1f}  Z {z:.1f}"
    if drive.survey is not None:
        info = f"Local survey | {np.linalg.norm(velocity[3:5]):.2f} m/s"
    info += f"\n{drive.preset.title()} rover  |  {drive.wheel_scale:.0%} wheels"
    if drive.design is not None:
        info += f"\n{drive.design.body.title()} / {drive.design.wheel.title()} / {drive.design.damper.title()}"
    if drive.gate is not None:
        gate_height = drive.data.qpos[drive.gate_qpos]
        state = "open" if gate_height > 2.55 else "closed" if gate_height < .05 else "moving"
        info += f" | Gate {state}"
    if drive.soil_info is not None:
        soil, slip, sink = drive.soil_info
        info += f"\n{soil}  |  Slip {slip:.0%}  |  Sinkage {sink*100:.1f} cm"
    if drive.kit:
        info = ("GEOTECH   " + ("EARTH" if drive.earth else "MARS") +
                f"   {np.linalg.norm(velocity[3:5]):.2f} m/s"+("\nGate "+state if drive.gate is not None else "")+
                "\n"+"\n".join(drive.kit.telemetry())+"\nT Mast   O Camera   B LED   H Hook   U Reel")
    if drive.kit and drive.site=="mine":
        info = info.replace("Gate "+state, "Gate "+state+"   J Roof "+("lowered" if drive.kit.changed else "baseline"))
    if drive.home.status:
        info = drive.home.status + "\nWASD manual   Space brake"
        if drive.home.active:
            info += "\nY cancel"
    elif drive.survey and drive.preset in ("geotech","survey","cargo"):
        info += "\nY / Home   Return to start"
    if drive.survey is None and not status and not drive.home.status:
        info += "\nI   Start 3D LiDAR"
    if status:
        info = status if drive.survey else info + "\n" + status
    if drive.kit and width<1000 and drive.survey and not status:
        co,dust,temp = drive.kit.readings()
        info = (f"Geotech   {np.linalg.norm(velocity[3:5]):.2f} m/s\nSIM CO {co:.1f} ppm  {temp:.1f} C"
                f"\nDust {dust:.2f} mg/m3\nMast {drive.kit.extension*100:.0f} cm  {drive.kit.cable_force:.0f} N"
                "\nT Mast  O Cam  B LED")
    if drive.cold_gas is not None:
        info += "\n" + drive.cold_gas.status
    controls = "WASD   Drive    Shift   Fast    Ctrl   Slow    Space   Brake    C   Map    R   Reset"
    if drive.gate is not None:
        controls += "     E   Gate    M   Mine view"
    if width < 1350:
        controls = "WASD Drive   Space Brake   C Map   R Reset" + ("   E Gate" if drive.gate is not None else "")
    from drive_hud import canvas, label, rect, PANEL
    right = "Mouse Look   Wheel Zoom   F Center   V View   Tab Cursor" if width>=1350 else "F Center   V View   Tab Cursor"
    with canvas(width,height):
        lines = info.splitlines()
        rect(6,6,max(map(len,lines))*8+16,len(lines)*18+9,PANEL)
        for i,line in enumerate(lines):
            label(context,14,23+18*i,line)
        for left,line in [(6,controls),(width-22-len(right)*8,right)]:
            rect(left,height-30,len(line)*8+16,24,PANEL)
            label(context,left+8,height-14,line)


def record_home(drive):
    # Let the suspension settle before the first measurement.
    for _ in range(round(.8/drive.model.opt.timestep)):
        drive.step(0,0,brake=True)
    drive.survey = Survey(drive)
    drive.step(0,0,brake=True)


def launch(drive,auto_record=False):
    if auto_record:
        record_home(drive)
    from drive_hud import MAX_SPEED, MIN_SPEED, Hud

    if not glfw.init():
        raise RuntimeError("GLFW could not start. Run from an interactive Windows desktop.")
    window = None
    context = None
    try:
        window = glfw.create_window(1200, 760, f"Gale Rover | {drive.site.title()}", None, None)
        if not window:
            raise RuntimeError("Could not open the MuJoCo OpenGL window")
        glfw.set_window_size_limits(window, 820, 620, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        camera = mj.MjvCamera()
        options = mj.MjvOption()
        mj.mjv_defaultOption(options)
        scene = mj.MjvScene(drive.model, maxgeom=6000)
        context = mj.MjrContext(drive.model, mj.mjtFontScale.mjFONTSCALE_100)
        hud = Hud(ROOT / "scenes")
        view = "chase"
        map_open = False
        selection = drive.preset
        wheel_scale = drive.wheel_scale
        selection_design = drive.design
        stability_enabled = drive.stability.enabled if drive.stability is not None else True
        cold_gas_enabled = drive.cold_gas is not None and drive.cold_gas.enabled
        perception = drive.cold_gas is not None and drive.cold_gas.perception
        travel = None
        slider_drag = False
        message = ""
        message_until = 0.
        captured = False
        cursor = None

        def capture(enabled):
            nonlocal captured, cursor
            captured, cursor = enabled, None
            glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED if enabled else glfw.CURSOR_NORMAL)
            if glfw.raw_mouse_motion_supported():
                glfw.set_input_mode(window, glfw.RAW_MOUSE_MOTION, glfw.TRUE if enabled else glfw.FALSE)

        def on_mouse(_window, x, y):
            nonlocal cursor
            if slider_drag:
                drive.max_speed = hud.speed_at(pixel_position(x, y)[0])
            if captured and cursor is not None and view != "overview" and not map_open:
                if view=="inspect" and drive.kit:
                    ids = drive.kit.ids[1:]
                    drive.data.ctrl[ids] = np.clip(drive.data.ctrl[ids]-.003*np.subtract([x,y],cursor),
                                                   [-2.78,-1.12],[2.78,1.48])
                else:
                    drive.mouse_look(x - cursor[0], y - cursor[1], view)
            cursor = (x, y)

        def on_scroll(_window, _x, y):
            if view == "chase" and not map_open:
                drive.zoom = float(np.clip(drive.zoom * math.exp(-.12 * y), 2.1, 17.))

        def pixel_position(x, y):
            width, height = glfw.get_window_size(window)
            return x * hud.size[0] / max(1, width), y * hud.size[1] / max(1, height)

        def toggle_stability():
            nonlocal stability_enabled
            stability_enabled = not stability_enabled
            if drive.stability is not None:
                drive.stability.set_enabled(drive.data, stability_enabled)

        def toggle_predictor():
            nonlocal perception
            perception = not perception
            if drive.cold_gas is not None:
                drive.cold_gas.set_perception(perception)

        def toggle_gas():
            nonlocal cold_gas_enabled
            cold_gas_enabled = not cold_gas_enabled
            if drive.cold_gas is not None:
                drive.cold_gas.set_enabled(cold_gas_enabled)

        def on_click(_window, button, action, _mods):
            nonlocal travel, selection, wheel_scale, selection_design, slider_drag
            if button == glfw.MOUSE_BUTTON_MIDDLE and action == glfw.PRESS:
                if not map_open and drive.stability is not None:
                    toggle_stability()
                return
            if button == glfw.MOUSE_BUTTON_RIGHT and action == glfw.PRESS and map_open:
                hit = hud.hit(*pixel_position(*glfw.get_cursor_pos(window)))
                if hit is not None and hit[0] in ("spawn", "destination"):
                    drive.waypoint = hit[1] if hit[0] == "spawn" else DESTINATIONS[hit[1]][0]
                return
            if button != glfw.MOUSE_BUTTON_LEFT:
                return
            if action == glfw.RELEASE:
                slider_drag = False
                return
            if action != glfw.PRESS or captured:
                return
            hit = hud.hit(*pixel_position(*glfw.get_cursor_pos(window)))
            if hit is None:
                if not map_open:
                    capture(True)
                return
            command, value = hit
            if command == "speed":
                drive.max_speed = value
                slider_drag = True
            elif command == "predictor":
                toggle_predictor()
            elif command == "gas":
                toggle_gas()
            elif command == "stability":
                toggle_stability()
            elif map_open and command == "preset" and value != selection:
                selection = value
                selection_design = default_design(selection) if selection in ("survey", "cargo", "geotech") else None
            elif map_open and command == "wheel" and selection != "custom":
                wheel_scale = value
            elif map_open and command == "part" and selection_design is not None:
                selection_design = selection_design.cycle(value)
            elif map_open and command == "destination":
                travel = "gale", DESTINATIONS[value][2]
            elif map_open and command == "spawn":
                travel = "gale", value
            elif map_open and command == "apply":
                travel = drive.site, tuple(drive.position[:2]) if drive.site == "gale" else None

        def toggle_map():
            nonlocal map_open, slider_drag
            if drive.home.active:
                drive.home.stop('Map opened')
            map_open = not map_open
            slider_drag = False
            if map_open:
                capture(False)
            elif glfw.get_window_attrib(window, glfw.FOCUSED):
                capture(True)

        def on_focus(_window, focused):
            if not focused and drive.home.active:
                drive.home.stop('Focus lost')
            if not focused and captured:
                capture(False)

        def on_key(_window, key, _scan, action, _mods):
            nonlocal view, message, message_until
            if action != glfw.PRESS:
                return
            if key in (glfw.KEY_HOME,glfw.KEY_Y) and not map_open:
                drive.home.start(drive)
            elif key in (glfw.KEY_I, glfw.KEY_K) and not map_open:
                if key == glfw.KEY_I:
                    if drive.survey is None:
                        drive.survey = Survey(drive)
                    else:
                        drive.survey.active = not drive.survey.active
                else:
                    try:
                        message = drive.survey.save() if drive.survey else "Press I to start scanning"
                    except OSError as error:
                        message = str(error)
                    message_until = time.monotonic()+4
            elif key == glfw.KEY_C:
                toggle_map()
            elif key == glfw.KEY_M and drive.site == "mine" and not map_open:
                view = "chase" if view == "overview" else "overview"
            elif drive.kit and not map_open and key in (glfw.KEY_T,glfw.KEY_O,glfw.KEY_H,glfw.KEY_B,glfw.KEY_J):
                if key==glfw.KEY_T:
                    drive.kit.target = .44-drive.kit.target
                elif key==glfw.KEY_O:
                    view = "inspect" if view!="inspect" else "chase"
                elif key==glfw.KEY_H:
                    message = drive.kit.attach()
                elif key==glfw.KEY_B:
                    drive.kit.lamps()
                elif drive.site=="mine":
                    drive.finish_survey()
                    drive.kit.changed = not drive.kit.changed
                    drive.data.mocap_pos[drive.model.body("witness").mocapid[0],2] = -1.35-(.24 if drive.kit.changed else 0.)
                    mj.mj_forward(drive.model,drive.data)
                    message = "Roof lowered 240 mm" if drive.kit.changed else "Baseline roof restored"
                message_until = time.monotonic()+3
            elif key == glfw.KEY_V:
                view = "chase" if view == "onboard" else "onboard"
                drive.center_camera()
            elif key == glfw.KEY_F:
                if drive.kit and view=="inspect":
                    drive.data.ctrl[drive.kit.ids[1:]] = 0.
                drive.center_camera()
            elif key == glfw.KEY_TAB:
                if not map_open:
                    capture(not captured)
            elif key == glfw.KEY_MINUS:
                drive.max_speed = max(MIN_SPEED, drive.max_speed - .25)
            elif key == glfw.KEY_EQUAL:
                drive.max_speed = min(MAX_SPEED, drive.max_speed + .25)
            elif key == glfw.KEY_BACKSPACE:
                drive.waypoint = None
            elif key == glfw.KEY_L:
                drive.wheel_loads.peak.fill(0.)
            elif key == glfw.KEY_Z and not map_open and drive.cold_gas is not None:
                drive.ground_assist = not drive.ground_assist
                drive.cold_gas.set_ground(drive.ground_assist)
                message = "Ground roll assist " + ("ON" if drive.ground_assist else "OFF")
                message_until = time.monotonic()+2.
            elif key == glfw.KEY_P and (selection_design is not None if map_open else drive.cold_gas is not None):
                toggle_predictor()
            elif key == glfw.KEY_X and (selection_design is not None if map_open else drive.cold_gas is not None):
                toggle_gas()
            elif key == glfw.KEY_G and (drive.stability is not None or
                                        (map_open and selection in ("survey", "cargo", "geotech"))):
                toggle_stability()
            elif key == glfw.KEY_R:
                if not map_open:
                    drive.reset()
                    if auto_record:
                        record_home(drive)
                    drive.center_camera()
                    message = ""
            elif key == glfw.KEY_E and drive.gate is not None and not map_open:
                message = drive.toggle_gate()
                message_until = time.monotonic() + 3
            elif key == glfw.KEY_ESCAPE:
                if map_open:
                    toggle_map()
                else:
                    glfw.set_window_should_close(window, True)

        glfw.set_key_callback(window, on_key)
        glfw.set_cursor_pos_callback(window, on_mouse)
        glfw.set_mouse_button_callback(window, on_click)
        glfw.set_window_focus_callback(window, on_focus)
        glfw.set_scroll_callback(window, on_scroll)
        if glfw.get_window_attrib(window, glfw.FOCUSED):
            capture(True)
        last_frame = time.monotonic()
        backlog = 0.
        while not glfw.window_should_close(window):
            glfw.poll_events()
            if travel is not None:
                site, coordinates = travel
                travel = None
                try:
                    current_setup = (drive.site, drive.preset, drive.wheel_scale, drive.design)
                    selected_setup = (site, selection, wheel_scale, selection_design)
                    if selected_setup == current_setup:
                        if site == "gale":
                            drive.respawn(*coordinates)
                        else:
                            drive.reset()
                    else:
                        custom_rover, custom_config = drive.custom if selection == "custom" else (None, None)
                        updated = Drive(site, custom_rover, custom_config, coordinates,
                                        preset=selection, wheel_scale=wheel_scale, design=selection_design,
                                        earth=drive.earth, cold_gas=cold_gas_enabled,
                                        gas_height=drive.gas_height, landing=drive.landing,
                                        perception=perception, flight_options=drive.flight_options,
                                        ground_assist=drive.ground_assist)
                        updated.max_speed = drive.max_speed
                        updated.waypoint = drive.waypoint
                        if updated.stability is not None:
                            updated.stability.set_enabled(updated.data, stability_enabled)
                        drive.finish_survey()
                        context.free()
                        context = mj.MjrContext(updated.model, mj.mjtFontScale.mjFONTSCALE_100)
                        scene = mj.MjvScene(updated.model, maxgeom=6000)
                        drive = updated
                    if auto_record:
                        record_home(drive)
                    view = "chase"
                    toggle_map()
                    message = "Respawned. Open C to travel again."
                    message_until = time.monotonic() + 2.
                except ValueError as error:
                    message, message_until = str(error), time.monotonic() + 4.
            now = time.monotonic()
            backlog = 0. if map_open else backlog + min(.20, now - last_frame)
            last_frame = now
            focused = glfw.get_window_attrib(window, glfw.FOCUSED)

            def down(*keys):
                return bool(focused and any(glfw.get_key(window, key) == glfw.PRESS for key in keys))

            throttle = int(down(glfw.KEY_W, glfw.KEY_UP)) - int(down(glfw.KEY_S, glfw.KEY_DOWN))
            turn = int(down(glfw.KEY_A, glfw.KEY_LEFT)) - int(down(glfw.KEY_D, glfw.KEY_RIGHT))
            brake = down(glfw.KEY_SPACE)
            if brake:
                throttle, turn = 0, 0
            boost = down(glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT)
            precision = down(glfw.KEY_LEFT_CONTROL, glfw.KEY_RIGHT_CONTROL)
            if drive.kit:
                drive.kit.reel = down(glfw.KEY_U)
            while backlog >= drive.model.opt.timestep:
                drive.step(throttle, turn, boost, precision, brake)
                backlog -= drive.model.opt.timestep
            width, height = glfw.get_framebuffer_size(window)
            if width and height:
                timed_status = message if now < message_until else ""
                if map_open:
                    hud.show_map(drive, context, width, height, selection, wheel_scale, timed_status,
                                 design=selection_design, stability_enabled=stability_enabled,
                                 gas_enabled=cold_gas_enabled, perception=perception)
                else:
                    status = timed_status or ("" if captured else "Click to grab mouse | Tab to adjust speed")
                    render(drive, options, camera, scene, context, width, height, view, status)
                    hud.driving(drive, context, width, height)
                    if drive.survey:
                        drive.survey.draw(context,width,height)
                glfw.swap_buffers(window)
            else:
                glfw.wait_events_timeout(.05)
    finally:
        drive.finish_survey()
        if context:
            context.free()
        if window:
            glfw.destroy_window(window)
        glfw.terminate()
