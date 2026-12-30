"""Render telescoping damper assemblies at the native suspension's mounts."""

import math

import mujoco as mj
import numpy as np


IDENTITY = np.eye(3).ravel()
ZERO = np.zeros(3)
STEEL = np.array([.62, .67, .68, 1.], dtype=np.float32)
HOUSING = np.array([.22, .32, .36, 1.], dtype=np.float32)
BOOT = np.array([.18, .22, .24, 1.], dtype=np.float32)
COLLAR = np.array([.69, .56, .32, 1.], dtype=np.float32)
COIL = np.array([.78, .49, .24, 1.], dtype=np.float32)
PHASE = np.linspace(0., 12. * math.pi, 43)


def shock_mounts(model):
    shocks = []
    for suffix in ("0_0", "1_0", "0_1", "1_1"):
        mounts = tuple(mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, f"rover_shock_{end}_{suffix}")
                       for end in ("mount", "carrier"))
        if min(mounts) >= 0:
            shocks.append(mounts)
    return shocks


def segment(scene, kind, a, b, radius, color):
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, kind, np.ones(3), ZERO, IDENTITY, color)
    mj.mjv_connector(geom, kind, radius, a, b)
    geom.specular = .24
    scene.ngeom += 1


def draw_dampers(scene, data, shocks, scale, style):
    barrel = mj.mjtGeom.mjGEOM_CYLINDER
    wire = mj.mjtGeom.mjGEOM_CAPSULE
    for chassis_mount, carrier_mount in shocks:
        start = data.site_xpos[chassis_mount]
        end = data.site_xpos[carrier_mount]
        axis = end - start
        length = np.linalg.norm(axis)
        if length < .025:
            continue
        direction = axis / length
        sleeve = min(.150*scale, .65*length)/length
        segment(scene, wire, start, end, .021*scale, STEEL)
        segment(scene, barrel, start+.12*axis, start+sleeve*axis, .040*scale, HOUSING)
        segment(scene, barrel, start+(sleeve-.044)*axis, start+(sleeve+.038)*axis, .048*scale, COLLAR)
        segment(scene, barrel, start+.81*axis, start+.89*axis, .048*scale, COLLAR)
        if style == "sealed":
            segment(scene, barrel, start+.39*axis, start+.86*axis, .046*scale, BOOT)
            for t in np.linspace(.43, .80, 7):
                segment(scene, barrel, start+(t-.016)*axis, start+(t+.016)*axis, .050*scale, HOUSING)
            continue
        up = np.array([0., 0., 1.])
        if abs(direction[2]) > .9:
            up = np.array([1., 0., 0.])
        radial = np.cross(direction, up)
        radial /= np.linalg.norm(radial)
        tangent = np.cross(direction, radial)
        radius = .048 * scale
        fraction = np.linspace(.15, .85, len(PHASE))
        helix = (start + fraction[:, None] * axis
                 + radius * (np.cos(PHASE)[:, None] * radial + np.sin(PHASE)[:, None] * tangent))
        for a, b in zip(helix, helix[1:]):
            segment(scene, barrel, a-.09*(b-a), b+.09*(b-a), .0095*scale, COIL)
