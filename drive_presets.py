"""Built-in rover choices and the marked fictional test sites."""

import math

import mujoco as mj
import numpy as np


PRESETS = {"compact": "reference.xml", "survey": "survey.xml", "cargo": "survey.xml"}
WHEEL_SCALES = (.80, 1., 1.20)
HOME = (-319.02, 219.02)
SITE_RADIUS = 1036.0832
PORTAL_X, PORTAL_Y = -452., 112.
TRENCH_X, TRENCH_TOP, TUNNEL_FLOOR = -480., 192.12, 191.55
DESTINATIONS = {
    "Loose sand": ((-278., 192.), 22., (-305., 192.), (3.0e4, .59, .23, .088)),
    "Deep sand": ((480., 260.), 32., (443., 260.), (6.5e3, .22, .52, .24)),
    "Mine tunnels": ((PORTAL_X, PORTAL_Y), 0., (-486., PORTAL_Y), None),
}


def scale_geom(geom, scale):
    geom.pos[:] *= scale
    geom.size[:] *= scale
    if np.isfinite(geom.fromto[0]):
        geom.fromto[:] *= scale


def rover_size(spec, scale):
    for frame in spec.frames:
        frame.pos[:] *= scale
    for body in spec.bodies:
        if body.name == "world":
            continue
        body.pos[:] *= scale
        body.ipos[:] *= scale
        body.mass *= scale**2
        body.inertia[:] *= scale**4
    for geom in spec.geoms:
        scale_geom(geom, scale)
        if geom.mass > 0:
            geom.mass *= scale**2
    for site in spec.sites:
        site.pos[:] *= scale
        site.size[:] *= scale
    for tendon in spec.tendons:
        tendon.width *= scale
    for joint in spec.joints:
        joint.pos[:] *= scale
        if joint.type == mj.mjtJoint.mjJNT_SLIDE:
            joint.range[:] *= scale
            joint.stiffness *= scale
            joint.damping *= scale**1.5
    for actuator in spec.actuators:
        actuator.forcerange[:] *= scale**3
        actuator.gainprm[:] *= scale**2
        actuator.biasprm[:] *= scale**2


def resize_wheels(spec, config, scale, compact=False):
    """Keep each wheel's mass while resizing its collision and visual geometry."""
    offset = 0.
    for wheel in config["wheels"]:
        tread = spec.geom(wheel["geom"])
        offset = max(offset, tread.size[0] * (scale - 1.)) if scale >= 1. else (
            min(offset, tread.size[0] * (scale - 1.))
        )
        for geom in tread.parent.geoms:
            scale_geom(geom, scale)
        if compact and scale > 1.:
            tread.parent.pos[1] += math.copysign(.035, tread.parent.pos[1])
        elif wheel.get("steering"):
            knuckle = tread.parent.parent
            for geom in knuckle.geoms:
                if geom.name.startswith("axle_stub"):
                    geom.size[1] *= scale
            if scale > 1.:
                side = -1. if wheel.get("side") == "right" else 1.
                knuckle.parent.pos[1] += side * tread.size[0] * (scale - 1.)
    return offset
