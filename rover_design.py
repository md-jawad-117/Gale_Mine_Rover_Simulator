"""Interchangeable bodywork, wheels and dampers for the four-wheel-steer rover."""

from dataclasses import dataclass, replace
import math

import mujoco as mj
import numpy as np


PARTS = {
    "body": ("expedition", "utility", "scout"),
    "wheel": ("trail", "dune", "rock"),
    "damper": ("coilover", "sealed"),
}
PALETTES = {
    "expedition": ((.77, .75, .66, 1), (.82, .38, .15, 1)),
    "utility": ((.42, .51, .48, 1), (.87, .66, .28, 1)),
    "scout": ((.36, .51, .62, 1), (.82, .81, .69, 1)),
}
RUBBER = (.119, .126, .124, 1)
METAL = (.38, .43, .43, 1)
DARK = (.16, .21, .22, 1)
ALLOY = (.56, .59, .55, 1)
GLASS = (.10, .20, .25, 1)
FORK_BLUE = (.18, .34, .46, 1)
VISUAL = dict(contype=0, conaffinity=0, mass=0., group=2)
STRUCTURE = dict(VISUAL, contype=2, conaffinity=1)


@dataclass(frozen=True)
class RoverDesign:
    body: str = "expedition"
    wheel: str = "trail"
    damper: str = "coilover"

    def cycle(self, part):
        values = PARTS[part]
        return replace(self, **{part: values[(values.index(getattr(self, part)) + 1) % len(values)]})


def default_design(preset):
    return RoverDesign(body="utility" if preset == "cargo" else "expedition")


def box(body, pos, half_size, rgba, *, solid=False, **kwargs):
    return body.add_geom(type=mj.mjtGeom.mjGEOM_BOX, pos=pos, size=half_size,
                         rgba=rgba, **(STRUCTURE if solid else VISUAL), **kwargs)


def cylinder(body, pos, radius, half_length, rgba, euler=(90, 0, 0), *, solid=False, **kwargs):
    return body.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER, pos=pos, size=[radius, half_length],
                         euler=euler, rgba=rgba, **(STRUCTURE if solid else VISUAL), **kwargs)


def link(body, a, b, radius, rgba, *, solid=False, **kwargs):
    return body.add_geom(type=mj.mjtGeom.mjGEOM_CAPSULE, fromto=(*a, *b),
                         size=[radius, 0., 0.], rgba=rgba, **(STRUCTURE if solid else VISUAL), **kwargs)


def ring_mesh(spec, name, rings, smooth=False):
    width = len(rings[0])
    faces = []
    for section in range(len(rings) - 1):
        lo = section * width
        hi = lo + width
        for j in range(width):
            nxt = (j+1) % width
            faces.extend(((lo+j, lo+nxt, hi+nxt), (lo+j, hi+nxt, hi+j)))
    end = (len(rings)-1)*width
    for j in range(1, width-1):
        faces.extend(((0, j+1, j), (end, end+j, end+j+1)))
    spec.add_mesh(name=name, uservert=np.asarray(rings).ravel().tolist(),
                  userface=np.asarray(faces).ravel().tolist(), smoothnormal=smooth)


def armor(spec, body, name, scale, profile, rgba, pos=(0, 0, 0), *, solid=False):
    rings = []
    for z, length, width, bevel in profile:
        x, y, b = length*scale, width*scale, bevel*scale
        ring = [(x-b, y), (-x+b, y), (-x, y-b), (-x, -y+b),
                (-x+b, -y), (x-b, -y), (x, -y+b), (x, y-b)]
        rings.append([(a, c, z*scale) for a, c in ring])
    ring_mesh(spec, name, rings)
    body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, name=name, meshname=name,
                  pos=np.asarray(pos)*scale, rgba=rgba, **(STRUCTURE if solid else VISUAL))


def servo(spec, parent, name, pos, axis, limits, mass, kp, kv, slide=False):
    b = parent.add_body(name=name,pos=pos,mass=mass,ipos=[0,0,0],
                        inertia=[.012*mass]*3,explicitinertial=True)
    b.add_joint(name=name,type=mj.mjtJoint.mjJNT_SLIDE if slide else mj.mjtJoint.mjJNT_HINGE,
                axis=axis,range=limits,damping=.15,armature=.012)
    a = spec.add_actuator(name=name,target=name,trntype=mj.mjtTrn.mjTRN_JOINT)
    a.set_to_position(kp=kp,kv=kv)
    return b


def telescoping_link(spec, base, head, bottom, top, radius):
    # A passive spatial tendon draws a sleeve between the two moving endpoints.
    sleeve = spec.add_tendon(name="mast_sleeve", width=radius, rgba=METAL)
    for parent, pos, name in [(base,bottom,"mast_base"), (head,top,"mast_tip")]:
        parent.add_site(name=name,pos=pos,size=[.001,0,0],rgba=[0]*4)
        sleeve.wrap_site(name)


def scanner_lift(spec, body, scale):
    head = servo(spec,body,"scan_lift",[0,0,0],[0,0,1],[0,.40*scale],.45,1800,55,True)
    head.ipos[:] = np.array([.17,0,.35])*scale
    cylinder(body,np.array([.17,0,.22])*scale,.073*scale,.061*scale,DARK,
             euler=(0,0,0),solid=True,name="sensor_mast")
    telescoping_link(spec,body,head,np.array([.17,0,.24])*scale,
                     np.array([.17,0,.31])*scale,.034*scale)
    return head


def make_body(spec, body, style, scale, geo=False):
    shell, accent = PALETTES[style]
    p = lambda *xyz: np.array(xyz)*scale
    # Keep the core chassis and its explicit inertia; the selected shell adds
    # contacts at the actual exterior surfaces.
    for geom in list(body.geoms):
        if geom.name in ("hull", "front_bumper", "rear_bumper"):
            geom.rgba[3] = 0.
        else:
            spec.delete(geom)
    armor(spec, body, "undertray", scale,
          [(-.13, .62, .275, .095), (-.08, .69, .310, .085), (.044, .66, .31, .085)], DARK, solid=True)
    if style == "expedition":
        armor(spec, body, "upper_shell", scale,
              [(.025, .68, .307, .10), (.08, .70, .320, .10),
               (.17, .61, .300, .095), (.208, .49, .264, .095)], shell, solid=True)
    elif style == "utility":
        armor(spec, body, "upper_shell", scale,
              [(.026, .67, .306, .09), (.13, .644, .317, .072), (.18, .60, .297, .065)], shell, solid=True)
        for y in (-.14, .14):
            armor(spec, body, "cargo_case_" + ("left" if y > 0 else "right"), scale,
                  [(0, .24, .117, .028), (.024, .253, .121, .032), (.195, .24, .115, .032)],
                  DARK, pos=(-.25, y, .174), solid=True)
            for x in (-.39, -.12):
                box(body, p(x, y, .374), p(.018, .111, .009), accent)
    else:
        armor(spec, body, "upper_shell", scale,
              [(.022, .68, .305, .13), (.067, .70, .309, .14),
               (.133, .60, .29, .16), (.169, .42, .235, .12)], shell, solid=True)
    deck = .211 if style == "expedition" else .174
    if style != "utility":
        box(body, p(-.24, 0, deck + .008), p(.257, .229, .016), DARK, solid=True, name="solar_deck")
        for col in range(6):
            for row in range(3):
                box(body, p(-.444 + col*.0815, (row-1)*.140, deck+.026),
                    p(.038, .065, .002), (.12, .25, .32, 1))
    else:
        for y in (-.27, .27):
            link(body, p(-.55, y, .226), p(.14, y, .226), .023*scale, METAL, solid=True)
    for side in (-1, 1):
        y = side * .275
        armor(spec, body, f"side_instrument_{side}", scale,
              [(-.035, .26, .037, .018), (.009, .27, .044, .020), (.05, .23, .037, .016)],
              accent, pos=(-.04, y, .058))
        for x in (-.18, -.11, -.04, .03):
            box(body, p(x, side*.320, .061), p(.016, .004, .018), DARK)
        for x in (-.63, .64):
            box(body, p(x, side*.205, .075), p(.049, .053, .035), DARK)
            box(body, p(x+math.copysign(.050, x), side*.205, .075), p(.006, .041, .020),
                (1., .88, .63, 1) if x > 0 else (.72, .18, .12, 1))
        for direction in (-1, 1):
            x = direction * .73
            link(body, p(direction*.57, side*.20, -.077), p(x, side*.244, -.077), .038*scale, DARK)
            cylinder(body, p(x, side*.244, -.077), .033*scale, .018*scale, accent,
                     euler=(0, 90, 0))
    for direction in (-1, 1):
        x = direction*.76
        armor(spec, body, f"bumper_trim_{direction}", scale,
              [(-.114, .064, .245, .027), (-.090, .083, .277, .031), (-.038, .071, .266, .032)],
              DARK, pos=(x, 0, 0))
    if geo:
        return
    head = scanner_lift(spec,body,scale)
    mast = .321
    armor(spec, head, "sensor_pod", scale,
          [(-.045, .076, .107, .025), (-.027, .096, .116, .025), (.038, .085, .110, .025)],
          shell, pos=(.17, 0, mast), solid=True)
    for y in (-.053, .053):
        cylinder(head, p(.258, y, mast), .032*scale, .017*scale, DARK, euler=(0, 90, 0), solid=True)
        cylinder(head, p(.276, y, mast), .022*scale, .005*scale, GLASS, euler=(0, 90, 0), solid=True)
    link(body, p(-.52, .19, deck), p(-.55, .20, .55), .008*scale, METAL, solid=True, name="antenna_whip")
    cylinder(body, p(-.55, .20, .54), .014*scale, .040*scale, accent,
             euler=(0, 0, 0), solid=True, name="antenna_tip")


def make_tire_mesh(spec, radius, width, style):
    name = "tire_" + style
    profile = ((-1, .73), (-1, .84), (-.94, .925), (-.76, .98),
               (.76, .98), (.94, .925), (1, .84), (1, .73))
    angles = np.linspace(0., math.tau, 48, endpoint=False)
    rings = [[(radius*r*math.cos(a), width*y, -radius*r*math.sin(a)) for a in angles]
             for y, r in profile]
    ring_mesh(spec, name, rings, smooth=True)
    return name


def dress_wheel(body, tire_mesh, radius, width, style):
    body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=tire_mesh,
                  rgba=RUBBER, **VISUAL)
    rim = {"trail": .67, "dune": .61, "rock": .70}[style] * radius
    cylinder(body, (0, 0, 0), rim, width*1.011, METAL)
    count = {"trail": 18, "dune": 13, "rock": 16}[style]
    if style == "dune":
        pads = ((0., 0., 0.),)
        half_pad = (radius*.052, width*.73, radius*.025)
    else:
        stagger = .093 if style == "trail" else .055
        skew = math.radians(23 if style == "trail" else 7)
        pads = tuple((side*.35*width, side*stagger, side*skew) for side in (-1, 1))
        half_pad = (radius*(.080 if style == "rock" else .064), width*.28, radius*.023)
    for i in range(count):
        angle = math.tau*i/count
        for band, (lateral, offset, tilt) in enumerate(pads):
            shifted = angle + offset
            cy, sy = math.cos(shifted/2), math.sin(shifted/2)
            cz, sz = math.cos(tilt/2), math.sin(tilt/2)
            # Skew about the radial direction before rotating around the axle.
            quat = (cy*cz, sy*sz, sy*cz, cy*sz)
            pos = (radius*.972*math.sin(shifted), lateral, radius*.972*math.cos(shifted))
            box(body, pos, half_pad, (.17, .178, .164, 1),
                name=f"{body.name}_lug_{i}_{band}", quat=quat)
    for side in (-1, 1):
        y = side * (width+.004)
        cylinder(body, (0, y, 0), rim*.94, .008, DARK)
        cylinder(body, (0, y+side*.010, 0), rim*.42, .016, ALLOY)
        for i in range(6):
            angle = math.tau*i/6
            x, z = rim*.76*math.sin(angle), rim*.76*math.cos(angle)
            cylinder(body, (x, y+side*.008, z), radius*.036, .006, ALLOY)


def make_steering_fork(spec, knuckle, corner, radius, half_width, scale):
    crown = radius + .061*scale
    leg_y = half_width + .059*scale
    box(knuckle, (0, 0, crown), (.058*scale, leg_y+.021*scale, .022*scale),
        FORK_BLUE, solid=True, name="fork_bridge_" + corner)
    for side, label in ((-1, "negative"), (1, "positive")):
        y = side*leg_y
        box(knuckle, (0, y, crown/2), (.038*scale, .019*scale, crown/2),
            FORK_BLUE, name=f"fork_leg_{corner}_{label}")
        # The bearing flange is concentric with the axle at the end of each leg.
        cylinder(knuckle, (0, y, 0), .050*scale, .020*scale, FORK_BLUE)
        cylinder(knuckle, (0, y+side*.023*scale, 0), .040*scale, .008*scale, METAL)
    stub = spec.geom("axle_stub_" + corner)
    stub.size[:] = (.026*scale, leg_y+.035*scale, 0.)
    stub.rgba[:] = ALLOY
    return crown


def make_carrier(spec, wheel, tire, scale, design):
    corner = wheel["geom"].removeprefix("tire_")
    sign = -1. if wheel["side"] == "right" else 1.
    knuckle = tire.parent.parent
    carrier = knuckle.parent
    chassis = spec.body("chassis")
    radius, half_width = tire.size[:2]
    for geom in list(carrier.geoms):
        spec.delete(geom)
    x = -.62*scale if corner.endswith("_1") else .62*scale
    shock_x = math.copysign(.077*scale, x)
    start = np.array([x+shock_x, sign*.35*scale, .205*scale])
    lower = np.array([shock_x, -sign*.411*scale, .060*scale])
    row_offset = .72 if sign < 0 else 0.
    # The chassis sites retain the transforms of the original replicate frames.
    spec.site("shock_mount_" + corner).pos[:] = (.62*scale+shock_x, (sign*.35+row_offset)*scale, .205*scale)
    spec.site("shock_carrier_" + corner).pos[:] = lower
    inner_arm = np.array([x, sign*.272*scale, -.116*scale])
    outer_arm = np.array([-.017*scale, -sign*.376*scale, -.010*scale])
    spec.site("arm_mount_" + corner).pos[:] = scale*np.array([.62, sign*.272+row_offset, -.116])
    spec.site("arm_carrier_" + corner).pos[:] = outer_arm
    # A gusset and two mounting ears make the eye-to-bolt connection visible.
    box(chassis, start + [0, -sign*.045*scale, -.045*scale], (.079*scale, .047*scale, .073*scale), DARK)
    for direction in (-1, 1):
        ear = [direction*.039*scale, 0, 0]
        box(chassis, start + ear, (.013*scale, .043*scale, .040*scale), METAL)
        box(carrier, lower + ear, (.013*scale, .043*scale, .040*scale), METAL)
    cylinder(chassis, start, .025*scale, .063*scale, ALLOY, euler=(0, 90, 0))
    cylinder(carrier, lower, .025*scale, .062*scale, ALLOY, euler=(0, 90, 0))
    # Tie the lower control link to pinned mounts instead of ending below the carriage.
    inner_x = x - math.copysign(.092*scale, x)
    link(chassis, [inner_x, sign*.208*scale, -.103*scale], inner_arm, .034*scale, DARK)
    box(chassis, inner_arm, (.034*scale, .039*scale, .034*scale), METAL,
        name="lower_chassis_mount_" + corner)
    cylinder(chassis, inner_arm, .024*scale, .044*scale, ALLOY, euler=(0, 90, 0))
    box(carrier, outer_arm, (.038*scale, .036*scale, .034*scale), METAL,
        name="lower_carrier_mount_" + corner)
    cylinder(carrier, outer_arm, .024*scale, .050*scale, ALLOY, euler=(0, 90, 0))

    # Stack the gray carrier, black bearing, and blue rotating fork face to face.
    top = make_steering_fork(spec, knuckle, corner, radius, half_width, scale)
    box(carrier, [0, -sign*.376*scale, .098*scale], (.049*scale, .035*scale, .129*scale), DARK,
        name="rail_housing_" + corner)
    link(carrier, lower, [0, -sign*.366*scale, .053*scale], .028*scale, METAL)
    bearing_center = top + .047*scale
    beam_center = top + .094*scale
    cylinder(carrier, [0, 0, bearing_center], .062*scale, .025*scale, DARK,
             euler=(0, 0, 0), name="steering_bearing_" + corner)
    box(carrier, [0, -sign*.190*scale, beam_center], (.054*scale, .209*scale, .022*scale), METAL,
        solid=True, name="upper_carrier_arm_" + corner)
    cylinder(carrier, [0, 0, beam_center], .072*scale, .022*scale, METAL, euler=(0, 0, 0), solid=True)
    link(carrier, [0, -sign*.362*scale, .108*scale],
         [0, -sign*.233*scale, beam_center], .029*scale, ALLOY)
    joint = spec.joint("suspension_" + corner)
    if design.damper == "sealed":
        joint.stiffness *= .91
        joint.damping *= 1.40
    else:
        joint.stiffness *= 1.04
        joint.damping *= 1.08


def design_rover(spec, config, design, scale, geo=False):
    make_body(spec, spec.body(config["chassis"]), design.body, scale, geo)
    tire_mesh = None
    for wheel in config["wheels"]:
        tire = spec.geom(wheel["geom"])
        body = tire.parent
        for geom in list(body.geoms):
            if geom.name != tire.name:
                spec.delete(geom)
        tire.rgba[3] = 0.
        base_width = tire.size[1]
        factor, friction = {"trail": (1., .94), "dune": (1.29, .80), "rock": (.92, 1.10)}[design.wheel]
        tire.size[1] *= factor
        tire.friction[0] = friction
        if factor > 1.:
            side = -1. if wheel["side"] == "right" else 1.
            body.parent.parent.pos[1] += side * (tire.size[1]-base_width)
        if tire_mesh is None:
            tire_mesh = make_tire_mesh(spec, *tire.size[:2], design.wheel)
        dress_wheel(body, tire_mesh, *tire.size[:2], design.wheel)
        make_carrier(spec, wheel, tire, scale, design)
    for suffix in ("fl", "fr", "rl", "rr"):
        spec.tendon("shock_" + suffix).rgba[3] = 0.
