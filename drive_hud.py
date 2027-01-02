"""Interactive map, speed control, and artificial horizon for the rover window."""

from contextlib import contextmanager
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from OpenGL import GL
from fast_text import flush, label

from drive_presets import DESTINATIONS, HOME, SITE_RADIUS, WHEEL_SCALES


INK = (.86, .93, .95)
MUTED = (.63, .73, .75)
CYAN = (.35, .87, .90)
AMBER = (1., .72, .36)
ACCENTS = {"Loose sand": AMBER, "Deep sand": (.97, .45, .30), "Mine tunnels": CYAN}
PANEL = (.045, .072, .083, .94)
MIN_SPEED, MAX_SPEED = .4, 20.


@contextmanager
def canvas(width, height):
    GL.glPushAttrib(GL.GL_ALL_ATTRIB_BITS)
    GL.glViewport(0, 0, width, height)
    GL.glMatrixMode(GL.GL_PROJECTION)
    GL.glPushMatrix()
    GL.glLoadIdentity()
    GL.glOrtho(0, width, height, 0, -1, 1)
    GL.glMatrixMode(GL.GL_MODELVIEW)
    GL.glPushMatrix()
    GL.glLoadIdentity()
    for flag in (GL.GL_DEPTH_TEST, GL.GL_LIGHTING, GL.GL_CULL_FACE, GL.GL_TEXTURE_2D):
        GL.glDisable(flag)
    GL.glEnable(GL.GL_BLEND)
    GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
    try:
        yield
        flush()
    finally:
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPopMatrix()
        GL.glPopAttrib()


def shape(points, color, mode=GL.GL_POLYGON, width=1):
    GL.glColor4f(*color) if len(color) == 4 else GL.glColor3f(*color)
    GL.glLineWidth(width)
    GL.glBegin(mode)
    for x, y in points:
        GL.glVertex2f(x, y)
    GL.glEnd()


def rect(x, y, w, h, color):
    shape(((x, y), (x+w, y), (x+w, y+h), (x, y+h)), color)


def circle(x, y, r, color, filled=True):
    points = [(x + r * math.cos(k * math.tau / 48), y + r * math.sin(k * math.tau / 48)) for k in range(48)]
    shape(points, color, GL.GL_POLYGON if filled else GL.GL_LINE_LOOP)


def arrow(x, y, dx, dy, size, color):
    length = math.hypot(dx, dy)
    if length < 1e-6:
        dx, dy, length = 0., -1., 1.
    fx, fy = dx/length, dy/length
    points = [(x+size*(u*fx-v*fy), y+size*(u*fy+v*fx))
              for u, v in ((1, 0), (-.65, -.55), (-.30, 0), (-.65, .55))]
    shape(points[:3], color, GL.GL_TRIANGLES)
    shape((points[0], points[2], points[3]), color, GL.GL_TRIANGLES)
    shape(points, (.035, .06, .07), GL.GL_LINE_LOOP)


def clip_disk(points, nx, ny, offset, sign):
    result = []
    for a, b in zip(points, points[1:] + points[:1]):
        fa = sign * (a[0]*nx + a[1]*ny - offset)
        fb = sign * (b[0]*nx + b[1]*ny - offset)
        if fa >= 0:
            result.append(a)
        if (fa >= 0) != (fb >= 0):
            t = fa / (fa - fb)
            result.append((a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1])))
    return result


def attitude(context, x, y, orientation):
    pitch = math.asin(float(np.clip(orientation[2, 0], -1., 1.)))
    roll = math.atan2(orientation[2, 1], orientation[2, 2])
    r = 47.
    rect(x-74, y-79, 148, 150, PANEL)
    label(context, x-34, y-56, "ATTITUDE", MUTED)
    disk = [(r * math.cos(k*math.tau/64), r * math.sin(k*math.tau/64)) for k in range(64)]
    nx, ny = math.sin(roll), math.cos(roll)
    offset = float(np.clip(math.degrees(pitch)*1.18, -r, r))
    for sign, color in ((-1, (.18, .42, .52)), (1, (.46, .28, .16))):
        points = clip_disk(disk, nx, ny, offset, sign)
        shape([(x+a, y+b) for a, b in points], color)
    half = math.sqrt(max(0., r*r-offset*offset))
    shape(((x+offset*nx-half*ny, y+offset*ny+half*nx),
           (x+offset*nx+half*ny, y+offset*ny-half*nx)), INK, GL.GL_LINES, 2)
    circle(x, y, r, MUTED, filled=False)
    for angle in (-60, -30, 0, 30, 60):
        angle = math.radians(angle)
        dx, dy = math.sin(angle), -math.cos(angle)
        shape(((x+(r-4)*dx, y+(r-4)*dy), (x+r*dx, y+r*dy)), INK, GL.GL_LINES)
    shape(((x-22, y), (x-8, y), (x, y+4), (x+8, y), (x+22, y)), AMBER, GL.GL_LINE_STRIP, 2)
    label(context, x-64, y+61, f"P {math.degrees(pitch):+5.1f}  R {math.degrees(roll):+5.1f}", INK)


class Hud:
    def __init__(self, scenes):
        image = np.load(Path(scenes) / "gale-navigation.npy", allow_pickle=False)
        self.photo = np.ascontiguousarray(np.stack(
            [np.clip(image * k + b, 0, 255).astype(np.uint8)
             for k, b in ((.93, 18), (.75, 16), (.62, 13))], axis=-1)[::-1])
        self.size = (1200, 760)
        self.buttons = []
        self.slider = (0, 0, 0, 0)
        self.map_rect = None
        self.map_texture = None

    def layout(self, width, height, map_mode):
        self.size = (width, height)
        self.buttons = []
        if map_mode:
            side = max(70, min(width - 252, height - 112))
            left = 236 + max(0, (width - 247 - side) // 2)
            self.map_rect = left, 57, side
            self.slider = (26, 526, 176, 20)
        else:
            self.map_rect = None
            self.slider = (23, min(height - 97, 169), 138, 23)

    @staticmethod
    def inside(box, x, y):
        bx, by, w, h = box
        return bx <= x <= bx+w and by <= y <= by+h

    def speed_at(self, x):
        t = float(np.clip((x-self.slider[0])/self.slider[2], 0., 1.))
        return MIN_SPEED + (MAX_SPEED - MIN_SPEED) * t**1.65

    def button(self, context, box, text, action, selected=False, color=INK):
        x, y, w, h = box
        rect(x, y, w, h, (.12, .26, .29) if selected else (.092, .15, .17))
        if selected:
            rect(x, y, 3, h, CYAN)
        label(context, x+9, y+h/2+4, text, color)
        self.buttons.append((box, action))

    def stability_switch(self, context, box, enabled):
        state = "ON" if enabled else "OFF"
        self.button(context, box, f"STABILITY {state} [G]", ("stability", None),
                    selected=enabled, color=INK if enabled else AMBER)

    def gas_switch(self, context, box, enabled):
        state = "ON" if enabled else "OFF"
        self.button(context, box, f"COLD GAS {state} [X]", ("gas", None),
                    selected=enabled, color=INK if enabled else AMBER)

    def predictor_switch(self, context, box, perception):
        name = "LIDAR+IMU" if perception else "SIM MAP"
        self.button(context, box, f"{name} [P]", ("predictor", None),
                    selected=perception, color=CYAN if perception else INK)

    def hit(self, x, y):
        if self.inside(self.slider, x, y):
            return ("speed", self.speed_at(x))
        for box, action in reversed(self.buttons):
            if self.inside(box, x, y):
                return action
        if self.map_rect:
            left, top, side = self.map_rect
            if self.inside((left, top, side, side), x, y):
                return ("spawn", ((2 * (x-left)/side - 1) * SITE_RADIUS,
                                  (1 - 2 * (y-top)/side) * SITE_RADIUS))
        return None

    def slider_draw(self, context, speed):
        x, y, w, h = self.slider
        t = ((speed-MIN_SPEED)/(MAX_SPEED-MIN_SPEED))**(1/1.65)
        rect(x, y+h/2-2, w, 4, (.22, .32, .35))
        rect(x, y+h/2-2, w*t, 4, CYAN)
        circle(x+w*t, y+h/2, 5.5, CYAN)
        label(context, x, y-4, f"MAX SPEED  {speed:.1f} m/s")

    def stability_readout(self, context, assist, right, top):
        left = right-202
        rect(left, top, 202, 177, PANEL)
        if hasattr(assist,"level"):
            level = assist.level
            label(context,left+9,top+170,level.state+("  |  PARK" if level.holding else ""),CYAN)
        label(context, left+9, top+16, assist.status.upper(), CYAN if assist.enabled else MUTED)
        label(context, left+9, top+34, "BODY TORQUE (N m)", MUTED)
        label(context, left+89, top+52, "REQ", MUTED)
        label(context, left+150, top+52, "ACT", MUTED)
        for i, axis in enumerate(("ROLL", "PITCH")):
            y = top+68+i*25
            requested = assist.requested_body_torque[i]
            actual = assist.applied_body_torque[i]
            label(context, left+9, y, axis)
            label(context, left+77, y, f"{requested:+6.1f}", MUTED)
            color = AMBER if assist.limited_by[i] else CYAN
            label(context, left+137, y, f"{actual:+6.1f}", color)
            center = left+101
            span = 80*float(np.clip(actual/assist.rated_torque, -1., 1.))
            rect(center-80, y+5, 160, 3, (.22, .32, .35))
            rect(center-1, y+4, 2, 5, MUTED)
            rect(center+min(0., span), y+5, abs(span), 3, color)
        roll, pitch = assist.peak_body_torque
        label(context, left+9, top+118, f"PEAK ABS   {roll:.1f} / {pitch:.1f}", MUTED)
        label(context, left+9, top+135, f"FLYWHEEL SPEED   {assist.momentum_fraction:.0%}", MUTED)
        limits = "  ".join(f"{axis}: {reason}" for axis, reason in zip(("R", "P"), assist.limited_by) if reason)
        if limits:
            label(context, left+9, top+151, limits, AMBER)

    def wheel_readout(self, context, loads, top):
        x = 14
        compact = self.size[0] < 1000
        panel_width = 276 if compact else 356
        columns = (39, 99, 159, 214) if compact else (43, 132, 210, 275)
        titles = ("UP", "SPR", "SHEAR", "PEAK") if compact else ("SUPPORT", "SPRING", "SHEAR", "PEAK AVG")
        rect(x, top, panel_width, 60+len(loads.rows)*22, PANEL)
        label(context, x+9, top+18, "WHEEL LOADS (N)", CYAN)
        for offset, title in zip(columns, titles):
            label(context, x+offset, top+35, title, MUTED)
        for i, (name, _geom, dof) in enumerate(loads.rows):
            y = top+51+i*22
            label(context, x+9, y, name)
            label(context, x+columns[0], y, f"{loads.normal[i]:6.1f}")
            label(context, x+columns[1], y, f"{loads.spring[i]:6.1f}" if dof is not None else "   --", MUTED)
            label(context, x+columns[2], y, f"{loads.shear[i]:6.1f}", MUTED)
            label(context, x+columns[3], y, f"{loads.peak[i]:6.1f}", MUTED)
            rect(x+columns[0], y+5, panel_width-columns[0]-14, 3, (.22, .32, .35))
            rect(x+columns[0], y+5, (panel_width-columns[0]-14)*min(1., loads.normal[i]/max(1., loads.bar_scale)), 3, CYAN)
        label(context, x+9, top+52+len(loads.rows)*22, "L  Clear peaks", MUTED)

    def driving(self, drive, context, width, height):
        self.layout(width, height, False)
        x, y, w, h = self.slider
        with canvas(width, height):
            rect(x-9, y-23, w+18, h+31, PANEL)
            self.slider_draw(context, drive.max_speed)
            dial = max(107, round(height*.32))
            attitude(context, width-89, dial, drive.orientation)
            datum, clearance = drive.elevation()
            rect(width-163, dial+78, 148, 85, PANEL)
            label(context, width-151, dial+97, "ELEVATION")
            if drive.survey:
                label(context, width-151, dial+114, f"{drive.survey.pos[2]:+.1f} m local", MUTED)
            else:
                label(context, width-151, dial+114, f"{datum:+.1f} m datum", MUTED)
            label(context, width-151, dial+130, f"{clearance:+.2f} m ground", MUTED)
            fx, fy = (drive.survey.rotation if drive.survey else drive.orientation)[:2, 0]
            heading = math.degrees(math.atan2(fx, fy)) % 360
            if drive.survey:
                heading = round(heading-90.,1)%360
            arrow(width-142, dial+148, fx, -fy, 8, CYAN)
            label(context, width-127, dial+152, f"{heading:05.1f} deg " + ("L" if drive.survey else "N"), MUTED)
            if drive.stability is not None:
                self.stability_switch(context, (width-163, dial+171, 148, 26), drive.stability.enabled)
                self.gas_switch(context, (width-163, dial+200, 148, 26), drive.cold_gas.enabled)
                self.predictor_switch(context, (width-163, dial+229, 148, 26), drive.cold_gas.perception)
                self.stability_readout(context, drive.stability, width-15, dial+255)
            if drive.waypoint is not None and drive.site == "gale":
                delta = np.asarray(drive.waypoint) - drive.position[:2]
                forward = drive.orientation[:2, 0]
                distance = np.linalg.norm(delta)
                tx = forward[1]*delta[0] - forward[0]*delta[1]
                ty = -float(forward @ delta)
                rect(14, y+36, 156, 44, PANEL)
                arrow(37, y+58, tx, ty, 13, CYAN)
                label(context, 59, y+55, "WAYPOINT")
                label(context, 59, y+69, f"{distance:.0f} m", MUTED)
            self.wheel_readout(context, drive.wheel_loads, y+86 if drive.waypoint is not None else y+42)

    def marker(self, context, label_text, x, y, color, action=None, radius=0., label_offset=0.):
        if radius > 0:
            circle(x, y, radius, (*color, .24))
        circle(x, y, 5, color)
        text_width = sum(context.charWidth[ord(char)] for char in label_text)
        rect(x+7, y-9+label_offset, text_width+8, 18, PANEL)
        label(context, x+10, y+4+label_offset, label_text, color)
        if action:
            self.buttons.append(((x-5, y-5, 10, 10), action))
            self.buttons.append(((x+7, y-9+label_offset, text_width+8, 18), action))

    def draw_map_texture(self, left, top, side):
        GL.glEnable(GL.GL_TEXTURE_2D)
        try:
            if self.map_texture is None:
                self.map_texture = int(GL.glGenTextures(1))
                GL.glBindTexture(GL.GL_TEXTURE_2D, self.map_texture)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
                GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
                GL.glPushClientAttrib(GL.GL_CLIENT_PIXEL_STORE_BIT)
                try:
                    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
                    GL.glPixelStorei(GL.GL_UNPACK_ROW_LENGTH, 0)
                    GL.glPixelStorei(GL.GL_UNPACK_SKIP_PIXELS, 0)
                    GL.glPixelStorei(GL.GL_UNPACK_SKIP_ROWS, 0)
                    height, width = self.photo.shape[:2]
                    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB, width, height, 0,
                                    GL.GL_RGB, GL.GL_UNSIGNED_BYTE, self.photo)
                finally:
                    GL.glPopClientAttrib()
            else:
                GL.glBindTexture(GL.GL_TEXTURE_2D, self.map_texture)
            GL.glTexEnvi(GL.GL_TEXTURE_ENV, GL.GL_TEXTURE_ENV_MODE, GL.GL_REPLACE)
            GL.glBegin(GL.GL_QUADS)
            for u, v, x, y in ((0, 1, left, top), (1, 1, left+side, top),
                               (1, 0, left+side, top+side), (0, 0, left, top+side)):
                GL.glTexCoord2f(u, v)
                GL.glVertex2f(x, y)
            GL.glEnd()
        finally:
            GL.glDisable(GL.GL_TEXTURE_2D)

    def show_map(self, drive, context, width, height, preset, wheel_scale, status, design=None,
                 stability_enabled=None, gas_enabled=False, perception=False):
        self.layout(width, height, True)
        left, top, side = self.map_rect
        mj.mjr_rectangle(mj.MjrRect(0, 0, width, height), .039, .062, .071, 1.)
        with canvas(width, height):
            self.draw_map_texture(left, top, side)
            rect(12, 44, 209, min(height-57, 619), PANEL)
            label(context, left, 33, "GALE CRATER   /   FIELD MAP")
            label(context, left+side-33, 32, "N")
            arrow(left+side-15, 27, 0, -1, 7, CYAN)
            label(context, left, top+side+21, "Left click: respawn   |   Right click: waypoint   |   C: resume", MUTED)
            label(context, 25, 67, "TRAVEL")
            for index, (name, _destination) in enumerate(DESTINATIONS.items()):
                self.button(context, (24, 77+30*index, 180, 24), name, ("destination", name), color=ACCENTS[name])
            self.button(context, (24, 169, 180, 24), "Landing area", ("spawn", HOME))
            label(context, 25, 219, "ROVER")
            for index, (name, text) in enumerate((("compact", "Compact / skid steer"),
                                                  ("survey", "Survey / 4-wheel steer"),
                                                  ("cargo", "Cargo / larger survey"), ("geotech","Geotech / inspection"))):
                self.button(context, (24, 225+24*index, 180, 22), text, ("preset", name), preset == name)
            label(context, 25, 335, "WHEEL SIZE  (RADIUS + WIDTH)")
            for index, scale in enumerate(WHEEL_SCALES):
                self.button(context, (24+60*index, 347, 55, 23), f"{scale:.0%}", ("wheel", scale), wheel_scale == scale)
            if preset in ("survey", "cargo", "geotech") and design is not None:
                for i, (field, name) in enumerate((("body", "Body"), ("wheel", "Tread"), ("damper", "Damper"))):
                    self.button(context, (24, 379+27*i, 180, 23),
                                f"{name}  /  {getattr(design, field).title()}  >", ("part", field), color=CYAN)
            else:
                label(context, 25, 407, "Parts kits available on", MUTED)
                label(context, 25, 426, "Survey and Cargo.", MUTED)
            self.button(context, (24, 466, 180, 28), "Apply rover here", ("apply", None))
            self.slider_draw(context, drive.max_speed)
            if preset in ("survey", "cargo", "geotech"):
                if stability_enabled is None:
                    stability_enabled = drive.stability.enabled if drive.stability is not None else True
                top_switch, stride = (548, 24) if height < 645 else (553, 29)
                self.stability_switch(context, (24, top_switch, 180, stride-3), stability_enabled)
                self.gas_switch(context, (24, top_switch+stride, 180, stride-3), gas_enabled)
                self.predictor_switch(context, (24, top_switch+2*stride, 180, stride-3), perception)
            label(context, 25, 653, "Backspace clears waypoint.", MUTED)
            if status:
                limit = max(12, (side-24)//11)
                message = status if len(status) <= limit else status[:limit-3]+"..."
                rect(left+6, top+side-30, side-12, 24, PANEL)
                label(context, left+12, top+side-14, message, AMBER)

            def project(x, y):
                return left + (x / SITE_RADIUS + 1)*side/2, top + (1-y / SITE_RADIUS)*side/2

            for name, (position, radius, _entry, _params) in DESTINATIONS.items():
                x, y = project(*position)
                self.marker(context, name, x, y, ACCENTS[name], ("destination", name),
                            radius * side / (2*SITE_RADIUS))
            x, y = project(*HOME)
            self.marker(context, "Landing area", x, y, INK, ("spawn", HOME), label_offset=-17)
            if drive.site == "gale":
                x, y = project(*np.clip(drive.position[:2], -SITE_RADIUS, SITE_RADIUS))
                fx, fy = drive.orientation[:2, 0]
                arrow(x, y, fx, -fy, 12, CYAN)
                rect(left, 36, 310, 18, PANEL)
                heading = math.degrees(math.atan2(fx, fy)) % 360
                label(context, left+6, 49,
                      f"YOU  E {drive.position[0]:+.1f}  N {drive.position[1]:+.1f} m  |  {heading:05.1f} deg")
                if drive.waypoint is not None:
                    wx, wy = project(*drive.waypoint)
                    circle(wx, wy, 8, CYAN, filled=False)
                    nearby = (*[site[0] for site in DESTINATIONS.values()], HOME)
                    if all(np.linalg.norm(np.asarray(project(*point)) - [wx, wy]) > 32 for point in nearby):
                        self.marker(context, "Waypoint", wx, wy, CYAN)
