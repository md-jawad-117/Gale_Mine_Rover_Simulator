"""Reproduce the README descent with the same forward command and G enabled."""
import argparse
import csv
import math
from pathlib import Path

import mujoco as mj
import numpy as np

import terrain_view
from drive import Drive, render_world
from flight_research import FlightOptions
from rover_design import RoverDesign

START = (1.5, -854.5)
BEARING = 82.1
DURATION = 16.


def setup(enabled):
    d = Drive("gale", spawn=START, preset="survey", wheel_scale=1.2,
              design=RoverDesign(body="expedition", wheel="dune", damper="coilover"),
              cold_gas=enabled, perception=True, flight_options=FlightOptions(unlimited=False, seed=843))
    yaw = math.radians(90.-BEARING)
    q = d.free_q
    d.model.qpos0[q+3:q+7] = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
    d.reset()
    # Restore the exact start line after suspension settling on the slope.
    data = d.data
    heading = math.atan2(d.orientation[1, 0], d.orientation[0, 0])
    delta = yaw-heading
    rot = np.array([math.cos(delta/2), 0., 0., math.sin(delta/2)])
    mj.mju_mulQuat(data.qpos[q+3:q+7], rot, data.qpos[q+3:q+7].copy())
    data.qpos[q:q+2] = START
    data.qvel.fill(0.)
    mj.mj_forward(d.model, data)
    assert d.stability.enabled
    return d


class Capture:
    """Use the interactive renderer with a fixed world-relative tracking angle."""
    def __init__(self, d):
        self.context = mj.MjrContext(d.model, mj.mjtFontScale.mjFONTSCALE_100)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.scene = mj.MjvScene(d.model, maxgeom=6000)
        self.options = mj.MjvOption()
        self.camera = mj.MjvCamera()
        self.camera.azimuth = 103.
        self.camera.elevation = -22.
        self.camera.distance = 4.75
        self.rgb = np.empty((350, 560, 3), np.uint8)

    def save(self, d, file):
        from PIL import Image
        self.camera.lookat[:] = d.position + [.22, .1, -.04]
        h, w = self.rgb.shape[:2]
        render_world(d, self.options, self.camera, self.scene, self.context, w, h, "chase")
        mj.mjr_readPixels(self.rgb, None, mj.MjrRect(0, 0, w, h), self.context)
        Image.fromarray(self.rgb[::-1]).save(file, compress_level=1)


def descent(enabled, folder, frames):
    d = setup(enabled)
    prefix = "on" if enabled else "off"
    gas = d.cold_gas
    capture = Capture(d) if frames else None
    dt = d.model.opt.timestep
    print(f"Force limits: {gas.jet_limit:.3f} N per jet, {gas.total_limit:.3f} N combined", flush=True)
    states = []
    try:
        with (folder / (prefix+".csv")).open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("time_s", "east_m", "north_m", "z_m", "speed_m_s", "tilt_deg",
                             "contact", "thrust_N", "ground_side", "stability", "predictor"))
            for i in range(round(DURATION/dt)+1):
                d.step(1., 0., boost=True)
                if gas.thrust.max() > gas.jet_limit+1e-8 or gas.thrust.sum() > gas.total_limit+1e-8:
                    raise RuntimeError(f"Force limit exceeded at step {i}")
                states.append(d.data.qpos.copy())
                touching, _ = d.stability.contacts(d.model, d.data, d.soil_support)
                speed = np.linalg.norm(d.data.qvel[d.chassis_dof:d.chassis_dof+3])
                tilt = math.degrees(math.acos(np.clip(d.orientation[2, 2], -1., 1.)))
                writer.writerow((i*dt, *d.position, speed, tilt, int(touching), gas.thrust.sum(),
                                 gas.ground_side, int(d.stability.enabled), gas.navigator.state))
                if capture and i % 40 == 0 and i*dt >= 4.:
                    capture.save(d, folder / f"{prefix}_{i//40:03}.png")
        print(prefix, "complete", flush=True)
    finally:
        if capture:
            capture.context.free()
    return np.array(states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/mountain"))
    parser.add_argument("--frames", action="store_true", help="also write 12.5 fps PNG frames using OpenGL")
    args = parser.parse_args()
    # Interactive drives randomize rocks each session. Pin the course here.
    terrain_view.ROCK_SEED = 843
    args.out.mkdir(parents=True, exist_ok=False)
    if args.frames:
        import glfw
        if not glfw.init():
            raise RuntimeError("OpenGL desktop required")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        window = glfw.create_window(560, 350, "Gale descent", None, None)
        if not window:
            glfw.terminate()
            raise RuntimeError("Could not open the capture context")
        glfw.make_context_current(window)
    try:
        on = descent(True, args.out, args.frames)
        off = descent(False, args.out, args.frames)
        with (args.out/"on.csv").open() as f:
            first = next((i for i, r in enumerate(csv.DictReader(f)) if float(r["thrust_N"]) > 0.), None)
        if first is None:
            raise RuntimeError("No thrust recorded in the gas-on descent")
        np.testing.assert_allclose(on[:first], off[:first], rtol=0, atol=1e-9)
        print(f"Matched until first thrust at step {first}.")
    finally:
        if args.frames:
            glfw.destroy_window(window)
            glfw.terminate()


if __name__ == "__main__":
    main()
