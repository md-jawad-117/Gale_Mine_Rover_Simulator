"""Run the orbital terrain viewer or a local wheel mobility trial."""

import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import mujoco as mj
from mujoco import viewer
import numpy as np

from stability import add_reaction_wheels
from soil import TREAD_SOIL, apply_soil_force
from drive_presets import PRESETS, resize_wheels, rover_size
from rover_design import PARTS, default_design, design_rover
from suspension_view import draw_dampers, shock_mounts


ROOT = Path(__file__).resolve().parent
COURSES = {"firm": -5.0, "sand": 0.0, "climb": 5.0}
GRADE = math.tan(math.radians(12))


def ground(x, y):
    """Return elevation, eastward grade and empirical soil coefficients."""
    if abs(x) > 12:
        return None
    for course, center in COURSES.items():
        if abs(y - center) <= 2:
            grade = GRADE if course == "climb" and x > -5 else 0.0
            if course == "firm":
                return 0.0, grade, 2.0e6, .80, .06, .015
            return max(0, x + 5) * grade, grade, 3.0e4, .53, .31, .10
    return None


def named_id(model, kind, name):
    index = mj.mj_name2id(model, kind, name)
    if index < 0:
        raise ValueError(f"Missing {kind.name} {name!r} in the rover model")
    return index


def load_trial(args):
    config_path = args.rover or (ROOT / "rovers" / PRESETS[args.preset or "compact"]).with_suffix(".json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    scene = mj.MjSpec.from_file(str(ROOT / "scenes" / "course.xml"))
    rover = mj.MjSpec.from_file(str(config_path.parent / config["model"]))
    if args.preset == "cargo":
        rover_size(rover, 1.30)
    wheel_lift = 0.
    if args.wheel_size != 100:
        wheel_lift = resize_wheels(rover, config, args.wheel_size / 100, args.preset in (None, "compact") and args.rover is None)
    if args.design is not None:
        design_rover(rover, config, args.design, 1.30 if args.preset == "cargo" else 1.)
        add_reaction_wheels(rover, config["chassis"], 1.30 if args.preset == "cargo" else 1.)
    start_x = -6.5 if args.course == "climb" else -9
    mount = scene.worldbody.add_frame(pos=[start_x, COURSES[args.course], wheel_lift])
    scene.attach(rover, prefix="rover_", frame=mount)
    model = scene.compile()
    data = mj.MjData(model)
    chassis = named_id(model, mj.mjtObj.mjOBJ_BODY, "rover_" + config["chassis"])
    wheels = []
    for wheel in config["wheels"]:
        geom = named_id(model, mj.mjtObj.mjOBJ_GEOM, "rover_" + wheel["geom"])
        drive = named_id(model, mj.mjtObj.mjOBJ_ACTUATOR, "rover_" + wheel["actuator"])
        joint = model.actuator_trnid[drive, 0]
        if (
            model.geom_type[geom] != mj.mjtGeom.mjGEOM_CYLINDER
            or model.actuator_trntype[drive] != mj.mjtTrn.mjTRN_JOINT
            or model.jnt_type[joint] != mj.mjtJoint.mjJNT_HINGE
            or model.geom_bodyid[geom] != model.jnt_bodyid[joint]
        ):
            raise ValueError(f"{wheel['geom']} needs a cylinder on the driven hinge body")
        sign = wheel.get("axis_sign", 1)
        if sign not in (-1, 1):
            raise ValueError("axis_sign must be 1 or -1")
        radius, half_width = model.geom_size[geom, :2]
        model.geom_contype[geom] = 0
        model.geom_conaffinity[geom] = 0
        wheels.append((wheel["geom"], geom, drive, joint, sign, radius, 2 * half_width))
    if not wheels or len({wheel[1] for wheel in wheels}) != len(wheels):
        raise ValueError("Register at least one wheel and list each wheel geom once")
    mj.mj_forward(model, data)
    return model, data, chassis, wheels


def wheel_forces(model, data, wheel, speed, weak, tread="trail"):
    name, geom, drive, _joint, sign, radius, _width = wheel
    center = data.geom_xpos[geom]
    soil = ground(*center[:2])
    data.ctrl[drive] = speed * sign / radius
    if soil is None:
        return [data.time, name, center[0], center[1], 0., 0., 0., 0.]
    height, grade, stiffness, friction, shear_speed, rolling = soil
    if weak and friction < .6:
        stiffness *= .65
        friction *= .72
    grip, shear = TREAD_SOIL[tread]
    friction *= grip
    shear_speed *= shear
    normal = np.array([-grade, 0., 1.])
    normal /= np.linalg.norm(normal)
    return apply_soil_force(model, data, wheel, height, normal, stiffness, friction, shear_speed, rolling)


def trial(args):
    model, data, chassis, wheels = load_trial(args)
    initial_x = data.xpos[chassis, 0]
    tread = args.design.wheel if args.design else "trail"
    samples = []
    sample_interval = max(1, round(.02 / model.opt.timestep))

    def advance(step):
        mj.mj_step1(model, data)
        data.qfrc_applied.fill(0)
        target = args.speed if data.time >= 1 else 0.
        rows = [wheel_forces(model, data, wheel, target, args.weak, tread) for wheel in wheels]
        if step % sample_interval == 0:
            samples.extend(rows)
        mj.mj_step2(model, data)

    steps = max(1, round(args.seconds / model.opt.timestep))
    if args.view:
        mounts = shock_mounts(model) if args.design is not None else ()
        with viewer.launch_passive(model, data) as window:
            window.cam.lookat[:] = [-5, COURSES[args.course], 0]
            window.cam.distance = 12
            window.cam.elevation = -26
            origin = time.monotonic()
            for step in range(steps):
                if not window.is_running():
                    break
                advance(step)
                if step % 10 == 0:
                    if mounts and window.user_scn is not None:
                        with window.lock():
                            window.user_scn.ngeom = 0
                            draw_dampers(window.user_scn, data, mounts,
                                         1.30 if args.preset == "cargo" else 1., args.design.damper)
                    window.sync()
                    time.sleep(max(0., origin + data.time - time.monotonic()))
    else:
        for step in range(steps):
            advance(step)

    data.qfrc_applied.fill(0)
    mj.mj_forward(model, data)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time_s", "wheel", "x_m", "y_m", "slip_ratio", "sinkage_m", "normal_load_N", "longitudinal_force_N"])
        writer.writerows(samples)
    loaded = [row for row in samples if row[0] >= 2 and row[6] > 0]
    print(f"{args.course}: {data.xpos[chassis, 0] - initial_x:.2f} m east in {data.time:.2f} s")
    outside = next((row[0] for row in samples if ground(row[2], row[3]) is None), None)
    if outside is not None:
        print(f"Warning: wheel left the modeled course at {outside:.2f} s. Later travel includes off-course motion.")
        loaded = [row for row in loaded if row[0] < outside]
    if loaded:
        print(f"Loaded samples after settling: median slip {np.median([row[4] for row in loaded]):.1%}; "
              f"median sinkage {100 * np.median([row[5] for row in loaded]):.1f} cm")
    print(f"Saved {args.csv}")


def inspect_map(args):
    from drive import SCENES, Drive, launch
    from flight_research import FlightOptions

    if args.overview:
        viewer.launch_from_path(str(ROOT / "scenes" / SCENES[args.site]))
        return
    drive = Drive(args.site, args.rover, args.drive_config, args.spawn, preset=args.preset,
                  wheel_scale=args.wheel_size/100, design=args.design, earth=args.earth, cold_gas=args.cold_gas or args.gas_perception or args.gas_unlimited,
                  perception=args.gas_perception, ground_assist=not args.no_ground_assist,
                  flight_options=FlightOptions(seed=args.gas_seed, unlimited=args.gas_unlimited,
                                               delayed=args.gas_delayed, predictive=not args.gas_pd),
                  gas_height=args.gas_height, landing=not args.gas_level_only)
    if args.no_stability and drive.stability is not None:
        drive.stability.set_enabled(drive.data, False)
    if args.check:
        print(f"Compiled {args.site}: {drive.model.ngeom} geometries, "
              f"{len(drive.wheels)} driven wheels")
    else:
        launch(drive,auto_record=args.record_home)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("map", help="drive the mine or Gale Crater with the keyboard")
    inspect.add_argument("--site", choices=["gale", "mine"], default="gale")
    mode = inspect.add_mutually_exclusive_group()
    mode.add_argument("--overview", action="store_true", help="open the empty scene in the MuJoCo viewer")
    mode.add_argument("--check", action="store_true", help="compile the drive scene without opening a window")
    map_rover = inspect.add_mutually_exclusive_group()
    map_rover.add_argument("--rover", type=Path, help="use a custom rover MJCF with native terrain contacts")
    map_rover.add_argument("--preset", choices=[*PRESETS,"geotech"])
    inspect.add_argument("--record-home", action="store_true",help="start a LiDAR session at spawn for route return")
    inspect.add_argument("--earth",action="store_true",help="Earth gravity and retuned suspension")
    inspect.add_argument("--drive-config", type=Path, help="wheel mapping JSON; defaults to the rover's .json")
    inspect.add_argument("--spawn", nargs=2, type=float, metavar=("X", "Y"), help="custom Gale spawn in meters")
    inspect.add_argument("--no-stability", action="store_true", help="start with the built-in stability assist disabled")
    inspect.add_argument("--cold-gas", action="store_true", help="enable airborne roll and pitch stabilization")
    inspect.add_argument("--gas-perception", action="store_true",
                         help="start cold gas in onboard LiDAR + IMU mode (P switches predictor)")
    inspect.add_argument("--gas-unlimited", action="store_true", help="enable jets without force caps, gas supply is always unlimited")
    inspect.add_argument("--gas-delayed", action="store_true", help="simulate delay, minimum opening and valve lag")
    inspect.add_argument("--gas-pd", action="store_true", help="use PD instead of predictive control in sensor mode")
    inspect.add_argument("--gas-seed", type=int, default=843, help="nonnegative landing sensor seed")
    inspect.add_argument("--no-ground-assist", action="store_true",
                         help="disable grounded anti-roll jets at startup (Z to toggle)")
    inspect.add_argument("--gas-height", type=float, default=.35, help="minimum wheel clearance to arm jets (m, default 0.35)")
    inspect.add_argument("--gas-level-only", action="store_true", help="stay horizontal instead of matching landing terrain")
    drive = commands.add_parser("trial", help="run a straight-line mobility test")
    drive.add_argument("course", choices=COURSES)
    rover_choice = drive.add_mutually_exclusive_group()
    rover_choice.add_argument("--rover", type=Path)
    rover_choice.add_argument("--preset", choices=PRESETS)
    for command in (inspect, drive):
        command.add_argument("--wheel-size", type=int, choices=(80, 100, 120), default=100,
                             help="wheel radius and width as a percentage of the original")
        command.add_argument("--body", choices=PARTS["body"])
        command.add_argument("--wheel-style", choices=PARTS["wheel"])
        command.add_argument("--damper", choices=PARTS["damper"])
    drive.add_argument("--speed", type=float, default=.45, help="target wheel rim speed (m/s)")
    drive.add_argument("--seconds", type=float, default=15)
    drive.add_argument("--view", action="store_true")
    drive.add_argument("--weak", action="store_true", help="reduce sand stiffness and shear capacity")
    drive.add_argument("--csv", type=Path)
    args = parser.parse_args()
    default_preset = "survey" if args.command == "map" and args.site == "gale" else "compact"
    kit = {part: value for part, value in (("body", args.body), ("wheel", args.wheel_style),
                                           ("damper", args.damper)) if value is not None}
    preset = args.preset or default_preset
    args.design = None
    if not args.rover and preset in ("survey", "cargo", "geotech"):
        # Keep the established comparison baseline for controlled trials.
        defaults = default_design(preset)
        if args.command == "trial":
            defaults = replace(defaults, wheel="trail")
        args.design = replace(defaults, **kit)
    elif kit:
        parser.error("body, wheel style and damper require a Survey or Cargo preset")
    if args.command == "map" and args.rover and args.wheel_size != 100:
        parser.error("set the wheel dimensions in your custom rover MJCF")
    if args.command == "map":
        if args.gas_seed < 0:
            parser.error("--gas-seed must be nonnegative")
        if not math.isfinite(args.gas_height) or args.gas_height <= 0:
            parser.error("--gas-height must be finite and positive")
        if (args.cold_gas or args.gas_perception or args.gas_unlimited) and (args.rover or preset == "compact"):
            parser.error("--cold-gas requires the Survey, Cargo, or Geotech preset")
        inspect_map(args)
    else:
        if not math.isfinite(args.seconds) or args.seconds <= 0 or not math.isfinite(args.speed):
            parser.error("use finite speed and a positive time limit")
        preset_suffix = f"-{args.preset}" if args.preset else ""
        wheel_suffix = f"-{args.wheel_size}" if args.wheel_size != 100 or args.preset else ""
        design_suffix = "".join(f"-{item}" for item in kit.values())
        args.csv = args.csv or ROOT / "results" / (
            f"{args.course}{'-weak' if args.weak else ''}{preset_suffix}{wheel_suffix}{design_suffix}.csv"
        )
        trial(args)


if __name__ == "__main__":
    main()
