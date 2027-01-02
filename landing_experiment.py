"""Reproducible, paired MuJoCo landing experiments. Truth is confined to setup and scoring."""
import argparse
import csv
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from drive import Drive
from flight_research import FlightOptions


MODES = ("passive", "map", "sensor_pd", "predictive", "delayed")
# Scene, Earth gravity, launch x (Gale uses home), forward speed, upward speed.
CASES = {"pad": ("mine", False, -27., 2., 2.5),
         "ramp": ("mine", False, -14., 3., 2.5),
         "crest": ("mine", False, -16., -1.55, 2.65),
         "earth": ("mine", True, -27., 3., 4.1),
         "gale": ("gale", False, None, 12., 2.65)}


def trial(d, case, seed, mode):
    _, _, x, speed, vz = CASES[case]
    rng = np.random.default_rng(seed)
    gas = d.cold_gas
    gas.options = FlightOptions(seed=seed, unlimited=mode == "unlimited",
                                delayed=mode == "delayed", predictive=mode != "sensor_pd")
    gas.valves.opt = gas.navigator.options = gas.options
    gas.set_perception(mode not in ("map", "passive"))
    gas.set_enabled(mode != "passive")
    d.reset()
    d.stability.set_enabled(d.data, False)
    data, model = d.data, d.model
    if x is not None:
        data.qpos[d.free_q:d.free_q+3] = [x, 0., d.ground_height(x, 0.)+.57]
    else:
        data.qpos[d.free_q+2] += .18
    launch = np.array([speed, 0., vz, -.24, .34, .06])
    launch += rng.normal(size=6)*[.12, .04, .055, .14, .16, .07]
    data.qvel[d.chassis_dof:d.chassis_dof+6] = launch
    mj.mj_forward(model, data)
    contact_times = {}
    impact = prediction = None
    forecasts = []
    max_force = 0.
    impulse = peak = armed = covered = 0.
    dt = model.opt.timestep
    while data.time < 4.:
        d.step(0., 0.)
        if impact is None:
            impulse += dt*gas.thrust.sum()
            max_force = max(max_force, gas.thrust.sum())
            if not gas.options.unlimited:
                assert gas.thrust.sum() <= gas.total_limit+1.e-6 and max(gas.thrust) <= gas.jet_limit+1.e-6
            if gas.target is not None:
                armed += dt
                if gas.perception and gas.navigator.state == "PATCH":
                    covered += dt
                    if (np.isfinite(gas.navigator.eta).all() and
                            abs(gas.next_scan-(data.time-dt)-.02) < 1.e-8):
                        forecasts.append((data.time-dt, data.time-dt+min(gas.navigator.eta)))
                        if prediction is None:
                            prediction = forecasts[-1][1]
        load = 0.
        for i, contact in enumerate(data.contact):
            wheel = next((int(g) for g in contact.geom if g in gas.wheels), None)
            if wheel is None or contact.dist > .001:
                continue
            force = np.zeros(6)
            mj.mj_contactForce(model, data, i, force)
            if force[0] <= .1:
                continue
            contact_times.setdefault(wheel, data.time)
            load += force[0]
        peak = max(peak, load)
        if impact is None and contact_times:
            impact = data.time
            xy = data.geom_xpos[gas.wheels, :2]
            h = [d.ground_height(*p) for p in xy]
            if None in h:
                raise RuntimeError("No evaluation surface")
            gradient = np.linalg.lstsq(xy-xy.mean(0), h-np.mean(h), rcond=None)[0]
            normal = np.r_[-gradient, 1.]
            angle = math.degrees(math.acos(np.clip(d.orientation[:, 2] @ normal /
                                                   np.linalg.norm(normal), -1., 1.)))
        if impact is not None and data.time >= impact+.25:
            break
    if impact is None:
        raise RuntimeError(f"No wheel impact in {case} {mode} {seed}")
    if impact < .3:
        raise RuntimeError(f"Premature impact, inspect launch geometry in {case}")
    late = [p for when, p in forecasts if .2 <= impact-when <= .3]
    return dict(case=case, seed=seed, mode=mode, impact_s=impact, tilt_deg=angle,
                wheels_250ms=len(contact_times),
                spread_ms=1000*(max(contact_times.values())-impact) if len(contact_times)==4 else None,
                peak_wheel_sum_N=peak, impulse_Ns=impulse, armed_s=armed,
                patch_fraction=covered/armed if armed and gas.perception else None,
                max_thrust_N=max_force, late_eta_error_ms=1000*(late[-1]-impact) if late else None,
                first_eta_error_ms=1000*(prediction-impact) if prediction is not None else None)


def summarize(rows, directory, modes=MODES):
    rng = np.random.default_rng(965)
    baseline = {(r["case"], r["seed"]): r["tilt_deg"] for r in rows if r["mode"]=="passive"}
    with (directory/"summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "mode", "n", "mean_deg", "median_deg", "p90_deg",
                         "mean_delta_vs_passive_deg", "bootstrap_low", "bootstrap_high",
                         "all_wheels_250ms", "mean_spread_ms_complete", "mean_peak_N",
                         "mean_impulse_Ns", "eta_count", "eta_mae_ms", "armed_count", "late_count", "late_mae_ms"])
        for case in ["all", *CASES]:
            for mode in modes:
                group = [r for r in rows if r["mode"] == mode and case in ("all", r["case"])]
                if not group:
                    continue
                def values(key):
                    return np.array([r[key] for r in group if r[key] is not None])
                tilt = values("tilt_deg")
                delta = tilt-[baseline[r["case"], r["seed"]] for r in group]
                # Resample whole seed blocks, preserving pairing across scenes.
                seeds = sorted(set(r["seed"] for r in group))
                blocks = [np.mean([v for v, r in zip(delta, group) if r["seed"]==s]) for s in seeds]
                ci = np.percentile(rng.choice(blocks, (4000, len(seeds))).mean(1), [2.5, 97.5])
                eta = values("first_eta_error_ms")
                late = values("late_eta_error_ms")
                spread = values("spread_ms")
                writer.writerow([case, mode, len(group), tilt.mean(), np.median(tilt),
                                 np.percentile(tilt, 90), delta.mean(), *ci, len(spread),
                                 spread.mean() if len(spread) else None, values("peak_wheel_sum_N").mean(),
                                 values("impulse_Ns").mean(), len(eta), abs(eta).mean() if len(eta) else None,
                                 np.count_nonzero(values("armed_s")), len(late), abs(late).mean() if len(late) else None])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--include-uncapped", action="store_true",
                        help="also run the legacy comparison without force limits")
    args = parser.parse_args()
    modes = MODES + ("unlimited",) if args.include_uncapped else MODES
    if args.seeds <= 0:
        parser.error("positive seed count required")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with (args.out/"trials.csv").open("w", newline="") as f:
        for case, (site, earth, *_) in CASES.items():
            d = Drive(site, preset="survey", cold_gas=True, earth=earth, ground_assist=False)
            for seed in range(840, 840+args.seeds):
                for mode in modes:
                    row = trial(d, case, seed, mode)
                    if not rows:
                        writer = csv.DictWriter(f, fieldnames=row.keys())
                        writer.writeheader()
                    rows.append(row)
                    writer.writerow(row)
                    f.flush()
                print(case, seed, len(rows), flush=True)
    summarize(rows, args.out, modes)


if __name__ == "__main__":
    main()
