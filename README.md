# 🛰️ Gale Crater Space Rover Simulator

**A MuJoCo testbed for designing, driving, and evaluating space rovers.**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat&amp;logo=python&amp;logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Physics-MuJoCo-E76F00?style=flat" alt="Physics simulator MuJoCo">
  <img src="https://img.shields.io/badge/Mapping-LiDAR%20SLAM-078C8F?style=flat" alt="LiDAR mapping and SLAM">
  <img src="https://img.shields.io/badge/Status-Under%20construction-D98E04?style=flat" alt="Status under construction">
</p>

Drive across Gale Crater, compare rover configurations on controlled terrain, and build a 3D map of a fictional tunnel network with simulated LiDAR.

> **Work in progress.** The simulator is under construction. The current build supports rover design experiments, mobility trials, and LiDAR surveying.

## 🎬 Simulator demo

### 🏔️ Mountain descent with and without cold gas thrusters

![Synchronized mountain descent with cold gas thrusters on at left and off at right. G stays on in both runs.](resources/gale-descent.gif)

**Left: thrusters on | Right: thrusters off | G enabled in both runs**

The two views share a clock. Each shows chassis tilt from horizontal, three-dimensional speed and total nozzle force. At 90° the rover is on its side. At 180° it is upside down.

Both Survey rovers start from rest at **E +1.5 m, N −854.5 m, bearing 082.1°** on Mars. They use the Expedition body, **120% Dune wheels**, coilovers and full forward input with a 20 m/s drive setting. The gas-on run uses LiDAR + IMU, capped thrust, unlimited gas and instant valves. Gravity can push the actual speed above the drive setting. The camera follows each rover independently.

[View the full tilt comparison and equations](#cold-gas-results)

### 🧭 Surface driving

![Survey rover driving across the simulated Gale Crater terrain](resources/gale-rover-drive.gif)

## 🎯 Goal of the work

The project connects mechanical design, mobility testing, and onboard perception in one simulator. Students and robotics developers can change a body, tire, or damper, drive the rover through uneven terrain, then run a controlled trial to measure how the change affects slip, sinkage, and wheel loading. The same rover can carry a LiDAR payload, build a local map, and use its estimated route to return to the survey start.

## 🤖 Rover designs

| Survey | Cargo | Geotech |
| --- | --- | --- |
| ![Survey rover with Expedition body, Trail wheels, and visible coil springs](resources/rover-survey.jpg) | ![Cargo rover with Utility body, larger Dune wheels, and enclosed dampers](resources/rover-cargo.jpg) | ![Geotech rover with protective cage, Rock wheels, and raised LiDAR mast](resources/rover-geotech.jpg) |
| Expedition body · Trail tires · Coilover | Utility body · Dune tires · Sealed · Wheel size set to 120% | Scout body · Rock tires · Coilover |

| Preset | Design | Use it to explore |
| --- | --- | --- |
| **Compact** | Rigid four-wheel chassis with fixed wheel axes and left/right speed control | A baseline for turning and traction |
| **Survey** | Four-wheel steering and independent spring-damper travel at each wheel | General mobility, terrain transitions, and LiDAR mapping |
| **Cargo** | Four-wheel steering on a platform 30% larger than Survey, with Utility bodywork by default | How a larger platform affects clearance, maneuvering, and mobility |
| **Geotech** | Survey-derived inspection rover with passive camber articulation, a protective cage, and a compliant instrument mount | Mapping and close inspection with a telescoping LiDAR mast, pan-and-tilt camera, lights, and a simulated winch |

### 🔧 Body, wheels, and suspension

| Design choice | What changes |
| --- | --- |
| **Expedition, Utility, Scout** | Interchangeable body geometry and collision surfaces on the four-wheel-steer chassis |
| **Trail, Dune, Rock** | Trail is the baseline. Dune is wider and favors modeled sand traction. Rock is narrower and has the highest configured sliding friction on rigid ground. |
| **80%, 100%, 120% wheel size** | Scales wheel radius and width while preserving the wheel mass |
| **Coilover** | Uses a stiffer spring and less damping than Sealed. Use it to test a firmer setup that compresses less under the same steady load. |
| **Sealed** | Uses a softer spring and more damping than Coilover. Use it to test a more compliant spring with stronger resistance to rapid suspension motion after a bump. |
| **Active leveling and stability** | Survey, Cargo, and Geotech can trim suspension forces while parked and use reaction wheels to assist pitch and roll. The driving display shows wheel support, spring load, and shear force. Controlled mobility trials use passive suspension. |

The pictured Cargo combines two independent settings. The chassis uses Cargo's **130% platform scale**, and the selected wheel size is **120% of that platform's default wheel size**. The size selector changes wheel geometry independently of the chassis.

Interactive driving starts at a maximum speed of 20 m/s, with Dune tread on Survey, Cargo and Geotech. Hold Shift for full speed. Built-in tires use 25% more sliding friction and soil traction than the previous driving settings. Controlled trials retain their original grip and Trail baseline.

Open the field map with **C** to change rover and equipment. The body, tire, and damper kits are available on the Survey, Cargo, and Geotech driving presets. Tire tread geometry is visual. Traction comes from the cylindrical contact model and the configured surface coefficients.

## 🪐 Simulation environments

| Environment | What you can test |
| --- | --- |
| **Gale Crater surface** | Drive across a 2.07 × 2.07 km HiRISE-derived terrain model with loose and deep sand test areas. A hillside entrance connects the surface to a fictional underground gallery. |
| **Standalone tunnel network** | Practice driving through a gated entrance, ramps, intersections, and branches. Use the Geotech setup for repeat roof scans with a controlled panel displacement. |
| **Mobility courses** | Run repeatable straight-line trials on firm ground, flat sand, or a 12° sandy ramp. Hold the course and speed constant to isolate the effect of a design change. |

![In-simulator Gale Crater field map with surface terrain, destinations, and rover setup controls](resources/gale-field-map.png)

*Gale Crater field map opened by pressing **C**. The map shows the Mars surface, the rover's location, and destinations including the tunnel entrance. The left panel lets you switch rover configurations.*

## 🪨 Inside the tunnel network

![Geotech rover with its raised LiDAR mast inside a rock-walled tunnel](resources/geotech-tunnel-interior.jpg)

*Geotech inside the standalone tunnel scene. The raised LiDAR mast sits above the protective cage, and the front inspection camera is visible below it.*

![Geotech rover driving down an underground passage from a rear chase view](resources/geotech-tunnel-drive.gif)

*Chase view during a simulated drive underground. The passages include changes in grade, junctions, and branches that can be surveyed from the rover.*

## 📡 How LiDAR mapping works

![Overhead view of the saved LiDAR scan with the estimated route through the tunnels](resources/saved-survey-map.png)

*Plan view from a saved LiDAR point cloud. Press **K** during a survey to save a PLY, open it with `python view_survey.py`, and press **T** for this view.*

![Recorded LiDAR point cloud transitioning from plan to a slow, zoomed-in side view of the tunnel grades](resources/lidar-point-cloud.gif)

The animation starts overhead, then zooms tight on the entrance ramp from near-horizontal to show the slope and tunnel height. Color shows local elevation, and the white line traces the estimated rover path.

1. **Sample the surroundings.** The mast-mounted scanner casts 2,560 rays per sweep across 360° at eight sweeps per simulated second. Returns cover roughly 0.35 to 38 m and include simulated range noise.
2. **Estimate the rover's motion.** The mapper integrates simulated ground-relative velocity and gyroscope measurements, with accelerometer updates during steady, slow motion. It registers scans using point-to-plane iterative closest point (ICP) and adds loop-closure constraints when it finds credible revisits.
3. **Build and evaluate a local map.** The viewer displays the accumulated point cloud and estimated path. A separate simulator reference trajectory supports offline pose-error reporting. The map uses the simulated onboard measurements and initial gravity alignment. The simulator pose is used to generate the sensor returns and reference data.
4. **Use or compare the survey.** The return controller can follow the recorded outbound path in reverse using local estimates and clearance checks. The comparison tool aligns two surveys and maps apparent surface displacement where their coverage overlaps.

## 🧰 What we used

| Component | Technology | Role |
| --- | --- | --- |
| Simulator | MuJoCo and MJCF | Rover joints and actuators, terrain contact, and LiDAR raycasting |
| Control and estimation | Python, NumPy, and SciPy | Rover control, scan registration, loop closure, and survey comparison |
| Viewing and reports | GLFW, OpenGL, and Pillow | Interactive rover and point-cloud views, plus offline accuracy plots |

## ⚙️ Setup on Windows

The project was tested with 64-bit Python 3.12. Interactive visualization requires an OpenGL-capable desktop session. To download the project, install Git for Windows and run these commands in **Command Prompt** from the folder where you want to keep it.

```cmd
git clone https://github.com/md-jawad-117/Gale_Mine_Rover_Simulator.git
cd Gale_Mine_Rover_Simulator
```

If you already have a copy, open Command Prompt in that project folder. Set up the Python environment from inside the project folder.

```cmd
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

In later sessions, run the activation command again before launching. The scene and rover assets are included.

## ▶️ Run an experiment

### 🕹️ Drive and map a tunnel

Choose a starting environment.

```cmd
python run.py map
python run.py map --site mine --preset geotech --earth
```

The first command starts Survey on Mars. The second starts Geotech in the standalone tunnel scene under Earth gravity. Add `--record-home` to begin recording at spawn for a return-to-start run.

| Control | Action |
| --- | --- |
| **WASD**, **Space** | Drive and brake |
| **C**, **E** | Open the field map or open the gate when within five metres |
| **I**, **K** | Start or pause LiDAR and save a snapshot |
| **Y** or **Home** | Request a return while stopped, with an active, continuous survey on Survey, Cargo, or Geotech |
| **X** | Toggle all cold gas independently of stability assistance |
| **Z** | Toggle grounded rollover assistance while driving |
| **P** | Switch between the simulator map and onboard LiDAR + IMU landing estimates |
| **G**, **R**, **Esc** | Toggle stability assistance, reset, or exit |
| **T**, **O**, **B**, **H**, **U** | Geotech mast, inspection camera, lights, winch hook, and cable reel |
| **J** | Toggle the roof panel in the standalone Geotech scene |

To compare two roof surveys, record a baseline, reset to the same start, toggle the panel with **J**, then repeat the drive with similar scan coverage. Use the viewer or compare the two PLY files directly.

```cmd
python view_survey.py
python compare_surveys.py "path\to\baseline.ply" "path\to\repeat.ply"
```

### 🧯 Cold gas thruster stabilization

On Survey, Cargo and Geotech, press **X** or click **Cold Gas** in the field map or driving HUD (Tab releases the cursor). Add `--cold-gas` to start with the jets enabled. Switching off clears the current thrust immediately.

```cmd
python run.py map --cold-gas
python run.py map --gas-perception
python run.py map --site mine --preset geotech --earth --cold-gas
```

**Grounded roll assist** defaults to ON whenever cold gas is enabled. Use **Z** while driving to switch this feature independently, or start with `--no-ground-assist`. **X** is the master switch and **G** controls reaction wheels and leveling. The existing double-click launcher enables the assist. The HUD shows ROLL ON/OFF and the side pushed down during a correction.

The controller compares filtered loads on all four wheels, IMU roll and roll rate, and lateral acceleration. It projects the effective center of mass relative to the loaded wheel line 0.28 s ahead. An intervention requires sustained outward motion, more than 80% of the measured load on the low side, support at both ends of that side, and a predicted tipping risk. The extra upper outlets vent upward on the lifting side, pushing that side down. This avoids relying on the lower jets inside the pivot line. The correction stops when roll reverses, support returns or the rover leaves the ground. The flight valves and ground valves never fire together. There is a 140 ms holdoff after a qualified jump lands. This system is intended to prevent a rollover and cannot right an inverted rover. Force caps and valve delay options apply to both sets of outlets. The landing experiment disables ground assistance to preserve the original comparison.

**Airborne stabilization** arms once **every wheel** clears the mapped surface by at least 0.35 m and the rover has no external contact or soil support. They stay armed through descent until first contact. Use `--gas-height 0.60` for bigger jumps only, or add `--gas-level-only` to target horizontal throughout flight.

In flight, exhaust goes down relative to the chassis. The front pair lifts a low nose, the rear pair lifts a low tail, and the left or right pair lifts the low side. The controller mixes these corrections and can briefly fire the opposite jets to brake rotation before overshooting. White plumes show exhaust. The HUD shows the target slope and front-left, front-right, rear-left and rear-right forces in newtons. By default each nozzle is limited to 36% of local weight and the cluster to 60%. The gas supply never runs out. The simulator holds the available force constant regardless of cumulative use.

For rover mass $m$ and local gravitational acceleration $g$, each outlet and the active group obey

```math
0 \le F_i \le 0.36mg, \qquad \sum_i F_i \le 0.60mg.
```

These are simulation settings. On the Survey rover used in the descent they give **102.9 N per nozzle** and **171.5 N combined**. The plume length and brightness respond to the force delivered by each nozzle.

**LIDAR+IMU** uses a rolling 2.5-second window of noisy onboard sweeps (8 Hz, 38 m range). It runs independently of survey recording. An error-state extended Kalman filter combines gyro and accelerometer samples with noisy velocity estimates reconstructed from four simulated Doppler channels. The simulation starts level and uses stationary periods for tilt and gyro calibration. The scanner uses scene geometry to simulate range measurements. The predictor receives measured points only. Physical contact and soil support cut off the flight outlets in both modes.

Press **P** or click the predictor button below Cold Gas to switch. **X** still controls whether gas is enabled. Start with `--gas-perception` to turn both on. Select the mode before takeoff for best coverage. Switching clears the old map and target but preserves an already armed jump. Reset with **R** to compare the same approach. Use the same speed, heading, height threshold and stability setting.

The sensor mode projects four rotating wheel paths under gravity and estimates each first crossing. The HUD shows estimated seconds until impact for FL, FR, RL and RR. A dash means no reliable crossing. At the earliest predicted contact it samples the entire footprint at that same time to avoid mixing patches from different moments. **PATCH** means the jets are tracking a measured landing plane. **CLEARANCE UNKNOWN** leaves the jets unarmed. **UNKNOWN / LEVEL** targets level after arming when the patch is uncertain. Recent scans and a surrounding plane fit can fill small blind spots. Hidden ledges, sparse returns, odometry drift, suspension travel, changes in angular rate and future thrust can shift the estimates. The forecast starts from calibrated wheel locations and noisy suspension encoder readings. A spring-damper model predicts travel in flight.

Compare the same obstacle with and without `--cold-gas`. Use `--no-stability` in both runs if you want to isolate the jets from reaction-wheel assistance and active leveling. This is an experimental recovery assist for limiting rotation. The white exhaust is a visual tracer.

<a id="cold-gas-results"></a>

#### 📈 Mountain descent results

![Chassis tilt over 16 seconds with cold gas thrusters on and off, G enabled in both runs](resources/gale-tilt.gif)

*The dashed line marks the first jet command. The moving cursor shows elapsed simulation time.*

| Recorded tilt | Thrusters on | Thrusters off |
| --- | ---: | ---: |
| 6.00 s | 70.8° | 82.6° |
| 8.00 s | 3.2° | 67.2° |
| 14.00 s | 18.5° | 169.4° |
| **Peak over 16 s** | **73.8°** | **178.5°** |

The chassis and joint positions matched through the first 2,871 steps, before thrust began at **5.742 s**. The animation starts at 4.40 s. Both runs use the same rock layout, sensor seed and airborne motion estimate for G. The gas system can also supply a landing target to G. The comparison measures the effect of enabling that whole system. Ground roll assistance never fired in this run.

The cluster reached its 171.5 N limit. The rover peaked at 73.8° and recovered to 3.2° by 8 s. At 8 s the sensor controller reported **UNKNOWN / LEVEL**. It could arrest the tumble even though it could not resolve a landing plane. Thrust also changed where the rover traveled. A smaller tilt at the same time does not establish a softer landing or better alignment with a particular slope.

[Recorded measurements at 500 Hz](resources/descent.csv) · [Experiment script](mountain_demo.py)

#### 🔁 Repeat the comparison

Double-click **Start Gale Rover.bat** for interactive driving with LiDAR + IMU, capped thrust, unlimited gas and grounded roll assistance. The launcher opens the normal driving session. To repeat the exact mountain setup, use the experiment script from the activated environment.

```cmd
python mountain_demo.py
python mountain_demo.py --frames --out results\mountain_frames
```

The first command writes `on.csv` and `off.csv` under `results\mountain`. The second also captures paired PNG frames at 12.5 fps. Choose a fresh output folder for each run. The script fixes both rock and sensor seeds at 843, checks G and both force limits, and compares the pre-thrust positions. Ordinary drives randomize the rocks. Physics library versions can affect replay.

#### 📐 Wheel-by-wheel landing equations

Every 20 ms the sensor controller looks up to 2.5 s ahead. For estimated position $p_0$, velocity $v_0$, gravity vector $g$ and body-to-world rotation $R$, the forecast approximates continued thrust with a short exponential decay.

```math
p(t)=p_0+v_0t+\frac{1}{2}gt^2+
\int_0^t (t-u)R(u)\hat z\,\frac{F_0}{m}e^{-u/\tau}\,du,
\qquad \tau=0.065\,\mathrm{s}
```

Here $F_0$ is current total force, $m$ is rover mass and $\hat z$ points up in the chassis frame. The code integrates the thrust term numerically. It predicts rotation from gyro rate and decaying angular acceleration, and suspension travel from a damped spring model.

For wheel $i$, let $s_i(t)$ be its local center offset, $r_i$ its radius and $H$ the measured terrain height. The signed gap is

```math
q_i(t)=p(t)+R(t)s_i(t),\qquad
d_i(t)=q_{i,z}(t)-r_i-H(q_{i,x}(t),q_{i,y}(t)).
```

The first positive-to-nonpositive crossing gives each wheel's estimated contact time by linear interpolation. A dash in the HUD means the crossing is unknown. At the earliest valid time, the predictor samples **all four footprint locations at that one instant**. This matters at a ledge where the rear tires may still be over the upper shelf as the front tires pass beyond it.

A least-squares plane $z=ax+by+c$ gives the target normal

```math
n=\frac{(-a,-b,1)}{\sqrt{a^2+b^2+1}}.
```

**PATCH** indicates a usable plane. A poor fit, fewer than two crossings, stale velocity or excessive uncertainty sends an armed controller toward level. A single plane cannot represent two separate shelves or a vertical wall. Hidden terrain and future jet commands can shift first contact.

#### 🚀 Jet forces and rotational braking

The four lower outlets exhaust downward relative to the body. Front jets lift a low nose. Rear jets lift a low tail. The left pair lifts a low left side. Simultaneous pitch and roll corrections use unequal corner forces. For nozzle coordinates $(x_i,y_i)$ relative to the center of mass, the upward reactions $F_i$ produce

```math
F_z=\sum_i F_i,\qquad
\tau_x=\sum_i y_iF_i,\qquad
\tau_y=-\sum_i x_iF_i,\qquad F_i\ge 0.
```

The controller smooths the target normal and transforms it into body coordinates $u=R^\top n$. The roll and pitch error vector and nominal angular acceleration are

```math
\ell=\sqrt{u_x^2+u_y^2},\quad
\theta=\operatorname{atan2}(\ell,u_z),\quad
e=\frac{\theta}{\max(\ell,10^{-8})}(-u_y,u_x),\quad
\alpha_{\rm cmd}=36e-12\omega_{xy}.
```

The rate term brakes rotation as the rover approaches its target. This is why the opposite pair can fire briefly before level. The allocator uses the estimated inertia and nozzle moment arms to convert acceleration into forces. The predictive mode evaluates 18 candidate commands over eight steps spanning 80–480 ms, penalizing tilt, angular rate and sudden changes in force. It repeats the calculation at 50 Hz.

#### ⚖️ Rollover margin on the ground

Ground assistance uses separate upper outlets. It projects the roll angle forward by 0.28 s using outward roll rate. It uses the projected angle $\phi$ to estimate the margin about the loaded tire line.

```math
M=b\cos\phi-h\sin\phi-\frac{a_{\rm out}}{g_0}
(h\cos\phi+b\sin\phi).
```

Here $b$ is the lateral distance from the center of mass to the pivot line, $h$ its height above the tires, $a_{\rm out}$ outward acceleration and $g_0$ local gravity. A negative margin places the resultant outside the support line. The controller can intervene earlier when the margin is small or projected roll is large.

Both tires on the low side must carry load, together exceeding 80% of measured support, with sustained outward rotation. The **upper outlets on the rising side** vent upward to press it down. Correction stops as the roll reverses or support changes. Flight and ground jets cannot fire together. This assists prevention and cannot recover a rover already resting upside down.

[Jet logic](cold_gas.py) · [Wheel forecast](landing_perception.py) · [Estimator and control allocation](flight_research.py) · [Paired landing study](landing_experiment.py)

### Landing research controls

**CAPPED** is the default for the launcher, mountain demo and landing study. Gas supply is unlimited in every mode. For legacy comparisons only, the interactive flag `--gas-unlimited` selects **FREE** and removes the force caps. The study flag `--include-uncapped` adds a sixth comparison labeled `unlimited`. **INSTANT** is the default. **LAG** adds a valve model independently of the caps. Use the same switches after restarting to reproduce an experiment. The mode and gas buttons still work during driving.

```cmd
python run.py map --gas-perception
python run.py map --gas-perception --gas-delayed --gas-seed 842
python run.py map --gas-perception --gas-pd
python -m unittest test_cold_gas test_landing_perception test_flight_research test_ground_roll
python landing_experiment.py --seeds 5 --out results/landing_replay
```

Use a fresh output directory for every run. The experiment writes each trial to trials.csv as it finishes and builds summary.csv after the last trial. Use **P** to compare against the map under the same force and valve settings. For sensor PD versus predictive comparisons, restart with or without `--gas-pd`. The controller never debits a tank. Impulse measures accumulated delivered force over time.

#### Controlled landing results

The five-seed study ran 125 launches across five conditions and five modes. G and grounded roll assistance were disabled. Here, tilt measures misalignment with the landing plane at first loaded tire contact. The mountain GIF measures tilt from horizontal throughout the descent.

| Mode | Mean tilt | All four tires within 250 ms | Mean peak combined tire load |
| --- | ---: | ---: | ---: |
| Passive | 23.66° | 15/25 | 3,911 N |
| Map | 0.44° | 25/25 | 6,825 N |
| Sensor PD | 0.68° | 25/25 | 6,762 N |
| Sensor predictive | 0.56° | 25/25 | 6,886 N |
| Sensor predictive with valve lag | 0.62° | 25/25 | 6,941 N |

The capped controllers improved alignment in this study. Peak combined tire loads increased, so these results do not demonstrate softer impacts.

[Trial data](resources/landing-trials.csv) · [Summary by condition](resources/landing-summary.csv)

#### What the sensor controller receives

- The instrument adapter samples the IMU each physics step. Gyro and accelerometer white-noise standard deviations are 0.001 rad/s and 0.045 m/s². Initial bias standard deviations are 0.0006 rad/s and 0.018 m/s², with random walks of 0.00005 and 0.001 in those units per square root second. The 12-state error covariance covers position, velocity, orientation and accelerometer bias. Gyro zero is estimated separately while stationary.
- Four ideal downward Doppler directions project the simulator's body velocity into line-of-sight measurements. These have 0.035 m/s independent noise, 50 Hz updates and 3.5% packet loss. This is a synthetic Doppler instrument with no beam-footprint or backscatter model. Suspension encoders have 0.8 mm noise at 50 Hz. Scanner measurements have 15 mm range noise, 3.5% additional point loss and 35 ms delivery latency. Returns are registered at acquisition.
- Geometry is used in sensor simulation, static build calibration, external force application and evaluation. Contact and soil support act as an ideal binary interlock. The landing estimator does not query the terrain model. The experiment disables independent stability assistance. General driving, suspension, HUD and simulation physics still use simulator state.
- The 2.5 s forecast propagates three translation and three rotation axes. Current thrust and estimated angular acceleration decay with a 65 ms time constant. This approximates short command persistence. The forecast uses damped suspension travel, a rotation-vector approximation and a point contact below each wheel center. It cannot predict arbitrary future commands. An uncertainty proxy combines velocity and attitude covariance with a 35 mm floor. Above 0.45 m, after a velocity outage over 160 ms, or with fewer than two crossing estimates, the landing controller targets level. These are experimental assumptions, not hardware specifications.

#### Control and evaluation

Sensor mode recomputes commands at 50 Hz. The finite-set predictive controller compares 18 feasible first commands with subsequent feedback braking over eight steps spanning 80 to 480 ms. It penalizes tilt, angular velocity and abrupt changes in thrust. The optimizer uses a reduced roll/pitch model and a first-order approximation of valve lag. The actual delayed valve simulation uses 12 ms transport delay, 10 ms minimum opening and an 18 ms response time constant. Contact cuts off flight thrust. Reset and switching modes clear the valves immediately. The original map controller retains its physics-step PD feedback.

The paired study uses Survey, five launch conditions and common launch perturbations across five default modes. Four conditions use the mine pad, ramp and transition under Martian or Earth gravity. Gale uses the home terrain under Martian gravity. A scripted impulse sets initial velocities. The benchmark measures chassis alignment to a fitted terrain plane at first loaded tire contact, the number of tires touching within 250 ms, timing spread when all four touch, peak sum of tire normal forces in that window, and impulse before impact. ETA error is predicted minus observed first contact. The late sample is the last complete estimate 200–300 ms before contact. Missing estimates remain blank. Summary intervals are descriptive 95% paired seed-block bootstrap intervals on the difference in mean tilt versus passive. Small seed counts and fixed scenes limit generalization.

### 🧪 Compare rover configurations

These two runs change only the tire kit. Replace the tire flags with a common tire kit and vary `--damper coilover` and `--damper sealed` to compare damping. Use `firm`, `sand`, or `climb` to select the course. Add `--view` to watch a trial.

```cmd
python run.py trial sand --preset survey --wheel-style trail --damper coilover --csv results\trail.csv
python run.py trial sand --preset survey --wheel-style dune --damper coilover --csv results\dune.csv
```

To test your own rover, use the bundled MJCF and JSON files as templates. The mapping identifies the chassis, driven wheel geometry, and actuators. Interactive driving accepts an MJCF file with a matching JSON or an explicit `--drive-config`. Mobility trials accept the JSON and use its `model` field to find the MJCF.

```cmd
python run.py map --rover rovers\reference.xml
python run.py trial climb --rover rovers\reference.json
```

## 📊 Outputs

| Path | Contents |
| --- | --- |
| `results/surveys/<scan>/` | PLY point cloud, estimated pose CSV, raw LiDAR NPZ, simulator reference CSV, pose-accuracy plot when available, and Geotech sensor CSV when recorded |
| `results/surveys/changes/<comparison>/` | PLY displacement heatmap, JSON alignment summary, and NPZ measurements |
| `results/*.csv` | Wheel trial time series with position, slip ratio, sinkage, normal load, and longitudinal force |

Copy the entire timestamped folder to transfer a scan or comparison together with its companion files. Generated results and the local virtual environment are ignored by Git.

## 📁 Project structure

```text
Gale_Mine_Rover_Simulator/
├── run.py                # Simulation launcher and controlled wheel trials
├── drive.py              # Interactive rover driving and scene integration
├── drive_hud.py          # Field map, preset selection, and live instrumentation
├── rover_design.py       # Interchangeable body, wheel, and damper kits
├── soil.py               # Wheel–soil forces
├── leveling.py           # Parked wheel hold and active suspension trim
├── stability.py          # Reaction-wheel assistance
├── cold_gas.py           # Optional airborne stabilization
├── landing_perception.py # Sensor map and per-wheel touchdown forecast
├── flight_research.py    # Sensor fusion, valve dynamics and thrust allocation
├── landing_experiment.py # Controlled landing trials
├── mountain_demo.py      # Paired mountain descents
├── Start Gale Rover.bat  # Windows perception-mode launcher
├── geotech.py            # Inspection payload, mast, camera, and winch
├── survey_scan.py        # LiDAR sweeps and survey export
├── mapping.py            # Scan registration and loop closure
├── return_home.py        # Recorded-route return controller
├── view_survey.py        # PLY viewer and plan view
├── compare_surveys.py    # Repeat-survey surface comparison
├── survey_accuracy.py    # Trajectory error plots
├── rovers/               # MJCF rover models and JSON wheel mappings
├── scenes/               # Terrain, tunnel network, and mobility course assets
├── resources/            # Simulator captures, field map, and LiDAR media
├── requirements.txt     # Python dependencies
└── README.md
```

## 🔬 Scope and terrain credits

The simulator is designed for education and comparative experiments. Its soil parameters and synthetic instrument readings are prototype settings. Pose reports measure error against a simulated trajectory. Repetitive geometry and limited overlap can introduce map drift or apparent surface changes.

Gale Crater elevation and imagery are credited to **NASA/JPL-Caltech/University of Arizona (HiRISE)**. Source product identifiers, coordinates, and processing details are recorded in the project. [Terrain metadata](scenes/gale-region-source.json) · [HiRISE source catalog](https://www.uahirise.org/dtm/dtm.php?ID=ESP_040770_1755) · [Processed terrain dataset](https://huggingface.co/datasets/codepawl/mars-hirise-terrain)

### 🧭 Current return-to-start limitation

Pressing **Y** retraces the recorded outbound route back to the survey start, even if the LiDAR map contains a shorter connection. Planning the shortest traversable path through the map remains to be implemented.
