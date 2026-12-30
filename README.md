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
| **G**, **R**, **Esc** | Toggle stability assistance, reset, or exit |
| **T**, **O**, **B**, **H**, **U** | Geotech mast, inspection camera, lights, winch hook, and cable reel |
| **J** | Toggle the roof panel in the standalone Geotech scene |

To compare two roof surveys, record a baseline, reset to the same start, toggle the panel with **J**, then repeat the drive with similar scan coverage. Use the viewer or compare the two PLY files directly.

```cmd
python view_survey.py
python compare_surveys.py "path\to\baseline.ply" "path\to\repeat.ply"
```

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
