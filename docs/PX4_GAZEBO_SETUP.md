# PX4 + Gazebo simulated input (WSL2)

This guide connects a PX4 SITL vehicle to the monitoring application with:

```text
Gazebo down camera -- Gazebo Transport --> OpenCV / YOLO / BoT-SORT
PX4 SITL telemetry -- MAVLink / MAVSDK --> position + attitude
```

ROS 2 is not required for this input path. The commands below are tailored to
Windows 11, WSL2, Ubuntu 24.04, and PX4 v1.17.0 with Gazebo Harmonic.

## 1. Prepare WSL2

Run this from PowerShell to confirm that Ubuntu 24.04 is using WSL2:

```powershell
wsl --list --verbose
wsl --update
wsl -d Ubuntu-24.04
```

Keep the large PX4 source tree in the Linux filesystem (`~/PX4-Autopilot`),
not under `/mnt/c` or `/mnt/k`. Builds are much faster there.

## 2. Install PX4 v1.17.0 and Gazebo Harmonic

Run these commands inside Ubuntu:

```bash
sudo apt update
sudo apt install -y git python3-venv python3-pip

cd ~
git clone --branch v1.17.0 --recurse-submodules \
  https://github.com/PX4/PX4-Autopilot.git
bash ~/PX4-Autopilot/Tools/setup/ubuntu.sh --no-nuttx
```

The PX4 setup script installs the supported build toolchain and Gazebo
Harmonic. `--no-nuttx` skips the unnecessary Pixhawk hardware compiler; omit
that option if you also plan to build firmware for real flight controllers.
When it finishes, close Ubuntu and restart WSL from PowerShell:

```powershell
wsl --shutdown
```

Open Ubuntu again and verify the installation:

```bash
cd ~/PX4-Autopilot
git describe --tags --always
gz sim --versions
```

The first command should report `v1.17.0` (possibly with extra Git metadata).

## 3. Install the Python camera binding and this application

Gazebo Harmonic exposes its native transport as an Ubuntu Python package:

```bash
sudo apt update
sudo apt install -y python3-gz-transport13

python3 -c "from gz.transport13 import Node; from gz.msgs10.image_pb2 import Image; print('Gazebo Python OK')"
```

Move to this repository. The quotes are important because the Windows path
contains spaces:

```bash
cd "/mnt/k/Desktop/University/Thesis Project/MainRepo"
python3 -m venv --system-site-packages .venv-wsl
source .venv-wsl/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[simulation]"
```

`--system-site-packages` makes the apt-installed `gz.transport13` module
visible inside the virtual environment. MAVSDK is installed by the
`simulation` extra.

Confirm both input libraries:

```bash
python -c "from gz.transport13 import Node; from mavsdk import System; print('inputs OK')"
python -m uav_monitoring serve-sim --help
```

## 4. Start PX4 with a simulated down-facing camera

In Ubuntu terminal 1:

```bash
cd ~/PX4-Autopilot
PX4_GZ_WORLD=aruco make px4_sitl gz_x500_mono_cam_down
```

Wait for the PX4 shell to say that the simulator is ready. The model camera is
1280x960 at 30 Hz with an approximately 99.7 degree horizontal field of view.
The monitoring defaults match that camera.

If the Gazebo GUI or Ogre 2 renderer fails under WSLg, retry with the older
renderer:

```bash
cd ~/PX4-Autopilot
PX4_GZ_SIM_RENDER_ENGINE=ogre PX4_GZ_WORLD=aruco \
  make px4_sitl gz_x500_mono_cam_down
```

After confirming that rendering works, a headless run is also possible:

```bash
cd ~/PX4-Autopilot
HEADLESS=1 PX4_GZ_WORLD=aruco make px4_sitl gz_x500_mono_cam_down
```

## 5. Check the camera and telemetry inputs

In Ubuntu terminal 2, list Gazebo image topics:

```bash
gz topic -l | grep -E '/image$|camera'
```

A typical topic looks like this (the world and numeric model suffix can vary):

```text
/world/aruco/model/x500_mono_cam_down_0/link/camera_link/sensor/camera/image
```

The application discovers it automatically. If several image cameras are
running, copy the exact image topic and pass it with `--camera-topic`.

PX4 SITL normally publishes its offboard MAVLink stream on UDP port 14540.
Only one MAVSDK application should bind that port at a time. QGroundControl can
remain open because it normally uses the separate ground-station port 14550.

## 6. Run the live monitoring dashboard

Keep the simulator running. In Ubuntu terminal 2:

```bash
cd "/mnt/k/Desktop/University/Thesis Project/MainRepo"
source .venv-wsl/bin/activate

python -m uav_monitoring serve-sim \
  --camera-topic auto \
  --mavsdk-address udpin://0.0.0.0:14540 \
  --classes 0,2,5,7 \
  --host 127.0.0.1 \
  --port 8000
```

Open <http://127.0.0.1:8000> in Windows. The first run can take longer while
Ultralytics downloads the default `yolo11n.pt` weights.

Live target records are written to `runs/simulation-targets.jsonl`. To save
annotated video as well, add:

```bash
--output-video runs/simulation-annotated.mp4
```

Press `Ctrl+C` to stop the dashboard. The API endpoints remain `/health`,
`/uav`, `/targets`, `/ws`, and `/video-feed`.

## 7. Fly the simulated vehicle

For a ready-to-generate scene containing six cars, two people, roads, and
buildings, follow [Tracking scene + QGroundControl](TRACKING_SCENE_RU.md).
It uses a separate `uav_tracking_city` world and preserves existing worlds.

Target geolocation needs a positive AGL altitude. The simplest method is to
connect QGroundControl to SITL, arm, take off, and move over the scene. From
the PX4 shell you can also use the built-in commands:

```text
commander takeoff
```

The `aruco` world is useful for proving that camera frames, telemetry, and
geolocation are synchronized. It does not contain COCO people or road vehicles,
so zero YOLO detections is normal. Add Gazebo actors or vehicle models later to
evaluate detection and BoT-SORT IDs.

## Troubleshooting

### `No module named gz.transport13`

Make sure the apt package is installed and the virtual environment was created
with `--system-site-packages`:

```bash
sudo apt install -y python3-gz-transport13
deactivate 2>/dev/null || true
python3 -m venv --system-site-packages .venv-wsl
source .venv-wsl/bin/activate
python -m pip install -e ".[simulation]"
```

If `.venv-wsl` already exists without system packages enabled, rename or remove
that environment before recreating it.

### Camera auto-discovery fails

Check that Gazebo is running and unpaused:

```bash
gz topic -l | grep image
```

Then pass the exact value:

```bash
python -m uav_monitoring serve-sim \
  --camera-topic /world/aruco/model/x500_mono_cam_down_0/link/camera_link/sensor/camera/image
```

### MAVSDK does not connect

Stop any other MAVSDK process using UDP 14540, start PX4 before this
application, and check the PX4 console for MAVLink startup messages. Inspect
the listener from Ubuntu with:

```bash
ss -lunp | grep 14540
```

### Frames arrive but geolocation fails

The estimator may still be initializing or the vehicle may be on the ground.
Wait for PX4 readiness and take off. This MVP treats MAVSDK
`relative_altitude_m` as height above a flat local ground plane; it is not a
terrain model.

### Performance is poor

Start with `yolo11n.pt`, restrict classes, and use an NVIDIA-enabled WSL
PyTorch build if available. The camera receiver keeps only the newest image,
so slow inference reduces analyzed frame rate without accumulating delay.

## Version notes and references

- PX4 v1.17 Ubuntu setup: <https://docs.px4.io/v1.17/en/dev_setup/dev_env_linux_ubuntu>
- PX4 Gazebo vehicle models: <https://docs.px4.io/v1.17/en/sim_gazebo_gz/vehicles>
- PX4 Gazebo simulation: <https://docs.px4.io/v1.17/en/sim_gazebo_gz/>
- Gazebo Transport Python API: <https://gazebosim.org/api/transport/13/python.html>
- MAVSDK-Python telemetry example: <https://github.com/mavlink/MAVSDK-Python/blob/main/examples/telemetry.py>

The guide pins PX4 instead of tracking `main`, because PX4, Gazebo, message,
and transport package versions must remain compatible.
