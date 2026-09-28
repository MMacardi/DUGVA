# UAV AI Monitoring MVP

A ground-station prototype for the bachelor thesis **“Design and
Implementation of an AI-Based UAV Visual Monitoring and Target Geolocation
System.”** It implements the recorded-video MVP described in
`PROJECT_CONTEXT_BOTSORT.md`:

```text
recorded video -> YOLO -> BoT-SORT -> telemetry sync
               -> flat-ground geolocation -> JSON/API/dashboard
```

Detection, tracking, synchronization, geolocation, storage, and visualization
all run on the laptop. In addition to recorded files, the application can now
consume a PX4 SITL vehicle and Gazebo camera as live simulated inputs.

## What is implemented

- Ultralytics YOLO with persistent **BoT-SORT** tracking IDs, camera-motion
  compensation, and appearance ReID;
- CSV telemetry validation and nearest-timestamp matching;
- nadir-camera ray projection with roll, pitch, and yaw;
- flat-ground intersection and WGS84 latitude/longitude output;
- per-frame JSONL and optional annotated MP4 output;
- `GET /health`, `GET /uav`, and `GET /targets`;
- live WebSocket updates at `/ws` and MJPEG at `/video-feed`;
- a dependency-free browser dashboard at `/`;
- live Gazebo Transport camera input with latest-frame buffering;
- live PX4 position and attitude input through MAVSDK/MAVLink;
- unit and integration tests that do not require model weights.

## Setup

Python 3.11 or newer is recommended. Select a PyTorch build compatible with
your NVIDIA CUDA version if GPU acceleration is required.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Linux/macOS activation is `source .venv/bin/activate`.

Put a UAV clip at `data/video/sample.mp4`, or use another path. The repository
does not include footage or model weights. On the first real run, Ultralytics
will download `yolo11n.pt` if it is not already cached, so that run requires an
internet connection.

## Batch run

```powershell
python -m uav_monitoring run `
  --video data/video/sample.mp4 `
  --telemetry data/telemetry/simulated.csv
```

This writes `runs/targets.jsonl` and `runs/annotated.mp4` and prints each target
observation. Press `q` when using `--show`. Useful options include:

```text
--model yolo11n.pt       model weights/name
--tracker botsort_reid.yaml  packaged BoT-SORT + ReID configuration
--device 0               first CUDA GPU (use cpu for CPU)
--classes 0,2,5,7        only person/car/bus/truck COCO IDs
--confidence 0.25        detector confidence threshold
--hfov 78 --vfov 64      camera field of view in degrees
--max-sync-gap 0.2       fail when telemetry is too far from a frame
--frame-stride 2         process every second frame
```

Run `python -m uav_monitoring run --help` for all options.

The packaged `botsort_reid.yaml` uses native detector features when possible.
For a faster motion/IoU-only baseline, pass `--tracker botsort.yaml`; for a
ByteTrack comparison, pass `--tracker bytetrack.yaml`.

## Dashboard/API run

```powershell
python -m uav_monitoring serve `
  --video data/video/sample.mp4 `
  --telemetry data/telemetry/simulated.csv `
  --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Recorded footage is paced at its source frame
rate so the browser can display it in real time. Use `--no-realtime` to process
as quickly as possible. Interactive API documentation is at `/docs`.

## PX4 + Gazebo simulated input

For a town with cars, pedestrians, buildings, and QGroundControl flight
instructions, see [the tracking scene guide (Russian)](docs/TRACKING_SCENE_RU.md).
Prepare it inside WSL with `python3 scripts/prepare_tracking_scene.py`.
To use manually extracted models without network access, add
`--models-dir "/mnt/c/Users/dias/Desktop/Models"` (Prius Hybrid, Evata,
and Walking actor folders).

The `serve-sim` command receives a Gazebo down-camera directly through Gazebo
Transport and receives PX4 SITL telemetry through MAVSDK:

```bash
python -m uav_monitoring serve-sim \
  --camera-topic auto \
  --mavsdk-address udpin://0.0.0.0:14540
```

Installation and launch require PX4/Gazebo packages inside WSL2. Follow the
complete, pinned walkthrough in
[`docs/PX4_GAZEBO_SETUP.md`](docs/PX4_GAZEBO_SETUP.md). The application uses
camera and telemetry receive times for live synchronization and treats PX4
relative altitude as AGL for the flat-ground projection.

## Input telemetry

CSV columns are required exactly as shown:

```csv
timestamp,latitude,longitude,altitude,roll,pitch,yaw
0.0,30.274100,120.155100,40,0,0,0
```

- `timestamp` is seconds relative to the start of the video;
- `altitude` is height above the local ground plane (AGL), in metres;
- attitude angles are degrees;
- yaw is clockwise from north;
- the fixed camera points straight down, with image top aligned to the UAV's
  forward direction.

World coordinates use North-East-Down (NED) and the UAV body uses
Forward-Right-Down (FRD). At zero yaw, a pixel to the image right projects east
and a pixel below image centre projects south.

Each JSONL line has the synchronized UAV sample and all current observations:

```json
{
  "frame_id": 42,
  "timestamp": 1.4,
  "uav": {"latitude": 30.2741, "longitude": 120.1551, "altitude": 40.0},
  "targets": [{
    "tracking_id": 12,
    "class": "car",
    "confidence": 0.91,
    "latitude": 30.27414,
    "longitude": 120.15526,
    "north_m": 4.4,
    "east_m": 15.4
  }]
}
```

## Tests

```powershell
python -m pytest
```

The tests use a fake tracker and synthetic video, so they do not download YOLO
weights or require a GPU.

## MVP limitations

- recorded video or a live Gazebo camera (not yet RTSP/RTP hardware video);
- logged CSV telemetry or live PX4 MAVLink through MAVSDK;
- pinhole FOV camera model with no lens-distortion calibration;
- flat terrain and altitude interpreted as AGL;
- in-memory state plus JSONL rather than PostgreSQL/PostGIS;
- one UAV and one local dashboard.

These boundaries are deliberate. Camera calibration, real hardware transport,
terrain, evaluation scripts, and a database can be added as later thesis
phases without changing the core interfaces.
