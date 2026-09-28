# PROJECT_CONTEXT.md

## Project
**Title:** Design and Implementation of an AI-Based UAV Visual Monitoring and Target Geolocation System

**Degree scope:** Bachelor thesis

## Final Core Architecture

The project uses **ground-based processing**.

The UAV is responsible only for:
- video capture;
- GNSS/IMU telemetry collection;
- transmitting video and telemetry to the ground station.

All AI, tracking, synchronization, geolocation, storage, and visualization are performed on the **ground station / laptop**.

```text
                    UAV
             Camera + PX4 + GNSS
                   │
        ┌──────────┴──────────┐
        │                     │
      Video                MAVLink
        │                 Telemetry
        └──────────┬──────────┘
                   ↓
              Ground Laptop
                   │
                 YOLO
                   ↓
               BoT-SORT
                   ↓
          Telemetry Sync
                   ↓
       Flat-Ground Geolocation
                   ↓
                FastAPI
                   ↓
              WebSocket
                   ↓
        React + Leaflet/MapLibre
```

## Core Objective

Develop an end-to-end UAV monitoring system that can:

1. Receive aerial video from a UAV or recorded dataset.
2. Receive UAV GNSS and attitude telemetry.
3. Detect objects on the ground station.
4. Track objects across frames.
5. Synchronize video frames with UAV telemetry.
6. Estimate target geographic coordinates.
7. Display UAV and detected target positions on a map/dashboard.
8. Evaluate detection, tracking, geolocation, and runtime performance.

---

## Current Technical Decisions

### Processing Location
**Selected:** Ground station / laptop.

**Reasoning:**
- lower hardware cost;
- no onboard Jetson required;
- lower UAV weight and power consumption;
- easier debugging;
- easier GPU access;
- lower integration risk;
- appropriate for a bachelor thesis.

**Future upgrade:** onboard edge AI using NVIDIA Jetson.

---

## Video Processing

### Development Mode
**Selected for MVP:** recorded UAV video.

Advantages:
- fastest implementation;
- deterministic and repeatable;
- no radio/video-link problems;
- easy debugging.

### Final Prototype
**Target:** live video stream from UAV to ground station.

Possible transports:
- RTSP;
- RTP/UDP;
- Wi-Fi;
- digital video link.

**Final transport is not yet selected.**

---

## Object Detection

### MVP
**Selected:** Ultralytics YOLO, lightweight model.

Recommended starting point:
- YOLO11n or equivalent lightweight YOLO.

Reasoning:
- easy setup;
- fast inference;
- pretrained weights;
- strong tooling;
- simple integration with tracking.

### Later Evaluation
Compare lightweight and larger models by:
- mAP;
- precision;
- recall;
- FPS;
- latency;
- GPU memory.

The thesis does not require a novel detection model.

---

## Object Tracking

### MVP and Main Version
**Selected:** BoT-SORT.

Reasoning:
- better suited to moving-camera scenarios;
- combines motion and appearance information;
- more robust when objects are temporarily occluded;
- better fit for UAV footage where the camera itself is moving;
- stronger portfolio value than a minimal tracker.

### Backup / Comparison
ByteTrack may be used as:
- a simpler baseline;
- fallback if BoT-SORT integration causes problems;
- an experimental comparison in the thesis.

Possible experiment:
- BoT-SORT vs ByteTrack using ID switches, IDF1/HOTA, and runtime.

---

## Telemetry

The UAV should provide:

```text
timestamp
latitude
longitude
altitude
roll
pitch
yaw
```

Optional:
- velocity;
- battery;
- flight mode.

### Real UAV Transport
Preferred:
- MAVLink;
- MAVSDK;
- PX4 flight controller.

### MVP
Use:
- simulated telemetry;
- manually generated telemetry;
- telemetry log synchronized with recorded video.

---

## Video / Telemetry Synchronization

For each processed frame, associate the closest or interpolated UAV telemetry sample.

### MVP Method
**Selected:** nearest timestamp matching.

### Later Improvement
- interpolation between telemetry samples;
- more precise synchronization.

Synchronization error itself can become an experimental variable in the thesis.

---

## Target Geolocation

### Core Method
**Selected:** flat-ground geolocation.

Inputs:
- object image position `(u, v)`;
- camera intrinsic matrix;
- camera mounting orientation;
- UAV latitude / longitude;
- altitude;
- roll / pitch / yaw.

Pipeline:

```text
Detected Pixel
      +
Camera Calibration
      +
UAV Position
      +
UAV Orientation
      ↓
Camera Ray
      ↓
World Coordinate Transform
      ↓
Ground-Plane Intersection
      ↓
Local Target Offset
      ↓
Target Latitude / Longitude
```

### MVP Simplification
For the first prototype:
- fixed downward-facing camera;
- known camera field of view;
- flat ground;
- zero or fixed roll/pitch/yaw;
- known UAV altitude;
- simulated UAV coordinates.

This validates the geolocation pipeline before adding real telemetry.

### Upgrade Paths
- real roll/pitch/yaw;
- full camera calibration matrix;
- Kalman filtering;
- DEM / terrain-aware geolocation;
- RTK GNSS.

---

## GNSS Strategy

**Selected:** standard civilian GNSS.

RTK is **not required**.

Workflow:

```text
GNSS Satellites
      ↓
GNSS Receiver
      ↓
PX4 / Flight Controller
      ↓
MAVLink Telemetry
      ↓
Ground Station
```

Optional later experiment:
- standard GNSS vs RTK;
- GNSS error contribution to final target geolocation error.

---

## Backend

### MVP
**Selected:** FastAPI.

Responsibilities:
- expose detections;
- expose target positions;
- expose current UAV state;
- serve data to frontend.

---

## Realtime Communication

### MVP
**Selected:** WebSocket.

Advantages:
- simple browser integration;
- good for live dashboard updates;
- less infrastructure than MQTT;
- sufficient for a single-UAV prototype.

### Upgrade Path
MQTT if the system later expands to:
- multiple UAVs;
- multiple distributed services;
- IoT-style publish/subscribe architecture.

---

## Database

### MVP
Database is **optional**.

Initial MVP may store detections:
- in memory;
- in JSON.

### Final Version
Preferred:
- PostgreSQL;
- PostGIS.

Example target record:

```text
id
tracking_id
class
confidence
latitude
longitude
timestamp
frame_id
source_uav
```

---

## Dashboard

### MVP
Minimal UI:
- processed video;
- detection boxes;
- BoT-SORT tracking IDs;
- current UAV coordinates;
- detected target list;
- target coordinates.

### Final Version
Add:
- live map;
- UAV marker;
- target markers;
- flight status;
- target history.

Preferred:
- React;
- Leaflet or MapLibre.

---

## ROS 2 Decision

### MVP
**Do not use ROS 2.**

Reason:
- unnecessary complexity;
- more setup and debugging time;
- not required for the current single-UAV architecture.

### Future Upgrade
ROS 2 may later modularize:

```text
/camera
/telemetry
/detections
/tracks
/targets
```

Useful if the project later evolves toward robotics/autonomous systems.

---

## Current Software Stack

### AI / Vision
- Python
- PyTorch
- Ultralytics YOLO
- OpenCV
- NumPy
- SciPy
- BoT-SORT

### UAV / Telemetry
- PX4
- MAVLink
- MAVSDK
- QGroundControl
- Gazebo (later)

### Backend
- FastAPI
- WebSocket

### Frontend
- React
- Leaflet or MapLibre

### Data
- JSON / in-memory for MVP
- PostgreSQL + PostGIS later

### Deployment
- Docker / Docker Compose later

---

# MVP — TODAY / TOMORROW

## MVP Goal

Demonstrate:

```text
Recorded UAV Video
        ↓
YOLO Detection
        ↓
BoT-SORT Tracking
        ↓
Simulated UAV Telemetry
        ↓
Simple Flat-Ground Geolocation
        ↓
Target Coordinates
        ↓
Minimal UI / Console Output
```

The MVP does **not** need:
- physical drone;
- PX4 hardware;
- live video;
- real GNSS;
- ROS 2;
- PostgreSQL;
- RTK;
- advanced frontend;
- terrain model.

---

## MVP Step 1 — Project Setup

Suggested structure:

```text
uav-ai-monitoring/
├── data/
│   ├── video/
│   └── telemetry/
├── vision/
├── tracking/
├── geolocation/
├── backend/
├── frontend/
├── tests/
└── README.md
```

Environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install ultralytics opencv-python numpy scipy fastapi uvicorn
```

---

## MVP Step 2 — Detection

Input:
- one short UAV video.

Output:
- bounding boxes;
- classes;
- confidence values.

Acceptance criterion:

> YOLO successfully detects at least one useful object class in UAV footage.

---

## MVP Step 3 — Tracking

Add **BoT-SORT**.

Output example:

```text
car #1
car #2
person #3
```

Acceptance criterion:

> The same visible object keeps approximately the same tracking ID across consecutive frames.

---

## MVP Step 4 — Simulated Telemetry

Create:

```csv
timestamp,latitude,longitude,altitude,roll,pitch,yaw
0.0,30.274100,120.155100,40,0,0,0
0.1,30.274101,120.155101,40,0,0,0
0.2,30.274102,120.155102,40,0,0,0
```

Initial assumptions:
- constant altitude;
- fixed camera;
- near-constant UAV position;
- zero attitude.

---

## MVP Step 5 — Basic Geolocation

For each detected object:

1. take bounding-box center;
2. convert image offset from center into ground offset;
3. use known altitude and camera FOV;
4. convert meter offset into approximate latitude/longitude offset.

Initial assumptions:

```text
camera points straight down
flat ground
roll = 0
pitch = 0
known altitude
known horizontal/vertical FOV
```

Acceptance criterion:

> A detected target receives a plausible latitude/longitude coordinate relative to the simulated UAV position.

---

## MVP Step 6 — Integrated Output

For each tracked target:

```json
{
  "tracking_id": 12,
  "class": "car",
  "confidence": 0.91,
  "latitude": 30.27414,
  "longitude": 120.15526
}
```

Output via:
- console;
- FastAPI endpoint;
- minimal browser page.

---

## MVP Step 7 — Minimal Backend

FastAPI:

```text
GET /health
GET /uav
GET /targets
```

Optional:

```text
WS /ws
```

---

# MVP Success Definition

The first MVP is successful if:

- [ ] a UAV video loads;
- [ ] YOLO detects objects;
- [ ] BoT-SORT assigns IDs;
- [ ] simulated telemetry loads;
- [ ] frame timestamps are matched to telemetry;
- [ ] every tracked object gets an approximate geographic coordinate;
- [ ] results are visible in console/API/minimal UI.

---

# Development After MVP

## Phase 2
- proper camera calibration;
- real roll/pitch/yaw;
- better telemetry interpolation;
- map visualization;
- FastAPI + WebSocket integration;
- evaluation scripts.

## Phase 3
- PX4 SITL;
- Gazebo;
- MAVLink telemetry;
- simulated live UAV flight.

## Phase 4
- physical UAV;
- real video transmission;
- real GNSS telemetry;
- final experiments.

---

# Evaluation Plan

## Detection
- precision;
- recall;
- mAP.

## Tracking
- ID switches;
- IDF1;
- HOTA;
- runtime comparison if ByteTrack baseline is added.

## Geolocation
Primary metric:
- mean target geolocation error in meters.

Experiments:
- error vs altitude;
- error vs camera angle;
- error vs object image position;
- effect of GNSS error;
- effect of synchronization delay;
- effect of attitude error.

## Runtime
- FPS;
- inference latency;
- end-to-end latency;
- CPU/GPU usage;
- memory usage.

---

# Thesis Contribution

The contribution is the engineering design, implementation, integration, and evaluation of a UAV visual monitoring and target-geolocation system using established technologies.

It does **not** require:
- a new neural network;
- a novel tracking algorithm;
- state-of-the-art benchmark performance;
- onboard AI;
- RTK;
- autonomous flight.

---

# Current Decisions

- [x] Ground-based processing.
- [x] Recorded video for MVP.
- [x] Live video later.
- [x] Lightweight YOLO for MVP.
- [x] **BoT-SORT for tracking.**
- [x] Flat-ground geolocation.
- [x] Standard civilian GNSS.
- [x] FastAPI.
- [x] WebSocket.
- [x] No ROS 2 for MVP.
- [x] No onboard Jetson.
- [x] No database required for first MVP.
- [ ] Final YOLO model after benchmarking.
- [ ] Final live-video transport.
- [ ] Exact UAV hardware.
- [ ] Leaflet vs MapLibre.
- [ ] Whether ByteTrack will be included as a baseline comparison.
- [ ] Whether ROS 2 will be added later.
- [ ] Whether RTK will be evaluated.

---

# Immediate TODOs

## Today
- [ ] Create Git repository.
- [ ] Create Python environment.
- [ ] Add one UAV test video.
- [ ] Run YOLO inference.
- [ ] Add BoT-SORT.
- [ ] Save tracked detections with timestamps.

## Tomorrow
- [ ] Create simulated telemetry CSV.
- [ ] Implement nearest-timestamp matching.
- [ ] Implement simplified flat-ground geolocation.
- [ ] Attach approximate coordinates to tracked objects.
- [ ] Expose results through FastAPI or a minimal UI.
- [ ] Verify the complete MVP pipeline end-to-end.

## Future Work

Possible extensions:
- onboard edge AI using NVIDIA Jetson;
- RTK GNSS;
- terrain-aware geolocation;
- autonomous search routes;
- obstacle avoidance;
- multi-UAV support;
- visual-language models;
- autonomous target following.
