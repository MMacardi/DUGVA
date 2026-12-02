# Dataset generation results — 2026-10-18

## Delivered recordings

The final dataset is `datasets/uav_final_20261018`. Its suite manifest is
`complete` and aggregate `validation_report.json` reports all six scenarios valid.
Use this directory, not the earlier diagnostic or rejected captures.

Each `01/attempt_001` through `06/attempt_001` contains a 30-second MP4,
300 PNG frames at 640×360 / 10 Hz, original PX4 telemetry, aligned telemetry,
measured Gazebo ground truth, camera calibration, scenario configuration,
environment and asset/license manifests, logs and a three-frame preview.
There are 1,800 frames in total. The first-to-last frame timestamp interval is
29.9 seconds, representing 300 nominal 0.1-second frame periods. Takeoff is excluded.
Validation found zero nominal missing frames and 100% telemetry and truth coverage.
Beginning, middle and end previews were visually accepted for every recording.

| ID | Recorded scenario |
| --- | --- |
| 01 | Stationary car, hover at 30 m |
| 02 | Stationary car, straight UAV pass at 40 m |
| 03 | Stationary car, UAV arc and oblique camera |
| 04 | Car moving straight at 3 m/s, hover at 65 m |
| 05 | Turning, variable-speed car with following UAV |
| 06 | Two opposing cars with brief partial visual overlap |

Scenario 02 uses 1 m/s instead of the proposed 5 m/s to retain the target for
the full observation. Scenario 06 uses 0.65 m/s and a 25-degree camera tilt.
Only the low profile was captured; higher profiles have geometric preflight
coverage tests but no completed rendering/performance benchmark.

## Accuracy and detector outcome

Scenarios 01 and 04 were evaluated using the same original frames and timestamps.
The reference is the car's ground-centre point on z=0. Oracle pixels are projected
from measured simulator truth and do not represent successful visual detection.

| Mode / scenario | RMSE (m) | Median (m) | P90 (m) | Valid coverage |
| --- | ---: | ---: | ---: | ---: |
| Oracle pixel + oracle pose, 01 | < 1e-12 | < 1e-12 | < 1e-12 | 100% |
| Oracle pixel + oracle pose, 04 | < 1e-12 | < 1e-12 | < 1e-12 | 100% |
| Oracle pixel + PX4 pose, 01 | 0.02558 | 0.02358 | 0.03544 | 100% |
| Oracle pixel + PX4 pose, 04 | 3.35941 | 2.87458 | 5.19920 | 100% |
| YOLO/BoT-SORT + PX4, 01 | unavailable | unavailable | unavailable | 0% |
| YOLO/BoT-SORT + PX4, 04 | unavailable | unavailable | unavailable | 0% |

The existing nadir geolocator reproduced the oracle-pixel/PX4 results.
YOLO/BoT-SORT ran on CPU and returned no vehicle detections across either
300-frame clip; each has a 30-second detection gap. This is a material synthetic
appearance/domain-gap limitation. End-to-end detector geolocation accuracy and
tracking quality have not been demonstrated. More realistic licensed vehicle
assets or separately trained aerial detection weights are possible next experiments;
their benefit has not been measured. Bbox centre would also require a validated
ground-anchor convention before like-for-like target-point accuracy claims.

## Offline telemetry shifts

All six requested shifts were evaluated without re-rendering or modifying source
frames. Positive shifts add time to the telemetry source timestamps. Shifted CSVs
and individual evaluation JSON files accompany each evaluated recording.

| Shift (ms) | Scenario 01 RMSE (m) | Scenario 04 RMSE (m) |
| ---: | ---: | ---: |
| -200 | 0.04390 | 3.36338 |
| -100 | 0.02995 | 3.36078 |
| -50 | 0.02590 | 3.36005 |
| 0 | 0.02558 | 3.35941 |
| +50 | 0.02911 | 3.35931 |
| +100 | 0.03529 | 3.35928 |
| +200 | 0.05097 | 3.36022 |

All shifted estimates retained 300/300 valid samples and no coverage gaps because
raw telemetry extends beyond the captured interval. These are telemetry pose
perturbations with image/target truth time fixed. The hovering camera in scenario
04 makes this a limited test of motion-related synchronization sensitivity;
these results do not establish an optimal clock correction.

## Same-seed repeat

`datasets/uav_repeat_20261018/01/attempt_001` repeats scenario 01 with seed 42.
Both recordings have 300 frames. All generated asset hashes and calibration files
match. At matched times relative to each first captured frame, the target poses
match exactly. Measured UAV position differs by 0.05668 m on average and at most
0.08945 m; maximum attitude difference is 1.50646 degrees. Camera position differs
by at most 0.08907 m. Thus procedural inputs are reproducible, while PX4 initialization,
physics and sensor scheduling do not produce bitwise-identical flight or images.
The repeat preview was also visually accepted.

The machine-readable experiment results are in
`datasets/uav_final_20261018/experiment_summary.json`. Recompute with:

```bash
.venv-wsl/bin/python scripts/analyze_dataset_series.py \
  --dataset datasets/uav_final_20261018 --repeat datasets/uav_repeat_20261018
```

## Environment, checks and limitations

The tested environment and exact generation commands are in
[DATASET_GENERATOR.md](DATASET_GENERATOR.md). Gazebo Harmonic 8.15.0 / PX4 v1.17.0
ran under Ubuntu 24.04 WSL2 with Ogre 1 and verified NVIDIA D3D12 rendering.
An embedded COLLADA diffuse material fixed the disappearing/off-centre car
rendering seen in earlier attempts. The model is stylized, uses kinematic motion
and has nonrotating wheels. Oblique views include UAV structure at upper corners.
These limitations reduce realism and must accompany research uses of the dataset.

Source-clock compatibility was verified against installed PX4 code, and source
timestamps are retained. Exposure alignment and estimator latency uncertainty
remain unmeasured; compatible timestamps alone do not prove physical synchronization.
MP4 is a constant-rate preview; `frame_index.csv` is authoritative for analysis.
Raw datasets are ignored by Git. Earlier attempts were retained for diagnostics.

Final verification: `python -m unittest discover -s tests -q` passed all **33 tests**;
`git diff --check` passed. Pytest is not installed in the WSL environment; the project
tests use unittest. Tests include coordinate transforms, edge/rotated-camera
round trips, interpolation bounds/reset rejection, mesh integrity and scene visibility.
Synthetic measurements do not establish real-world UAV accuracy.
