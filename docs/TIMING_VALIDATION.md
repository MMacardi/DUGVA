# Gazebo/PX4 timing validation

The simulator capture path now pairs each image with position and attitude at
the image's simulation time. It does not require two independent transports to
deliver messages simultaneously. Geolocation uses the paired capture-time pose,
even if rendering, transport or detector inference finishes later.

## Final verification, 26 October 2026

The final 30 s two-car run passed all capture and timing checks on 300/300
frames. Observed odometry rate was 125 Hz. Nearest original pose sample distance
was at most **4 ms**; the largest interpolation bracket was **8 ms**. The image
header and actual rendered scene timestamp matched for every frame.

| Measured delay | Median | p95 | Maximum |
|---|---:|---:|---:|
| Image callback to paired-pose availability | 1.55 ms | 4.83 ms | 7.67 ms |
| Render start to image callback | 10.74 ms | 12.95 ms | 46.34 ms |
| Additional render-buffer probe | 2.15 ms | 2.84 ms | 5.54 ms |

ULog recorded 3,738 odometry samples during the capture window without log
dropouts. All had equal sample and publication simulation timestamps, at 4 ms
clock resolution. Other accepted runs measured up to one tick of output age.
The final run's delayed EKF fusion horizon was 152 ms. This is not output-pose
delay and is not applied as a time offset.

Evidence: [final timing report](../datasets/timing_125hz_20261026/06/attempt_001/timing_report.json),
[full validation](../datasets/timing_125hz_20261026/06/attempt_001/validation_report.json),
[frame/pose pairs](../datasets/timing_125hz_20261026/06/attempt_001/synchronized_frames.jsonl).
All **53 automated tests** pass. An intermediate 100 Hz request produced an
8 ms nearest-sample distance in a repeat run; requesting every physics tick
removed those skipped output samples in the final verification. Scheduling can
vary between runs, so the acceptance limits remain explicit rather than promising
the same maximum on every machine.

The existing YOLO11n–VisDrone checkpoint was also run on all 300 frames of this
final capture, then passed through the calibrated oblique-camera geolocation
evaluator. The result was **1.887 m RMSE** over **406/600** possible target
observations (**67.7% coverage**). Using reference pixels with PX4 pose still
gave 1.864 m RMSE over all 600 observations. Synchronization therefore does not
remove the remaining pose/projection error. This was an integration check,
not a controlled accuracy comparison with a previous flight. See the
[geolocation report](../runs/geolocation/timing_125hz_20261026/geolocation_verified/report.json)
and [annotated video](../runs/geolocation/timing_125hz_20261026/geolocation_verified/geolocation.mp4).

## Changes

- MAVLink 2 ODOMETRY supplies joint position/orientation with the original
  microsecond sample timestamp. The legacy position and attitude streams carry
  millisecond publication timestamps and remain available for diagnostics.
  The final configuration requests every 4 ms to avoid skipping the estimator's
  8 ms output samples; the actual rate is reported, not assumed from the request.
- A dedicated receiver replaces reception tied to 30–50 ms flight-control polls.
  Camera arrival is timestamped at callback entry. Color conversion and PNG
  writing run in the writer thread.
- `LivePairer` buffers either arrival order, interpolates position and SLERPs
  attitude only within a 40 ms source-time bracket, and emits one explicit result
  per frame. A missing bracket after 500 ms wall time is unavailable, never a
  reused pose. Reset/duplicate timestamps and estimator resets during capture
  invalidate the capture. Normal estimator initialization before capture is allowed.
  Pair-availability timestamps describe pose metadata availability. PNG writing
  is asynchronous; offline consumers should open only completed datasets.
- Near-equal microsecond/nanosecond floating-point endpoints are handled without
  accidentally rejecting exact samples as extrapolation.
- A Gazebo render probe records the scene timestamp and CRC32 of the actual
  RGB render buffer. These must match each received frame. Validation also
  reconstructs RGB bytes from the saved PNG and checks the checksum.
- A private PX4 logger configuration records `vehicle_odometry`, attitude,
  local position, IMU and estimator status. ULog publication minus sample time
  measures estimator output age on the shared simulation clock. The installed
  PX4 source files are hashed to document the clock/sample-time semantics.

## Measurements from 23 October 2026

Two complete 30 s, 640×360, 10 Hz captures passed validation. The motion pass
exercises a moving camera; the two-car scene exercises moving objects and the
oblique camera. Each contains 300 frames. These are separately generated runs,
not a controlled before/after comparison of geographic accuracy.

| Measurement | Moving camera, scenario 02 | Two cars, scenario 06 |
|---|---:|---:|
| Valid live pairs and matching rendered frames | 300/300 | 300/300 |
| Image header versus rendered scene timestamp | 0 ns | 0 ns |
| Nearest original pose sample, maximum | 4 ms | 4 ms |
| Interpolation bracket, maximum | 8 ms | 8 ms |
| Frame receipt to pair availability, median | 6.84 ms | 6.62 ms |
| Frame receipt to pair availability, p95 | 15.79 ms | 14.40 ms |
| Frame receipt to pair availability, maximum | 146.00 ms | 44.61 ms |
| Render start to image callback, p95 | 12.61 ms | 13.50 ms |
| Estimator output sample age, maximum | 0 simulation ticks | 1 simulation tick (4 ms) |
| Delayed EKF fusion horizon, median | 152 ms | 152 ms |
| ULog dropouts | 0 | 0 |

The source timestamps match as integer nanoseconds; decimal summaries may show
floating-point residuals below 0.00000001 ms. The 4 ms nearest-sample distance
is a measured sampling distance, not a bound on geographic error. Interpolation
evaluates the pose at frame time but does not turn that interpolated pose into
an independent exact measurement.

Evidence:

- [Scenario 02 timing report](../datasets/timing_verified_20261023/02/attempt_001/timing_report.json)
- [Scenario 06 timing report](../datasets/timing_verified_20261023/06/attempt_001/timing_report.json)
- [Suite acceptance](../datasets/timing_verified_20261023/suite_manifest.json)

## What is and is not measured

The configured Gazebo camera samples a frozen virtual scene. Its effective
simulation capture timestamp is checked against actual render-buffer contents.
There is no physical shutter or rolling-shutter integration in this setup.
Measuring a real camera's exposure requires that camera and an independent
trigger, flash/timecode or other exposure reference.

The Ogre1 renderer does not emit the expected new-image callback. The probe
therefore brackets rendering/publication with PreRender and PostRender events,
then copies the existing buffer without rendering again. Image delivery delay
has a measured interval: `max(0, receive - PostRender)` through
`receive - PreRender`. Neither endpoint is presented as an exact publication
timestamp. The extra readback costs roughly 2 ms per probe in the recorded runs;
the event connections also force scene updates at physics frequency. These
wall-time results describe the instrumented setup.

PX4's clock advances in 4 ms simulation steps. ULog measures output sample age
to that resolution; equal sample/publication timestamps do **not** prove zero
wall-clock computation time. EKF wall-clock execution duration and effective
filter phase delay are not measured by this audit. The approximately 152 ms
delayed fusion horizon is separate from the current-time output predictor and
must **not** be subtracted from image or output-pose timestamps.

This resolves the implemented simulator timestamp/pairing errors within explicit
measured bounds. It is not a claim of perfect simultaneous delivery, zero sensor
latency, or calibrated timing for arbitrary real videos. Spatial calibration,
PX4 pose bias, detector errors and roof-versus-ground localization remain separate.
Existing recordings are preserved; their missing exposure probes cannot be
retroactively reconstructed from image arrival times.

## Reproduction

Inside the project's WSL environment:

```bash
python -m dataset_generator run --suite configs/dataset_suite.yaml --profile low \
  --scenario 06 --output datasets/new_timing_run
python -m dataset_generator validate --dataset datasets/new_timing_run/06/attempt_001
python -m dataset_generator.timing --dataset datasets/new_timing_run/06/attempt_001
python -m unittest discover -s tests -q
```

Run directories must be new unless using the existing attempt-preserving resume
option. The optional `simulation` dependencies now include `pyulog`; the render
plugin also requires Gazebo Rendering 8 development files and zlib. New captures
must pass the timing audit as part of normal dataset validation. Recorded-video
application inputs outside this generator still need their own clock calibration.

The automated tests cover arrival order, exact zero and rounded endpoints,
timeout, unavailable telemetry, gaps, resets, frame conventions, invalid numeric
poses, preference for sample time over publication time, and rejection of
inconsistent render times, pixel checksums or saved paired poses.

Source semantics checked against the installed PX4 files and the
[Gazebo sensor render sequence](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/sensors/Sensors.cc).
