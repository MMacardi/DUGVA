# Synchronization for recorded UAV imagery and telemetry

## Problem

Geolocation needs camera pose at **image exposure time**, not at file decoding,
inference completion or log arrival time. Video, GNSS, IMU and gimbal streams
can have different clock origins, units, rates and delays. Editing a video can
change its timeline. Raw IMU readings are not directly an attitude estimate.

Previous live-simulator notes are preserved in the pre-refactor backup. The
current framework processes recordings only.

## Current implementation

The Gazebo/PX4 generator now has a separate, instrumented synchronization path:
sample-timestamped MAVLink ODOMETRY, continuous telemetry reception, bounded
live frame/pose pairing, render-buffer timestamp/checksum verification and ULog
estimator-age measurements. See [the timing validation](docs/TIMING_VALIDATION.md).
Those measurements apply to new instrumented simulator recordings. They do not
retrospectively measure exposure in older recordings or calibrate real cameras.

The following describes the general recorded-video application, whose input
must already carry a compatible video/telemetry timeline.

The video pipeline reads OpenCV presentation timestamps, falling back to
frame index / FPS if unavailable. This fallback is only reliable for suitable
constant-frame-rate material, not arbitrary variable-rate or edited videos.

The CSV must already contain a joint pose on the same time axis as the video.
Position is linearly interpolated and attitude uses quaternion SLERP. Longitude
interpolation respects the dateline. Duplicate telemetry timestamps are rejected.
Each interpolation endpoint must satisfy the configured maximum time distance;
there is no extrapolation. Exact samples, including timestamp zero, are valid.

Missing pose produces an explicit unavailable synchronization status. Detection
and tracking continue; only geographic coordinates remain null.

This is bounded interpolation, **not** automatic clock synchronization. Native
log parsing, sensor-stream fusion, offset/drift estimation and exposure-time
manifests are not yet implemented.

## Implementation path for real datasets

1. Preserve raw frame IDs, exposure timestamps, sensor timestamps and their units.
   Prefer hardware-synchronized sequences and original calibration metadata.
2. Define the common clock explicitly. Convert all streams to video-relative
   seconds using the same origin. Logging before the video can legitimately
   produce negative timestamps; do not zero each stream independently.
3. Where clocks differ, estimate and validate an affine mapping
   `t_log = a * t_video + b` in a dataset adapter. Shared hardware events or
   independently validated motion alignment can constrain offset and drift.
   Neither decode time nor file modification time is a substitute.
4. Align each raw sensor stream before building joint poses. Preserve GNSS and
   attitude measurement ages and interpolation brackets. Interpolate body and
   gimbal rotations separately before composing calibrated rigid transforms.
5. Preserve discontinuities, dropped frames and data gaps. Do not silently fill
   long gaps or reuse a previous flight's clock mapping.
6. Add a frame manifest and timestamp-aware decoder for sequences where the
   current OpenCV fallback cannot preserve original exposure timing.
7. Validate offsets and transforms on a separate calibration segment, then
   evaluate on held-out footage. Include tests for unit/epoch mismatches, yaw
   wrapping, gaps, clock resets and variable frame rates.

For a near-nadir view over flat ground, a rough first-order sensitivity is
`position error ~ (speed + height * angular speed) * timing error`, using
m/s, metres, rad/s and seconds. This is a diagnostic approximation, not a
measured error or an uncertainty guarantee; oblique views can be more sensitive.

## Primary sources

- [MUN-FRL dataset](https://mun-frl-vil-dataset.readthedocs.io/en/latest/):
  synchronized real sensor recordings; use the drone sequences.
- [CLOUD dataset](https://www.dynsyslab.org/cloud-dataset/):
  timestamped imagery, aircraft and gimbal state, coordinate conventions.
- [Kalibr](https://github.com/ethz-asl/kalibr):
  camera/IMU spatial and temporal calibration tooling. Applicability depends on
  available raw measurements and motion excitation; this is not integrated.
- [Error measurement protocol](docs/GEOLOCATION_EVALUATION_RU.md).

Dataset archives have not yet been downloaded or validated against an adapter.
