# Project context: recorded UAV data
# Development of an AI-Based Framework for Detection, Tracking, and Geolocation of Ground Objects in UAV Video
Updated: 2026-10-26.

## Scope

Build a data-processing framework for **real recorded UAV imagery**.
Inputs are a video and, optionally, normalized telemetry. Outputs are detections,
tracks, optional estimated geographic positions, annotated video and JSONL.
A FastAPI dashboard displays processing results.

The main recorded-data application remains separate from simulation. An optional
`dataset_generator` package now supports Gazebo/PX4 dataset capture and offline
evaluation; see `docs/DATASET_GENERATOR.md` for its scope and validation status.

## Implemented

- Gazebo/PX4 captures now use sample-time ODOMETRY and bounded live frame/pose
  pairing, with render-buffer timestamp/checksum verification and ULog estimator
  sample-age measurements. New datasets require the timing audit to pass.
  See `docs/TIMING_VALIDATION.md` for measured results and simulator-only limits.

- Independent `detection_lab` experiments with replaceable detector adapters,
  weights and image/video datasets; optional labelled precision/recall and
  visible-target miss runs. See `docs/DETECTION_LAB_RU.md`. This does not evaluate
  tracking identity retention or replace the main processing application.

- CLI commands: `run` and `serve`.
- YOLO detections and BoT-SORT tracking with the packaged ReID configuration.
- Default confidence: 0.30.
- Video-only mode: detections/tracks without fabricated coordinates.
- Optional CSV pose interpolation at frame time, bounded by synchronization gap.
- Quaternion SLERP for attitude, no telemetry extrapolation.
- Missing telemetry does not discard detections.
- Fixed nadir-camera, flat-ground projection with explicitly supplied image FOV.
- JSONL and optional annotated video; browser dashboard and API.

## Important limitations

Native dataset formats require adapters. No direct ROS bag, SRT or image-manifest
loader exists. Current CSV contains a joint pose, not independently timestamped
raw sensor streams. Clock calibration is not automatic.

The projection is not a general calibrated camera/gimbal/terrain model.
Aircraft altitude must be converted to height above local ground. Arbitrary
dataset quaternions must be transformed into the documented reference frames.

## Evaluation contract

Aircraft GPS/RTK is **not** the true position of a detected car or person.
Real-world target error requires independent object positions at the same time,
a defined physical anchor point and independently verified object association.

Evaluate separately:

1. Detection and tracking against image annotations.
2. Geometric projection against surveyed landmarks / held-out checkpoints.
3. End-to-end target geolocation only where object ground truth exists.

Do not match targets solely by nearest predicted geographic position. Do not
fit calibration or time offsets on the same checkpoints used for evaluation.
Report unavailable references and coverage, not fabricated zero errors.

A real-reference evaluator is not implemented yet. Remaining work depends on
the selected dataset: inspect original files, implement timestamp/calibration
adapters, annotate physical reference points and add a held-out evaluation set.

## References

- [Dataset selection](docs/REAL_VIDEO_DATASETS_RU.md)
- [Error measurement protocol](docs/GEOLOCATION_EVALUATION_RU.md)
- [Synchronization problem and implementation paths](SYNC_Problem.md)
- [Usage](README.md)
