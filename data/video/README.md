# Test video

Place a short UAV recording here as `sample.mp4` (or pass any video path with
`--video`). Video files are intentionally ignored by Git because of their size
and licensing.

For the easiest first test, use a fixed-frame-rate MP4/H.264 clip with clearly
visible COCO classes such as people, cars, buses, or trucks. The frame time is
matched against optional telemetry expressed on the same video-relative time
axis. Without telemetry, detection and tracking still work, but coordinates are
unavailable. Do not independently zero the telemetry log if it started before
the video.

See [real recording sources](../../docs/REAL_VIDEO_DATASETS_RU.md) for datasets
and conversion requirements.
